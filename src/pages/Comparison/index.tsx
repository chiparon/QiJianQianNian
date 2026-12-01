import { useEffect, useRef, useState } from "react";
import { CompareViewer } from "../../components/CompareViewer";
import { EvolutionModeSwitch } from "../../components/EvolutionModeSwitch";
import {
  compareUploadedModel,
  fetchComparisonPair,
} from "../../api/comparison";
import { useSearchParams } from "react-router-dom";
import { useCatalog, useAuth, track } from "../../stores/Platform";
import Sources from "../../components/Sources";
import { request } from "../../api/client";
import { usePorcelainModel } from "../../stores/PorcelainModelManager";
import type {
  AIQueryAnswer,
  ComparisonPair,
  ComparisonRow,
  MorphologyMeasurement,
  Porcelain,
} from "../../types/porcelain";

function ParamsTable({
  rows,
  leftLabel,
  rightLabel,
}: {
  rows: ComparisonRow[];
  leftLabel: string;
  rightLabel: string;
}) {
  return (
    <div className="panel overflow-x-auto">
      <div className="border-b border-ink/10 px-4 py-4 sm:px-6">
        <span className="eyebrow">关键参数对比 · 自动提取</span>
        <p className="mt-2 text-xs text-ink-soft">
          高度统一为 30，直径采用相同归一化单位。
        </p>
      </div>
      <table className="w-full text-sm">
        <thead>
          <tr className="border-b border-ink/10 text-left text-ink-soft">
            <th className="whitespace-nowrap px-4 py-3 font-medium sm:px-6">
              参数
            </th>
            <th className="whitespace-nowrap px-4 py-3 font-medium sm:px-6">
              {leftLabel}
            </th>
            <th className="whitespace-nowrap px-4 py-3 font-medium sm:px-6">
              {rightLabel}
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.label} className="border-b border-ink/5 last:border-0">
              <td className="whitespace-nowrap px-4 py-3 text-ink-soft sm:px-6">
                {row.label}
              </td>
              <td className="whitespace-nowrap px-4 py-3 font-display text-ink sm:px-6">
                {row.left}
              </td>
              <td className="whitespace-nowrap px-4 py-3 font-display text-ink sm:px-6">
                {row.right}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function measuredPorcelain(
  porcelain: Porcelain,
  measurement: MorphologyMeasurement,
): Porcelain {
  return { ...porcelain, shape: measurement.shape, params: measurement };
}

function ProfileChart({
  left,
  right,
}: {
  left: MorphologyMeasurement;
  right: MorphologyMeasurement;
}) {
  const path = (shape: Array<[number, number]>, mirror = false) =>
    shape
      .map(
        ([r, y], i) =>
          `${i ? "L" : "M"} ${150 + (mirror ? -r : r) * 5} ${170 - y * 5}`,
      )
      .join(" ");
  return (
    <div className="panel p-5">
      <span className="eyebrow">截面轮廓叠加</span>
      <svg
        viewBox="0 0 300 180"
        className="mt-3 h-56 w-full"
        role="img"
        aria-label="左右器物截面轮廓叠加图"
      >
        <path
          d={path(left.shape, true)}
          fill="none"
          stroke="#9b6b2f"
          strokeWidth="2"
        />
        <path
          d={path(right.shape)}
          fill="none"
          stroke="#315b78"
          strokeWidth="2"
        />
        <line
          x1="150"
          y1="15"
          x2="150"
          y2="172"
          stroke="currentColor"
          opacity=".2"
        />
      </svg>
      <p className="text-xs text-ink-soft">
        左侧轮廓向左展开，右侧轮廓向右展开；高度均归一化为 30。
      </p>
    </div>
  );
}

function exportCsv(pair: ComparisonPair) {
  const escape = (value: string) => `"${value.replace(/"/g, '""')}"`;
  const csv = [
    "参数,左侧,右侧",
    ...pair.rows.map((row) =>
      [row.label, row.left, row.right].map(escape).join(","),
    ),
  ].join("\r\n");
  const url = URL.createObjectURL(
    new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" }),
  );
  const link = document.createElement("a");
  link.href = url;
  link.download = "器见千年-形态对比.csv";
  link.click();
  // 立刻回收在部分浏览器里会让下载中断，晚一拍再释放。
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export default function Comparison() {
  const { items: porcelains, error: catalogError } = useCatalog();
  const { user } = useAuth();
  const [params] = useSearchParams();
  const getPorcelainById = (id: string) => porcelains.find((x) => x.id === id)!;
  const { current, clearCurrent } = usePorcelainModel();
  const [uploaded, setUploaded] = useState<{ file: File; url: string } | null>(
    null,
  );
  const [upAxis, setUpAxis] = useState("y");
  const personalized = !!current?.porcelain && !params.get("left") && !uploaded;
  const [leftId, setLeftId] = useState(params.get("left") ?? "");
  const [rightId, setRightId] = useState(params.get("right") ?? "");
  useEffect(() => {
    if (!porcelains.length) return;
    const has = (id: string) => porcelains.some((x) => x.id === id);
    // 默认选一对已预置分析结果的器物，打开页面点「AI分析」即可秒回。
    if (!leftId || !has(leftId))
      setLeftId(has("cma-284746") ? "cma-284746" : porcelains[0].id);
    if (!rightId || !has(rightId))
      setRightId(
        has("cma-311692") ? "cma-311692" : (porcelains[1] ?? porcelains[0]).id,
      );
  }, [porcelains]);
  const [pair, setPair] = useState<ComparisonPair | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [retry, setRetry] = useState(0);
  const [explanation, setExplanation] = useState<AIQueryAnswer | null>(null),
    [explanationError, setExplanationError] = useState<string | null>(null),
    [explaining, setExplaining] = useState(false);
  const explanationRequest = useRef<AbortController | null>(null);
  const selectedLeft = uploaded
    ? "uploaded-glb"
    : personalized
      ? current.id
      : leftId;
  const modelUrl = personalized ? current.modelUrl : null;

  useEffect(() => {
    const controller = new AbortController();
    setPair(null);
    setError(null);
    setExplanation(null);
    setExplanationError(null);
    setExplaining(false);
    const cancelRequests = () => {
      controller.abort();
      explanationRequest.current?.abort();
    };
    if (!selectedLeft || !rightId) return cancelRequests;
    if (personalized && !modelUrl) {
      setError("当前瓷器没有重建模型，请先在三维复原页面生成模型。");
      return cancelRequests;
    }
    const comparison = uploaded
      ? compareUploadedModel(uploaded.file, rightId, upAxis, controller.signal)
      : fetchComparisonPair(
          {
            leftId: selectedLeft,
            rightId,
            leftModelUrl: modelUrl ?? undefined,
          },
          controller.signal,
        );
    comparison
      .then((data) => {
        if (!controller.signal.aborted) {
          setPair(data);
          if (user) {
            track(selectedLeft, "compare").catch(() => {});
            track(rightId, "compare").catch(() => {});
          }
        }
      })
      .catch((reason) => {
        if (!controller.signal.aborted) {
          setError(
            reason instanceof TypeError
              ? "无法连接形态对比服务，请启动后端后重试。"
              : reason.message,
          );
        }
      });
    return cancelRequests;
  }, [selectedLeft, rightId, modelUrl, personalized, retry, uploaded, upAxis]);

  async function explainComparison() {
    const controller = new AbortController();
    explanationRequest.current?.abort();
    explanationRequest.current = controller;
    setExplanationError(null);
    setExplanation(null);
    setExplaining(true);
    try {
      const data = await request<AIQueryAnswer>("/compare/explain", {
        method: "POST",
        body: JSON.stringify({
          leftId: selectedLeft,
          rightId,
          leftModelUrl: modelUrl ?? undefined,
        }),
        signal: controller.signal,
      });
      if (!controller.signal.aborted) setExplanation(data);
    } catch (error) {
      if (!controller.signal.aborted) {
        setExplanationError(error instanceof Error ? error.message : "AI 讲解请求失败");
      }
    } finally {
      if (explanationRequest.current === controller) {
        explanationRequest.current = null;
        if (!controller.signal.aborted) setExplaining(false);
      }
    }
  }

  const activePair =
    pair?.leftId === selectedLeft && pair.rightId === rightId ? pair : null;
  const leftMeasurement = activePair?.leftMeasurement;
  const rightMeasurement = activePair?.rightMeasurement;
  const left =
    uploaded && leftMeasurement
      ? measuredPorcelain(
          {
            ...getPorcelainById(rightId),
            id: "uploaded-glb",
            name: uploaded.file.name,
            dynasty: "unknown",
            dynastyName: "导入模型",
            period: "本地 GLB",
            modelUrl: uploaded.url,
            parts: [],
            formFeatures: [],
            decorationFeatures: [],
            craftFeatures: [],
            history: "",
          },
          leftMeasurement,
        )
      : leftMeasurement && (personalized || getPorcelainById(leftId))
        ? measuredPorcelain(
            personalized
              ? {
                  ...current.porcelain!,
                  id: current.id,
                  name: current.name,
                  period: "上传重建模型",
                  modelUrl: current.previewUrl ?? modelUrl ?? undefined,
                }
              : getPorcelainById(leftId),
            leftMeasurement,
          )
        : null;
  const right =
    rightMeasurement && getPorcelainById(rightId)
      ? measuredPorcelain(getPorcelainById(rightId), rightMeasurement)
      : null;

  return (
    <div className="page-shell">
      <h1 className="font-display text-3xl font-semibold text-ink">
        跨时期形态对比
      </h1>
      <p className="mt-2 text-sm text-ink-soft">
        统一器物高度，比较口、腹、足的比例和最大腹径位置。
      </p>
      {personalized && (
        <div className="mt-6">
          <EvolutionModeSwitch
            label="我的瓷器 · 形态对比"
            backLabel="返回经典对比"
            onBack={clearCurrent}
          />
        </div>
      )}
      <div className="panel mt-6 grid gap-4 p-4 sm:mt-8 sm:grid-cols-2 sm:p-5">
        <label className="flex flex-col gap-2 text-sm text-ink-soft">
          左侧器物
          {personalized ? (
            <span className="py-2 text-ink">{current.name}</span>
          ) : (
            <select
              aria-label="左侧器物"
              className="field"
              value={leftId}
              onChange={(event) => setLeftId(event.target.value)}
            >
              {porcelains.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.dynastyName} · {p.name}
                </option>
              ))}
            </select>
          )}
        </label>
        <label className="flex flex-col gap-2 text-sm text-ink-soft">
          右侧历史参考
          <select
            aria-label="右侧历史参考"
            className="field"
            value={rightId}
            onChange={(event) => setRightId(event.target.value)}
          >
            {porcelains.map((p) => (
              <option key={p.id} value={p.id}>
                {p.dynastyName} · {p.name}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="panel mt-4 flex flex-wrap items-center gap-4 p-4 text-sm">
        <label className="text-blue">
          导入任意 GLB
          <input
            className="ml-3 text-xs"
            type="file"
            accept=".glb"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (!file) return;
              if (file.size > 20 * 1024 * 1024) {
                setError("GLB 文件不能超过 20MB");
                return;
              }
              setUploaded((old) => {
                if (old) URL.revokeObjectURL(old.url);
                return { file, url: URL.createObjectURL(file) };
              });
            }}
          />
        </label>
        {uploaded && (
          <>
            <label>
              竖直轴
              <select
                className="ml-2 border border-ink/20 bg-ivory p-1"
                value={upAxis}
                onChange={(e) => setUpAxis(e.target.value)}
              >
                {["y", "z", "x", "-y", "-z", "-x"].map((axis) => (
                  <option key={axis}>{axis}</option>
                ))}
              </select>
            </label>
            <button
              className="btn-ghost"
              onClick={() =>
                setUploaded((old) => {
                  if (old) URL.revokeObjectURL(old.url);
                  return null;
                })
              }
            >
              取消导入
            </button>
          </>
        )}
      </div>
      <div className="panel mt-4 flex flex-wrap items-center gap-3 p-4 text-sm">
        <span className="eyebrow">常用对比</span>
        {[
          { label: "宋 → 元 梅瓶", left: "cma-284746", right: "cma-311692" },
          { label: "元 → 明 梅瓶", left: "cma-311692", right: "cma-140168" },
          { label: "明 → 清 梅瓶", left: "cma-140168", right: "cma-154732" },
          { label: "唐 → 元 大罐", left: "cma-94820", right: "cma-137198" },
          { label: "明 → 清 瓶", left: "cma-94798", right: "cma-93946" },
          { label: "宋 两窑梅瓶", left: "cma-284746", right: "cma-119681" },
        ].map((preset) => (
          <button
            key={preset.label}
            type="button"
            className="btn-ghost !min-h-8 !px-3 !py-1 !text-xs"
            disabled={!!uploaded || personalized}
            onClick={() => {
              setLeftId(preset.left);
              setRightId(preset.right);
            }}
          >
            {preset.label}
          </button>
        ))}
        <span className="text-xs text-ink-soft">
          这六组已预置分析，点「AI分析」即时返回
        </span>
      </div>
      {error || catalogError ? (
        <div role="alert" className="panel mt-8 p-6 text-sm text-ink-soft">
          <p>{error || catalogError}</p>
          <button
            className="btn-ghost mt-4"
            type="button"
            onClick={() => setRetry((value) => value + 1)}
          >
            重试
          </button>
        </div>
      ) : activePair && left && right ? (
        <div className="mt-8 flex flex-col gap-8">
          <CompareViewer
            left={left}
            right={right}
            leftLabel={personalized ? "我的瓷器（上传）" : left.dynastyName}
            rightLabel={right.dynastyName}
          />
          <ParamsTable
            rows={activePair.rows}
            leftLabel={left.name}
            rightLabel={right.name}
          />
          {leftMeasurement && rightMeasurement && (
            <ProfileChart left={leftMeasurement} right={rightMeasurement} />
          )}
          <button
            className="btn-ghost self-start"
            onClick={() => exportCsv(activePair)}
          >
            导出参数 CSV
          </button>
          {activePair.featureRows && (
            <ParamsTable
              rows={activePair.featureRows}
              leftLabel={left.name}
              rightLabel={right.name}
            />
          )}
          <Sources sources={activePair.sources} />
          <div className="panel p-6">
            <button
              className="btn-gold"
              disabled={explaining}
              onClick={() => void explainComparison()}
            >
              {explaining
                ? "正在生成差异分析（首页约 8 秒）…"
                : "AI分析形态、纹饰与工艺差异"}
            </button>
            <p className="mt-3 text-xs text-ink-soft">
              预置组合即时返回；临时换的组合首次约 8 秒，之后在本进程内缓存。
            </p>
            {explanationError && (
              <p role="alert" className="mt-4 text-sm text-red-700">
                {explanationError}
              </p>
            )}
            {explanation && (
              <>
                <p className="mt-4 whitespace-pre-line text-sm leading-7">
                  {explanation.answer}
                </p>
                <Sources sources={explanation.sources} />
              </>
            )}
          </div>
          <div className="border-l-2 border-gold/40 pl-4">
            <span className="eyebrow">差异洞察</span>
            <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-soft">
              {activePair.insight}
            </p>
            <p className="mt-3 text-xs text-ink-soft">
              左侧：{leftMeasurement?.method}；右侧：{rightMeasurement?.method}
              。 网格口径、足径取顶部和底部邻近 3% 高度的截面外径。
            </p>
          </div>
        </div>
      ) : (
        <div
          role="status"
          className="mt-8 flex h-64 items-center justify-center text-sm text-ink-soft"
        >
          正在提取形态参数…
        </div>
      )}
    </div>
  );
}
