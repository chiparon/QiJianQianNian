import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { usePorcelainModel } from "../../stores/PorcelainModelManager";
import { QualityService } from "../../services/QualityService";
import type {
  QualityMetrics,
  QualityReport,
  QualitySchema,
} from "../../services/QualityService";

const ENGINE_NAMES: Record<string, string> = {
  silhouette: "快速 · 照片轮廓测量",
  triposr: "TripoSR",
  hunyuan: "精细 · Hunyuan3D",
  sf3d: "SF3D",
  instantmesh: "InstantMesh",
};

/** 分数条：颜色随档位变化，让「哪一项拖后腿」一眼可见。 */
function barColor(score: number) {
  if (score >= 85) return "bg-emerald-600/80";
  if (score >= 70) return "bg-gold";
  if (score >= 55) return "bg-amber-500";
  return "bg-red-500/80";
}

/** 把 detail 里的原始数值翻译成人能读的一行，不做黑箱打分。 */
function detailText(key: string, detail: QualityReport["items"][string]["detail"]) {
  const num = (name: string) =>
    typeof detail[name] === "number" ? (detail[name] as number) : null;
  if (typeof detail.note === "string") return detail.note;
  switch (key) {
    case "structure": {
      const parts: string[] = [];
      parts.push(detail.watertight ? "水密" : "非水密（有开口或缝隙）");
      if (detail.windingConsistent === false) parts.push("法线绕向不一致");
      const degenerate = num("degenerateRatio");
      if (degenerate !== null)
        parts.push(`退化面 ${(degenerate * 100).toFixed(2)}%`);
      return parts.join(" · ");
    }
    case "silhouette": {
      const iou = num("iou");
      return iou === null ? "—" : `交并比 IoU ${iou.toFixed(4)}`;
    }
    case "texture": {
      const area = num("wellTexturedArea");
      return area === null
        ? "—"
        : `${(area * 100).toFixed(1)}% 的表面积贴图密度在理想区间内`;
    }
    case "evidence": {
      const observed = num("observedRatio");
      const inferred = num("inferredRatio");
      if (observed === null) return "—";
      return `直接观测 ${(observed * 100).toFixed(1)}%，推断 ${((inferred ?? 0) * 100).toFixed(1)}%`;
    }
    case "economy": {
      const faces = num("faces");
      return faces === null ? "—" : `${faces.toLocaleString()} 面`;
    }
    default:
      return "";
  }
}

function ReportCard({
  report,
  schema,
}: {
  report: QualityReport;
  schema: QualitySchema | null;
}) {
  const keys = schema?.keys ?? Object.keys(report.items);
  return (
    <div className="panel p-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <span className="eyebrow">本次重建体检</span>
          <p className="mt-1 text-xs text-ink-soft">
            引擎：{ENGINE_NAMES[report.engine] ?? report.engine}
          </p>
        </div>
        <div className="text-right">
          <p className="font-display text-4xl leading-none text-gold tabular-nums">
            {report.score.toFixed(1)}
          </p>
          <p className="mt-1 text-xs text-ink-soft">
            {report.grade} · 满分 100
          </p>
        </div>
      </div>
      <div className="mt-5 space-y-3">
        {keys.map((key) => {
          const item = report.items[key];
          if (!item) return null;
          return (
            <div key={key}>
              <div className="flex items-baseline justify-between gap-2 text-xs">
                <span className="font-medium">
                  {item.name}
                  <span className="ml-1.5 text-ink-soft/70">
                    权重 {(item.weight * 100).toFixed(0)}%
                  </span>
                </span>
                <span className="tabular-nums">{item.score.toFixed(1)}</span>
              </div>
              <div className="mt-1 h-2 w-full overflow-hidden rounded-full bg-ink/10">
                <div
                  className={"h-full rounded-full " + barColor(item.score)}
                  style={{ width: `${Math.max(0, Math.min(100, item.score))}%` }}
                />
              </div>
              <p className="mt-1 text-[11px] leading-4 text-ink-soft">
                {detailText(key, item.detail)}
              </p>
            </div>
          );
        })}
      </div>
      <p className="mt-4 border-t border-ink/10 pt-3 text-xs leading-5 text-ink-soft">
        {report.method}
      </p>
    </div>
  );
}

function CompareTable({ metrics }: { metrics: QualityMetrics }) {
  const engines = metrics.engines ?? [];
  const keys = ["structure", "silhouette", "texture", "evidence", "economy"];
  const names: Record<string, string> = {
    structure: "结构",
    silhouette: "轮廓",
    texture: "纹理",
    evidence: "证据",
    economy: "经济",
  };
  return (
    <div className="panel overflow-hidden">
      <div className="p-5 pb-3">
        <span className="eyebrow">引擎横向对照 · 同一批馆藏照片</span>
        <p className="mt-2 text-xs leading-5 text-ink-soft">
          同一张照片分别交给各引擎重建，再用同一套指标打分。
          所有数字由 <code className="text-[11px]">backend/quality_eval.py</code>{" "}
          离线跑出，可复算。
        </p>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[640px] text-xs">
          <thead>
            <tr className="border-y border-ink/10 bg-ivory/60 text-ink-soft">
              <th className="px-4 py-2 text-left font-medium">引擎</th>
              <th className="px-3 py-2 text-right font-medium">样本</th>
              <th className="px-3 py-2 text-right font-medium">总分</th>
              {keys.map((key) => (
                <th key={key} className="px-3 py-2 text-right font-medium">
                  {names[key]}
                </th>
              ))}
              <th className="px-3 py-2 text-right font-medium">IoU</th>
              <th className="px-3 py-2 text-right font-medium">面数中位</th>
              <th className="px-4 py-2 text-right font-medium">耗时中位</th>
            </tr>
          </thead>
          <tbody>
            {engines.map((row) => (
              <tr key={row.engine} className="border-b border-ink/5">
                <td className="px-4 py-2.5 font-medium">
                  {ENGINE_NAMES[row.engine] ?? row.engine}
                </td>
                <td className="px-3 py-2.5 text-right tabular-nums text-ink-soft">
                  {row.total}
                </td>
                <td className="px-3 py-2.5 text-right font-display text-base tabular-nums text-gold">
                  {row.scoreMean.toFixed(1)}
                </td>
                {keys.map((key) => (
                  <td
                    key={key}
                    className="px-3 py-2.5 text-right tabular-nums"
                    title={`最低 ${row.items[key]?.min ?? "—"}`}
                  >
                    {row.items[key]?.mean.toFixed(1) ?? "—"}
                  </td>
                ))}
                <td className="px-3 py-2.5 text-right tabular-nums">
                  {row.iouMean.toFixed(3)}
                </td>
                <td className="px-3 py-2.5 text-right tabular-nums text-ink-soft">
                  {row.facesMedian.toLocaleString()}
                </td>
                <td className="px-4 py-2.5 text-right tabular-nums text-ink-soft">
                  {(row.elapsedMedianMs / 1000).toFixed(1)}s
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="px-5 py-4 text-xs leading-5 text-ink-soft">
        {metrics.caveat}
      </p>
    </div>
  );
}

export default function Quality() {
  const { current } = usePorcelainModel();
  const [schema, setSchema] = useState<QualitySchema | null>(null);
  const [metrics, setMetrics] = useState<QualityMetrics | null>(null);
  const [report, setReport] = useState<QualityReport | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    QualityService.schema().then(setSchema).catch(() => undefined);
    QualityService.metrics().then(setMetrics).catch(() => undefined);
  }, []);

  const modelUrl = current?.modelUrl ?? null;
  useEffect(() => {
    if (!modelUrl) {
      setReport(null);
      return;
    }
    let alive = true;
    QualityService.report({ modelUrl })
      .then((data) => {
        if (alive) {
          setReport(data);
          setError("");
        }
      })
      .catch((e: Error) => {
        if (alive) setError(e.message);
      });
    return () => {
      alive = false;
    };
  }, [modelUrl]);

  return (
    <div className="page-shell">
      <h1 className="font-display text-3xl">重建质量评分</h1>
      <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-soft">
        重建完不能只靠「看着还行」下结论。这里用五项可复算的指标给每个模型打分：
        几何能不能用、形状对不对、贴图有没有扯花、有多少是照片真看到的、面数适不适合实时浏览。
        每项都附原始数值，分数怎么来的一目了然。
      </p>

      {error && (
        <p role="alert" className="panel mt-5 p-5 text-sm text-red-700">
          {error}
        </p>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-[1fr_340px]">
        <div className="space-y-6">
          {report ? (
            <ReportCard report={report} schema={schema} />
          ) : (
            <div className="panel p-5">
              <span className="eyebrow">本次重建体检</span>
              <p className="mt-2 text-sm leading-6 text-ink-soft">
                还没有可评分的模型。先去{" "}
                <Link to="/reconstruction" className="text-gold underline">
                  三维复原
                </Link>{" "}
                上传一张照片，重建完成后这里会自动显示它的五项得分。
              </p>
            </div>
          )}
          {metrics?.available && <CompareTable metrics={metrics} />}
        </div>

        <div className="space-y-6">
          <div className="panel p-5">
            <span className="eyebrow">评分口径</span>
            <ul className="mt-3 space-y-2.5">
              {(schema?.keys ?? []).map((key) => {
                const label = schema?.labels[key];
                if (!label) return null;
                return (
                  <li key={key} className="text-xs">
                    <div className="flex items-baseline justify-between gap-2">
                      <span className="font-medium">{label.name}</span>
                      <span className="tabular-nums text-gold">
                        {(label.weight * 100).toFixed(0)}%
                      </span>
                    </div>
                    <p className="mt-0.5 leading-4 text-ink-soft">{label.note}</p>
                  </li>
                );
              })}
            </ul>
            {schema && (
              <p className="mt-3 border-t border-ink/10 pt-3 text-[11px] leading-5 text-ink-soft">
                面数理想区间 {schema.faceIdeal[0].toLocaleString()}–
                {schema.faceIdeal[1].toLocaleString()}，超过{" "}
                {schema.faceHardMax.toLocaleString()} 面该项归零。
                85 分以上为优，70 分以上为良，55 分以上为中。
              </p>
            )}
          </div>

          <div className="panel p-5 text-xs leading-6 text-ink-soft">
            <span className="eyebrow">局限与口径</span>
            <p className="mt-2">
              快速轨的网格本来就是按照片轮廓长出来的，轮廓保真对它天然有利，
              接近满分属构造性结果。这一项真正的用处，是量出生成轨偏离照片轮廓多少。
            </p>
            <p className="mt-2">
              单张照片最多看到器物一半表面，证据分按单视图的理论上限标定，
              不拿多视角的标准苛求单图；环绕建档补进来后这一项会真实提高。
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}