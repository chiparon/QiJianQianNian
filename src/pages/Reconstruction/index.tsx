import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { PorcelainViewer } from "../../components/PorcelainViewer";
import { UploadPanel } from "../../components/UploadPanel";
import type { ReconstructMode } from "../../components/UploadPanel";
import {
  asCurrent,
  PorcelainReconstructionService as service,
} from "../../services/PorcelainReconstructionService";
import { usePorcelainModel } from "../../stores/PorcelainModelManager";
import { useAuth } from "../../stores/Platform";
import { backendEndpoint, request } from "../../api/client";
import type { ModelInfo, MouthChoice, ReconstructTask } from "../../types/porcelain";

interface ModelPreloadStatus {
  status: "idle" | "loading" | "ready" | "error";
  stage: string;
  progress: number;
  error?: string | null;
  device: string;
}

export default function Reconstruction() {
  const { user } = useAuth(),
    { current, setCurrent, clearCurrent } = usePorcelainModel();
  const [task, setTask] = useState<ReconstructTask | null>(null),
    [result, setResult] = useState<ModelInfo | null>(null),
    [error, setError] = useState(""),
    [heatmap, setHeatmap] = useState(false),
    [saved, setSaved] = useState(false),
    [confirmDelete, setConfirmDelete] = useState(false),
    [mode, setMode] = useState<ReconstructMode>("silhouette"),
    [hunyuanAvailable, setHunyuanAvailable] = useState(true),
    [preload, setPreload] = useState<ModelPreloadStatus | null>(null);
  const active = useRef(true);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
    };
  }, []);
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    async function pollModelStatus() {
      try {
        const response = await fetch(backendEndpoint("/health"));
        const health = await response.json();
        const state = health.triposrModel as ModelPreloadStatus | undefined;
        const engines = health.singleImageEngines as
          | { name: string; available: boolean }[]
          | undefined;
        const hunyuan = engines?.find((item) => item.name === "hunyuan");
        if (!stopped && hunyuan) setHunyuanAvailable(hunyuan.available);
        if (!stopped && state) {
          setPreload(state);
          // idle 表示引擎还没加载或已被释放，上传后会按需加载，不必再轮询。
          if (
            state.status !== "ready" &&
            state.status !== "error" &&
            state.status !== "idle"
          )
            timer = setTimeout(pollModelStatus, 2000);
        }
      } catch {
        if (!stopped) timer = setTimeout(pollModelStatus, 3000);
      }
    }
    void pollModelStatus();
    return () => {
      stopped = true;
      if (timer) clearTimeout(timer);
    };
  }, []);
  const loading = task?.status === "processing";
  // 只在"纯加载"阶段用不定进度条；图像分割、结构推理这些阶段照实给百分比。
  const preparingModel =
    !!loading &&
    /导入|读取本地权重|读取权重|构建网络|构建管线|预热|加载模型到/i.test(
      task?.stage ?? "",
    );
  async function watch(id: string) {
    const pending = "qjqn-pending:" + user?.id;
    try {
      while (active.current) {
        const status = await service.getTask(id);
        if (!active.current) return;
        setTask(status);
        if (status.status === "success") {
          const model = await service.getModel(id);
          if (!active.current) return;
          setResult(model);
          setCurrent(asCurrent(model));
          localStorage.removeItem(pending);
          break;
        }
        if (status.status !== "processing") {
          setError(status.error ?? "任务已取消");
          localStorage.removeItem(pending);
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
    } catch (e) {
      if (active.current) {
        setError((e as Error).message);
        setTask(null);
      }
    }
  }
  useEffect(() => {
    if (!user) return;
    const id = localStorage.getItem("qjqn-pending:" + user.id);
    if (id) {
      setTask({ taskId: id, status: "processing" });
      void watch(id);
    }
  }, [user?.id]);
  // 从全局恢复的模型也要显示「已保存」，不然切回页面按钮又变回「保存模型」。
  useEffect(() => {
    const id = current?.porcelain?.id;
    if (!id || result) return;
    request<{ items: { taskId?: string; id?: string; saved?: boolean }[] }>(
      "/models",
    )
      .then((data) => {
        const hit = (data.items ?? []).find(
          (item) => (item.taskId ?? item.id) === id,
        );
        if (hit?.saved) setSaved(true);
      })
      .catch(() => undefined);
  }, [current?.porcelain?.id, result]);
  async function upload(file: File, mouth: MouthChoice, heightCm?: string) {
    setError("");
    setResult(null);
    setSaved(false);
    try {
      const created = await service.reconstruct(file, mode, mouth, heightCm);
      setTask(created);
      localStorage.setItem("qjqn-pending:" + user?.id, created.taskId);
      await watch(created.taskId);
    } catch (e) {
      setError((e as Error).message);
      setTask(null);
    }
  }
  async function remove() {
    const targetId = result?.porcelain.id ?? current?.porcelain?.id;
    if (!targetId) return;
    try {
      await service.deleteModel(targetId);
      setResult(null);
      setTask(null);
      clearCurrent();
      setSaved(false);
      setConfirmDelete(false);
    } catch (e) {
      setError((e as Error).message);
    }
  }
  const shown =
    result ??
    (current?.porcelain
      ? {
          porcelain: current.porcelain,
          modelUrl: current.modelUrl,
          previewUrl: current.previewUrl,
          engine: current.engine,
          heatmapUrl: current.heatmapUrl,
          report: current.report,
          note: "",
        }
      : null);
  // 切到别的页面再回来时 result 会丢，但全局的 current 还在，介绍要从它这里补。
  const recognition = result?.recognition ?? current?.recognition ?? null;
  const preferFullMesh = result?.mode === "multiview" || shown?.engine === "hunyuan";
  const viewerModelUrl = preferFullMesh
    ? shown?.modelUrl ?? shown?.previewUrl
    : shown?.previewUrl ?? shown?.modelUrl;
  const mouthProjection = shown?.porcelain.textureProjection;
  const mouthLabel = mouthProjection?.mouthSource && {
    open: "敞口",
    covered: "有盖／封闭",
    unknown: "待确认，可选择器口状态后重新复原",
  }[mouthProjection.mouth ?? "unknown"];
  return (
    <div className="page-shell">
      <h1 className="font-display text-3xl">瓷器三维复原</h1>
      <p className="mt-2 text-sm text-ink-soft">
        上传器物照片。快速模式按照片轮廓成网格、比例可测量，精细模式补全器口与双耳。
        重建完可以{" "}
        <Link to="/fingerprint" className="text-gold underline">以形搜形</Link>
        ，在馆藏里找形制最接近的器物。
      </p>
      <p className="mt-1 text-xs text-ink-soft">
        能绕器物拍一圈的话，用{" "}
        <Link to="/multiview" className="text-gold underline">环绕建档</Link>{" "}
        拿真实几何（多点摄影测量，慢一些）。
      </p>
      {preload && (
        <div
          className={
            "mt-5 flex flex-wrap items-center justify-between gap-2 border px-4 py-3 text-sm " +
            (preload.status === "error"
              ? "border-red-300 bg-red-50 text-red-800"
              : preload.status === "ready"
                ? "border-emerald-300 bg-emerald-50 text-emerald-800"
                : "border-gold/30 bg-gold/5 text-ink-soft")
          }
        >
          <span>
            三维引擎：{preload.status === "idle" ? "待命，上传后自动加载" : preload.stage}
          </span>
          <span>
            {preload.status === "ready"
              ? `${preload.device.toUpperCase()} · 可立即重建`
              : preload.status === "error"
                ? (preload.error ?? "加载失败")
                : "网页可正常浏览，模型正在后台准备"}
          </span>
        </div>
      )}
      {!user ? (
        <div className="panel mt-8 p-5">
          <Link className="btn-gold w-full" to="/auth?next=/reconstruction">
            登录后上传并保存模型
          </Link>
        </div>
      ) : (
        <div className="mt-6 grid gap-5 sm:mt-8 sm:gap-8 lg:grid-cols-[340px_1fr]">
          <UploadPanel
            loading={!!loading}
            onReconstruct={upload}
            mode={mode}
            onModeChange={setMode}
            hunyuanAvailable={hunyuanAvailable}
          />
          <div className="panel relative h-[360px] overflow-hidden sm:h-[480px]">
            {loading ? (
              <div className="flex h-full flex-col items-center justify-center gap-4 p-4 sm:gap-5 sm:p-8">
                <span className="h-10 w-10 animate-spin rounded-full border-2 border-gold/30 border-t-gold" />
                <p role="status">{task?.stage ?? "等待处理"}</p>
                {mode === "hunyuan" && /结构推理/.test(task?.stage ?? "") && (
                  <p className="text-xs text-ink-soft">
                    扩散去噪中，通常 30–60 秒；这一步进度条不会动。
                  </p>
                )}
                <progress
                  aria-label="重建进度"
                  max={100}
                  value={preparingModel ? undefined : (task?.progress ?? 0)}
                  className="w-full accent-gold"
                />
                <span>
                  {preparingModel
                    ? "模型加载中，通常十几秒，首次会更久"
                    : `${task?.progress ?? 0}%`}
                </span>
                <button
                  className="btn-ghost"
                  onClick={() =>
                    request("/task/" + task?.taskId, {
                      method: "DELETE",
                    }).catch((e) => setError(e.message))
                  }
                >
                  取消任务
                </button>
              </div>
            ) : shown ? (
              <>
                <PorcelainViewer
                  photoTexture={!!shown.porcelain.textureProjection}
                  frontAccurate={!!shown.porcelain.textureProjection?.geometry}
                  modelUrl={viewerModelUrl ?? undefined}
                  heatmapUrl={shown.heatmapUrl ?? undefined}
                  showHeatmap={heatmap}
                  shape={shown.porcelain.shape}
                  glaze={shown.porcelain.glaze}
                  parts={shown.porcelain.parts}
                  showControls
                />
                <button
                  className="btn-ghost absolute right-2 top-2 !min-h-9 max-w-36 !px-2 !py-1.5 !text-[11px] sm:right-4 sm:top-4 sm:max-w-none sm:!px-3 sm:!text-xs"
                  onClick={() => setHeatmap(!heatmap)}
                >
                  {heatmap ? "显示纹理" : "显示可观测性热力图"}
                </button>
              </>
            ) : (
              <div className="flex h-full items-center justify-center text-sm text-ink-soft">
                上传照片后，三维模型将在此显示。
              </div>
            )}
          </div>
        </div>
      )}
      {error && (
        <p role="alert" className="panel mt-5 p-5 text-red-700">
          {error}
        </p>
      )}
      {mouthLabel && shown && !loading && (
        <p className="mt-3 text-sm text-ink-soft">
          器口 · {mouthLabel}
          {mouthProjection?.mouthSource === "user" && "（按所选状态生成）"}
          {mouthProjection?.mouthSource === "photo" && "（根据照片判断）"}
        </p>
      )}
      {shown && (
        <div className="panel mt-6 space-y-4 p-4 sm:p-6">
          <h2 className="font-display text-xl">{shown.porcelain.name}</h2>
          {result?.recognitionWarning ? (
            <p role="status" className="text-sm text-ink-soft">
              云端器型识别未完成。三维模型已生成，可以查看、保存或下载。
            </p>
          ) : (
            <>
              <p>识别器型：{recognition?.category || "未知"}</p>
              {recognition?.period && recognition.period !== "待定" ? (
                <p>
                  推测年代：{recognition.period}
                  {recognition.periodBasis && (
                    <span className="ml-2 text-xs text-ink-soft">
                      依据：{recognition.periodBasis}
                    </span>
                  )}
                </p>
              ) : (
                <p className="text-sm text-ink-soft">
                  推测年代：待定（照片里的器形与釉色不足以判断）
                </p>
              )}
            </>
          )}
          {shown.porcelain.textureProjection?.geometry && (
            <p className="text-sm text-ink-soft">
              正面轮廓和纹饰以照片为依据。想补全侧面、背面和底足细节，可添加同一器物的环绕照片。
            </p>
          )}
          {recognition?.features?.length ? (
            <p className="text-sm text-ink-soft">
              {recognition.features.join(" · ")}
            </p>
          ) : null}
          {shown.porcelain.measured && (
            <div className="rounded border border-gold/30 bg-gold/5 p-3 text-sm">
              <p className="text-gold">
                尺寸测量（通高 {shown.porcelain.measured.heightCm} cm
                {shown.porcelain.measured.heightSource === "estimated"
                  ? "，按器型推测"
                  : " 标定"}
                ）
              </p>
              <p className="mt-1">
                口径 {shown.porcelain.measured.mouthCm} cm · 最大腹径{" "}
                {shown.porcelain.measured.bellyCm} cm · 足径{" "}
                {shown.porcelain.measured.footCm} cm
              </p>
              <p className="mt-1 text-xs text-ink-soft">
                {shown.porcelain.measured.heightSource === "estimated"
                  ? "通高是按器型常见尺寸估的，口径和腹径会跟着等比变化；拿尺量一次通高重新生成，就是实测值。"
                  : "由照片轮廓直接换算，比例未经过模型改写，可用于与馆藏实测尺寸比对。"}
              </p>
            </div>
          )}
          {shown.porcelain.quality && (
            <div className="panel p-4 text-sm">
              <div className="flex items-baseline justify-between gap-3">
                <span className="eyebrow">重建质量</span>
                <Link to="/quality" className="text-xs text-gold underline">
                  查看五项明细
                </Link>
              </div>
              <div className="mt-2 flex items-baseline gap-2">
                <span className="font-display text-3xl leading-none text-gold tabular-nums">
                  {shown.porcelain.quality.score.toFixed(1)}
                </span>
                <span className="text-xs text-ink-soft">
                  / 100 · {shown.porcelain.quality.grade}
                </span>
              </div>
              <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-soft">
                {Object.entries(shown.porcelain.quality.items).map(([key, item]) => (
                  <span key={key}>
                    {item.name}
                    <span
                      className={
                        "ml-1 tabular-nums " +
                        (item.score >= 85
                          ? "text-emerald-700"
                          : item.score >= 70
                            ? "text-ink"
                            : "text-amber-700")
                      }
                    >
                      {item.score.toFixed(0)}
                    </span>
                  </span>
                ))}
              </div>
            </div>
          )}
          <div className="grid grid-cols-2 gap-3 sm:flex sm:flex-wrap">
            <button
              className="btn-gold"
              disabled={saved}
              onClick={async () => {
                try {
                  await request("/models/" + shown.porcelain.id + "/save", {
                    method: "POST",
                  });
                  setSaved(true);
                } catch (e) {
                  setError((e as Error).message);
                }
              }}
            >
              {saved ? "已保存" : "保存模型"}
            </button>
            <a
              href={shown.modelUrl ?? ""}
              download={shown.porcelain.id + ".glb"}
              className="btn-ghost"
            >
              下载完整GLB
            </a>
            <Link to="/timeline" className="btn-ghost">
              寻找历史器型
            </Link>
            <Link to="/fingerprint?mine=1" className="btn-ghost">
              以形搜形
            </Link>
            <Link to="/quality" className="btn-ghost">
              质量评分
            </Link>
            <Link to={`/multiview?from=${shown.porcelain.id}`} className="btn-ghost">
              补拍环绕照片
            </Link>
            <Link to="/ai-explain" className="btn-ghost">
              馆藏 AI 讲解
            </Link>
            {confirmDelete ? (
              <>
                <button
                  type="button"
                  className="btn-ghost border-red-600 text-red-700"
                  onClick={() => void remove()}
                >
                  确认删除
                </button>
                <button
                  type="button"
                  className="btn-ghost"
                  onClick={() => setConfirmDelete(false)}
                >
                  取消
                </button>
              </>
            ) : (
              <button
                type="button"
                className="btn-ghost border-red-600 text-red-700"
                onClick={() => setConfirmDelete(true)}
              >
                删除
              </button>
            )}
          </div>
          {shown.report && (
            <div className="grid gap-4 border-t border-ink/10 pt-4 text-sm sm:grid-cols-4">
              <p>顶点 {shown.report.vertices.toLocaleString()}</p>
              <p>面数 {shown.report.faces.toLocaleString()}</p>
              <p>水密：{shown.report.watertight ? "是" : "否"}</p>
              <p>耗时 {(shown.report.elapsedMs / 1000).toFixed(1)} 秒</p>
              <p className="sm:col-span-4 text-ink-soft">
                表面可观测性估计：可见{" "}
                {Math.round(shown.report.observedRatio * 100)}% · 推断{" "}
                {Math.round(shown.report.inferredRatio * 100)}%
              </p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
