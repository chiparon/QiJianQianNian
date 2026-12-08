import { Fragment, useEffect, useRef, useState } from "react";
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
import type { AgentEngine, CaptureEvidence, ModelInfo, MouthChoice, ReconstructTask, RefineMode } from "../../types/porcelain";
import { AgentTrace, AgentVersions } from "./AgentWorkbench";

const ENGINE_OPTIONS: { name: AgentEngine; label: string }[] = [
  { name: "auto", label: "自动选择可用引擎" },
  { name: "dgx", label: "DGX · 多视角几何 + PBR（需右侧图）" },
  { name: "hunyuan_cloud", label: "腾讯云混元 3D Pro" },
  { name: "tripo_cloud", label: "Tripo3D 云端" },
  { name: "hunyuan", label: "本地混元 2mini" },
  { name: "triposr", label: "本地 TripoSR" },
  { name: "silhouette", label: "离线轮廓" },
];

interface SavedReconstruction {
  taskId: string;
  created: number;
  status: string;
  name: string;
  currentVersion: string;
  saved: boolean;
}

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
    [mode, setMode] = useState<ReconstructMode>("agentic"),
    [agentEngine, setAgentEngine] = useState<AgentEngine>("auto"),
    [availableEngines, setAvailableEngines] = useState<string[]>(["silhouette"]),
    [multiviewEngines, setMultiviewEngines] = useState<string[]>([]),
    [imageEditing, setImageEditing] = useState(false),
    [enableMultiview, setEnableMultiview] = useState(true),
    [flatPrior, setFlatPrior] = useState(false),
    [reflectionCut, setReflectionCut] = useState(""),
    [submitting, setSubmitting] = useState(false),
    [history, setHistory] = useState<SavedReconstruction[]>([]),
    [hunyuanAvailable, setHunyuanAvailable] = useState(true),
    [preload, setPreload] = useState<ModelPreloadStatus | null>(null);
  const active = useRef(true);
  const watchRevision = useRef(0);
  useEffect(() => {
    active.current = true;
    return () => {
      active.current = false;
      watchRevision.current += 1;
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
        if (!stopped && engines) {
          setAvailableEngines(engines.filter((item) => item.available).map((item) => item.name));
          setMultiviewEngines(health.agentMultiviewEngines ?? []);
          setImageEditing(health.agentImageEditing === true);
        }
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
  const refining = task?.refinement?.status === "processing" || result?.refinement?.status === "processing"
    && task?.refinement == null;
  const currentId = current?.source === "uploaded" ? current.id : undefined;
  const pendingKey = "qjqn-pending:" + user?.id;
  // 只在"纯加载"阶段用不定进度条；图像分割、结构推理这些阶段照实给百分比。
  const preparingModel =
    !!loading &&
    /导入|读取本地权重|读取权重|构建网络|构建管线|预热|加载模型到/i.test(
      task?.stage ?? "",
    );
  async function watch(id: string) {
    const revision = ++watchRevision.current;
    const watching = () => active.current && revision === watchRevision.current;
    try {
      while (watching()) {
        const status = await service.getTask(id);
        if (!watching()) return;
        setTask(status);
        if (status.status === "success" && status.refinement?.status !== "processing") {
          const model = await service.getModel(id);
          if (!watching()) return;
          setResult(model);
          setCurrent(asCurrent(model));
          localStorage.removeItem(pendingKey);
          break;
        }
        if (status.status !== "processing" && status.status !== "success") {
          setError(status.error ?? "任务已取消");
          localStorage.removeItem(pendingKey);
          break;
        }
        await new Promise((resolve) => setTimeout(resolve, 1500));
      }
    } catch (e) {
      if (watching()) {
        setError((e as Error).message);
        setTask(null);
      }
    }
  }
  useEffect(() => {
    if (!user) return;
    const id = localStorage.getItem(pendingKey);
    if (id) {
      setTask({ taskId: id, status: "processing" });
      void watch(id);
    }
  }, [user?.id]);
  useEffect(() => {
    if (!user || !currentId || result || localStorage.getItem(pendingKey)) return;
    let ignore = false;
    void service.getModel(currentId, current?.version).then((model) => {
      if (ignore) return;
      setResult(model);
      if (model.refinement?.status === "processing") void watch(currentId);
    }).catch(() => undefined);
    return () => { ignore = true; };
  }, [user?.id, currentId, current?.version, result, pendingKey]);
  useEffect(() => {
    if (!user || loading || refining) return;
    let ignore = false;
    void request<{ items: SavedReconstruction[] }>("/models?mode=agentic&summary=true")
      .then(({ items }) => {
        if (!ignore) setHistory(items.filter((item) => item.status === "success"));
      }).catch(() => undefined);
    return () => { ignore = true; };
  }, [user?.id, loading, refining, result?.currentVersion]);
  // 从全局恢复的模型也要显示「已保存」，不然切回页面按钮又变回「保存模型」。
  useEffect(() => {
    const id = current?.porcelain?.id;
    if (!id) return;
    let ignore = false;
    request<{ items: { taskId?: string; id?: string; saved?: boolean }[] }>(
      "/models?summary=true",
    )
      .then((data) => {
        const hit = (data.items ?? []).find(
          (item) => (item.taskId ?? item.id) === id,
        );
        if (!ignore) setSaved(Boolean(hit?.saved));
      })
      .catch(() => undefined);
    return () => { ignore = true; };
  }, [current?.porcelain?.id]);
  async function upload(file: File, mouth: MouthChoice, heightCm?: string, capture?: CaptureEvidence) {
    setError("");
    const cut = reflectionCut ? Number(reflectionCut) / 100 : undefined;
    if (mode === "agentic" && cut !== undefined && !(cut >= .62 && cut <= .97)) {
      setError("器足线请填写 62%–97%，留空则自动检测。");
      return;
    }
    await startTask(() => mode === "agentic" || (mode === "hunyuan" && capture?.sideImage)
      ? service.reconstructAgentic(file, mode === "hunyuan" ? "hunyuan" : agentEngine, mode === "agentic" && enableMultiview, flatPrior ? "flat" : "auto", cut, capture, mouth)
      : service.reconstruct(file, mode, mouth, heightCm));
  }
  async function startTask(create: () => Promise<ReconstructTask>) {
    setError("");
    setResult(null);
    setSaved(false);
    setSubmitting(true);
    try {
      const created = await create();
      setTask(created);
      localStorage.setItem(pendingKey, created.taskId);
      await watch(created.taskId);
    } catch (e) {
      setError((e as Error).message);
      setTask(null);
    } finally {
      setSubmitting(false);
    }
  }
  async function refine(instruction: string, refineMode: RefineMode, base: string, visualReview: boolean) {
    if (!result || loading || refining || submitting) return;
    setError("");
    setSubmitting(true);
    try {
      const id = result.porcelain.id;
      const accepted = await service.refine(id, instruction, refineMode, base, visualReview);
      setTask((previous) => ({ ...previous, ...accepted }));
      localStorage.setItem(pendingKey, id);
      await watch(id);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }
  async function openHistory(item: SavedReconstruction) {
    setError("");
    setSubmitting(true);
    try {
      const model = await service.getModel(item.taskId);
      setTask(null);
      setResult(model);
      setSaved(item.saved);
      setHeatmap(false);
      setCurrent(asCurrent(model));
      if (model.refinement?.status === "processing") await watch(item.taskId);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
    }
  }
  async function selectVersion(version: string) {
    if (!result || submitting || loading || refining) return;
    if (version === (result.selectedVersion ?? result.currentVersion)) return;
    setSubmitting(true);
    setError("");
    try {
      const model = await service.getModel(result.porcelain.id, version);
      setTask(null);
      setResult(model);
      setCurrent(asCurrent(model));
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSubmitting(false);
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
      setHistory((items) => items.filter((item) => item.taskId !== targetId));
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
  const agentData = task?.mode === "agentic"
    ? { ...(result?.porcelain.id === task.taskId ? result : undefined), ...task }
    : !loading && result?.mode === "agentic" ? result : null;
  const agentId = task?.mode === "agentic" ? task.taskId : result?.porcelain.id;
  const cloudSelection = agentEngine === "auto"
    ? availableEngines.find((engine) => engine.endsWith("_cloud"))
    : agentEngine.endsWith("_cloud") ? agentEngine : undefined;
  const offerMultiview = imageEditing && !!cloudSelection && multiviewEngines.includes(cloudSelection);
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
        上传器物照片，查看从前景净化到模型质检的过程，并在初版上继续精修。
        重建完可以{" "}
        <Link to="/fingerprint" className="text-gold underline">以形搜形</Link>
        ，在馆藏里找形制最接近的器物。
      </p>
      <p className="mt-1 text-xs text-ink-soft">
        能绕器物拍一圈的话，用{" "}
        <Link to="/multiview" className="text-gold underline">环绕建档</Link>{" "}
        拿真实几何（多点摄影测量，慢一些）。
      </p>
      {preload && mode !== "agentic" && (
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
          <div className="space-y-4">
          <UploadPanel
            loading={!!loading || refining || submitting}
            onReconstruct={upload}
            mode={mode}
            onModeChange={setMode}
            dgx={mode === "agentic" && agentEngine === "dgx"}
            hunyuanAvailable={hunyuanAvailable}
            agentOptions={
              <div className="space-y-2 rounded-lg border border-gold/25 bg-gold/5 p-3 text-xs text-ink-soft">
                <label className="flex items-center justify-between gap-2">
                  生成引擎
                  <select value={agentEngine} disabled={loading || refining || submitting}
                    onChange={(event) => setAgentEngine(event.target.value as AgentEngine)}
                    className="min-w-0 rounded border border-ink/20 bg-paper px-2 py-1.5 text-ink">
                    {ENGINE_OPTIONS.map(({ name, label }) => <option key={name} value={name}
                      disabled={name !== "auto" && !availableEngines.includes(name)}>{label}</option>)}
                  </select>
                </label>
                {offerMultiview && (
                  <label className="flex items-center gap-2">
                    <input type="checkbox" checked={enableMultiview} disabled={loading || refining || submitting}
                      onChange={(event) => setEnableMultiview(event.target.checked)} className="accent-gold" />合成侧面与背面参考
                  </label>
                )}
                <label className="flex items-center gap-2">
                  <input type="checkbox" className="accent-gold" checked={flatPrior}
                    disabled={loading || refining || submitting} onChange={(event) => setFlatPrior(event.target.checked)} />
                  扁平器型（如抱月瓶）
                </label>
                <label className="flex flex-wrap items-center justify-between gap-2">
                  器足线（距原图顶部 %）
                  <input type="number" min={62} max={97} step={0.1} placeholder="自动" value={reflectionCut}
                    disabled={loading || refining || submitting} onChange={(event) => setReflectionCut(event.target.value)}
                    className="w-20 rounded border border-ink/20 bg-paper px-2 py-1 text-ink" />
                </label>
                <p>{agentEngine === "dgx" ? "净化后的照片发往已配置的 DGX。正、右视图必需，背、左视图可选。纹理由 2.1 Paint 生成。" : cloudSelection
                  ? (offerMultiview ? "云端引擎会处理上传照片，合成侧背视图属于推断。" : "云端引擎使用正面参考图。")
                  : "当前可用本地引擎，支持几何质检与本地快修。"}</p>
              </div>
            }
          />
          <details className="panel p-4">
            <summary className="cursor-pointer font-medium">导入外部 3D 模型优化</summary>
            <form className="mt-3 space-y-3 text-sm" onSubmit={(event) => {
              event.preventDefault();
              if (loading || refining || submitting) return;
              const body = new FormData(event.currentTarget);
              const model = body.get("model");
              if (model instanceof File && model.size > 160 * 1024 ** 2) {
                setError("GLB 文件不能超过 160 MiB。");
                return;
              }
              void startTask(() => service.importModel(body));
            }}>
              <label className="block">GLB 模型
                <input className="mt-1 block w-full text-xs" type="file" name="model" accept=".glb,model/gltf-binary" required disabled={loading || refining || submitting} />
              </label>
              <label className="block">配对原图（可选）
                <input className="mt-1 block w-full text-xs" type="file" name="photo" accept="image/*" disabled={loading || refining || submitting} />
              </label>
              <label className="flex items-center gap-2">
                <input type="checkbox" className="accent-gold" name="shapePrior" value="flat" disabled={loading || refining || submitting} />扁平器型（如抱月瓶）
              </label>
              <button type="submit" className="btn-gold w-full disabled:opacity-45" disabled={loading || refining || submitting}>导入并质检</button>
            </form>
          </details>
          </div>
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
      {user && history.length > 0 && (
        <details className="panel mt-5 p-4 text-sm">
          <summary className="cursor-pointer">智能体重建记录</summary>
          <ul className="mt-3 grid gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {history.map((item) => (
              <li key={item.taskId}>
                <button type="button" disabled={!!loading || refining || submitting} aria-pressed={item.taskId === currentId}
                  onClick={() => void openHistory(item)}
                  className="flex w-full cursor-pointer justify-between gap-2 rounded border border-ink/10 px-3 py-2 text-left hover:border-gold/50 focus-visible:outline-2 focus-visible:outline-gold disabled:cursor-default disabled:opacity-45 aria-pressed:border-gold aria-pressed:bg-gold/10">
                  <span>{item.name} · {item.currentVersion}</span>
                  <time className="text-xs text-ink-soft">{new Date(item.created * 1000).toLocaleDateString("zh-CN")}</time>
                </button>
              </li>
            ))}
          </ul>
        </details>
      )}
      {agentData && agentId && (
        <Fragment key={agentId}>
          <AgentTrace data={agentData} ready={!loading && !!result} />
          <AgentVersions data={agentData} ready={!loading && !!result}
            selectedVersion={result?.selectedVersion ?? result?.currentVersion}
            switching={submitting || !!refining} onSelectVersion={(version) => void selectVersion(version)}
            deepAvailable={imageEditing && !!agentData.resolvedEngine && agentData.resolvedEngine.endsWith("_cloud")
              && availableEngines.includes(agentData.resolvedEngine)}
            onRefine={(instruction, refineMode, base, visualReview) => void refine(instruction, refineMode, base, visualReview)}
            onCancel={() => { void request("/task/" + agentId, { method: "DELETE" }).catch((e) => setError(e.message)); }} />
        </Fragment>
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
                      {key === "silhouette" && result?.resolvedEngine === "external-glb" && !result.purifiedImageUrl
                        ? "未配对照片"
                        : item.score.toFixed(0)}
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
            <Link to="/comparison" className="btn-ghost">
              形态对比
            </Link>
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
