import { useEffect, useRef, useState } from "react";
import type { DragEvent, ChangeEvent } from "react";
import { Capacitor } from "@capacitor/core";
import {
  Camera,
  CameraDirection,
  CameraErrorCode,
  MediaTypeSelection,
} from "@capacitor/camera";
import type { MediaResult } from "@capacitor/camera";
import { CaptureAdvice, CaptureGuide, CaptureOverlay } from "./CaptureGuide";
import { analyzeCapture } from "./captureAnalysis";
import type { CaptureAnalysis } from "./captureAnalysis";
import type { CaptureEvidence, MouthChoice } from "../../types/porcelain";

export type ReconstructMode = "agentic" | "silhouette" | "hunyuan";

interface UploadPanelProps {
  onReconstruct: (file: File, mouth: MouthChoice, heightCm?: string, capture?: CaptureEvidence) => void;
  loading?: boolean;
  mode?: ReconstructMode;
  onModeChange?: (mode: ReconstructMode) => void;
  hunyuanAvailable?: boolean;
  dgx?: boolean;
  agentOptions?: React.ReactNode;
}

export function UploadPanel({
  onReconstruct,
  loading,
  mode = "silhouette",
  onModeChange,
  hunyuanAvailable = true,
  dgx = false, agentOptions,
}: UploadPanelProps) {
  const inputRef = useRef<HTMLInputElement>(null);
  const cameraRef = useRef<HTMLInputElement>(null);
  const sideInputRef = useRef<HTMLInputElement>(null);
  const sideCameraRef = useRef<HTMLInputElement>(null);
  const inspection = useRef({ front: 0, side: 0 });
  const [file, setFile] = useState<File | null>(null);
  const [mouth, setMouth] = useState<MouthChoice>("auto");
  const [heightCm, setHeightCm] = useState("");
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [checking, setChecking] = useState(false);
  const [picking, setPicking] = useState(false);
  const [pickError, setPickError] = useState("");
  const [analysis, setAnalysis] = useState<CaptureAnalysis | null>(null);
  const [sideAnalysis, setSideAnalysis] = useState<CaptureAnalysis | null>(null);
  const [sideImage, setSideImage] = useState<File | null>(null);
  const [sidePreview, setSidePreview] = useState<string | null>(null);
  const [sideChecking, setSideChecking] = useState(false);
  const [showOverlay, setShowOverlay] = useState(true);
  const [depthEdit, setDepthEdit] = useState("");
  const [extraViews, setExtraViews] = useState<CaptureEvidence["extraViews"]>({});
  const pairedMode = mode === "agentic" || mode === "hunyuan";
  const roughRatio = analysis?.bodyRatio && sideAnalysis?.bodyRatio
    ? Math.min(1.15, Math.max(.22, sideAnalysis.bodyRatio / analysis.bodyRatio)) : undefined;
  const ratio = depthEdit === "" ? roughRatio : Number(depthEdit);
  const validOverride = depthEdit === "" || (Number.isFinite(ratio) && ratio! >= .22 && ratio! <= 1.15);
  const checks = analysis?.checks ?? [];

  useEffect(() => () => { if (preview) URL.revokeObjectURL(preview); }, [preview]);
  useEffect(() => () => { if (sidePreview) URL.revokeObjectURL(sidePreview); }, [sidePreview]);

  const acceptFile = (f: File | undefined, target: "front" | "side" = "front") => {
    if (loading || !f || !f.type.startsWith("image/")) return;
    const request = ++inspection.current[target];
    const isSide = target === "side";
    const setResult = isSide ? setSideAnalysis : setAnalysis;
    const setPending = isSide ? setSideChecking : setChecking;
    setDepthEdit("");
    setPickError("");
    if (isSide) {
      setSideImage(f);
      setSidePreview(URL.createObjectURL(f));
    } else {
      setExtraViews({});
      setFile(f);
      setPreview(URL.createObjectURL(f));
    }
    setResult(null);
    setPending(true);
    void analyzeCapture(f).then(result => {
      if (inspection.current[target] === request) setResult(result);
    }).catch(() => {
      if (inspection.current[target] === request) setPickError("无法自动检查照片，可换一张清晰的照片。");
    }).finally(() => {
      if (inspection.current[target] === request) setPending(false);
    });
  };

  const clearSide = () => {
    inspection.current.side++;
    setSideImage(null); setSidePreview(null); setSideAnalysis(null); setSideChecking(false); setDepthEdit("");
  };

  async function mediaResultToFile(result: MediaResult, prefix: string) {
    const source =
      result.webPath ??
      (result.uri ? Capacitor.convertFileSrc(result.uri) : undefined);
    if (!source) throw new Error("没有读取到照片，请重试。");
    const response = await fetch(source);
    if (!response.ok) throw new Error("照片读取失败，请重试。");
    const blob = await response.blob();
    const format = result.metadata?.format?.replace("jpeg", "jpg") || "jpg";
    return new File([blob], `${prefix}-${Date.now()}.${format}`, {
      type: blob.type || `image/${format === "jpg" ? "jpeg" : format}`,
    });
  }

  function isCancelled(error: unknown) {
    const code = (error as { code?: string })?.code;
    return (
      code === CameraErrorCode.TakePhotoCancelled ||
      code === CameraErrorCode.ChooseMediaCancelled
    );
  }

  async function takePhoto(target: "front" | "side" = "front") {
    if (!Capacitor.isNativePlatform()) {
      (target === "front" ? cameraRef : sideCameraRef).current?.click();
      return;
    }
    setPicking(true);
    setPickError("");
    try {
      const photo = await Camera.takePhoto({
        cameraDirection: CameraDirection.Rear,
        quality: 92,
        targetWidth: 2048,
        targetHeight: 2048,
        correctOrientation: true,
        saveToGallery: false,
        editable: "no",
        includeMetadata: true,
      });
      acceptFile(await mediaResultToFile(photo, "camera"), target);
    } catch (error) {
      if (!isCancelled(error))
        setPickError(
          (error as Error).message || "无法打开相机，请检查相机权限。",
        );
    } finally {
      setPicking(false);
    }
  }

  async function choosePhoto(target: "front" | "side" = "front") {
    if (!Capacitor.isNativePlatform()) {
      (target === "front" ? inputRef : sideInputRef).current?.click();
      return;
    }
    setPicking(true);
    setPickError("");
    try {
      const gallery = await Camera.chooseFromGallery({
        mediaType: MediaTypeSelection.Photo,
        allowMultipleSelection: false,
        quality: 92,
        targetWidth: 2048,
        targetHeight: 2048,
        correctOrientation: true,
        includeMetadata: true,
      });
      const selected = gallery.results[0];
      if (selected) acceptFile(await mediaResultToFile(selected, "gallery"), target);
    } catch (error) {
      if (!isCancelled(error))
        setPickError(
          (error as Error).message || "无法读取相册，请检查照片权限。",
        );
    } finally {
      setPicking(false);
    }
  }

  const onDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    acceptFile(e.dataTransfer.files?.[0]);
  };

  const onPick = (e: ChangeEvent<HTMLInputElement>, target: "front" | "side" = "front") => {
    acceptFile(e.target.files?.[0], target);
    e.target.value = "";
  };

  return (
    <div className="panel flex flex-col gap-4 p-4 sm:gap-5 sm:p-6">
      <div>
        <span className="eyebrow">拍摄 / 选择瓷器图片</span>
        <p className="mt-2 text-sm leading-relaxed text-ink-soft">
          正面拍摄，完整保留器口与器足；避免强反光和杂乱背景。
        </p>
      </div>

      <div
        className="grid grid-cols-1 gap-2 sm:grid-cols-2"
        role="radiogroup"
        aria-label="重建模式"
      >
        {(
          [
            {
              value: "agentic" as const,
              title: "智能体重建",
              detail: "净化、质检与返工",
              hint: "可比较版本并继续精修",
            },
            {
              value: "silhouette" as const,
              title: "快速",
              detail: "照片轮廓 · 约 1 秒",
              hint: "比例可测量，纯 CPU，无需加载模型",
            },
            {
              value: "hunyuan" as const,
              title: "精细",
              detail: "约 1 分钟 · 约 50 万面",
              hint: "补全器口与双耳，适合带耳带流",
            },
          ]
        ).map((item) => {
          const selected = mode === item.value;
          const disabled =
            loading || (item.value === "hunyuan" && !hunyuanAvailable);
          return (
            <button
              key={item.value}
              type="button"
              role="radio"
              aria-checked={selected}
              disabled={disabled}
              onClick={() => onModeChange?.(item.value)}
              className={
                "rounded-lg border px-3 py-2.5 text-left transition-colors disabled:cursor-not-allowed disabled:opacity-50 " +
                (selected
                  ? "border-gold bg-gold/10"
                  : "border-ink/15 bg-ivory/60 hover:border-gold/50")
              }
            >
              <span className="flex items-center justify-between">
                <span className="text-sm font-medium">{item.title}</span>
                {selected && <span className="text-[11px] text-gold">已选</span>}
              </span>
              <span className="mt-0.5 block text-[11px] leading-4 text-ink-soft">
                {item.detail}
              </span>
              <span className="mt-0.5 block text-[11px] leading-4 text-ink-soft/80">
                {item.hint}
              </span>
            </button>
          );
        })}
      </div>
      {mode === "agentic" && agentOptions}
      {mode === "hunyuan" && hunyuanAvailable && (
        <p className="-mt-1 text-[11px] leading-5 text-ink-soft">
          精细模式第一次使用要先加载模型，约 2–3 分钟；之后每次 1 分钟左右。
        </p>
      )}
      {mode === "silhouette" && (
        <p className="-mt-1 text-[11px] leading-5 text-ink-soft">
          快速模式不加载生成模型，按秒出网格，比例原样保留；通高留给系统按器型推测，自己量过再填更准。
        </p>
      )}

      <CaptureGuide />

      <div
        role="button"
        tabIndex={0}
        aria-label="选择正面照片"
        onClick={() => !loading && void choosePhoto()}
        onKeyDown={event => {
          if (!loading && (event.key === "Enter" || event.key === " ")) { event.preventDefault(); void choosePhoto(); }
        }}
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        className={
          "flex min-h-[180px] cursor-pointer flex-col items-center justify-center gap-3 rounded-lg border border-dashed p-3 text-center transition-colors sm:min-h-[240px] sm:p-4 " +
          (dragging
            ? "border-gold bg-gold/5"
            : "border-ink/25 hover:border-gold/60")
        }
      >
        {preview ? (
          <div className="relative inline-block max-w-full">
            <img src={preview} alt="预览" className="block max-h-44 max-w-full sm:max-h-56" />
            {showOverlay && analysis && <CaptureOverlay analysis={analysis} />}
          </div>
        ) : (
          <>
            <span className="text-3xl text-gold">＋</span>
            <span className="text-sm text-ink-soft">
              拖入图片，或使用下方按钮
            </span>
          </>
        )}
      </div>

      <input
        ref={inputRef}
        type="file"
        accept="image/*"
        hidden
        onChange={event => onPick(event)}
      />
      <input
        ref={cameraRef}
        type="file"
        accept="image/*"
        capture="environment"
        hidden
        onChange={event => onPick(event)}
      />

      <div className="grid grid-cols-2 gap-3">
        <button
          type="button"
          className="btn-gold"
          disabled={picking || loading}
          onClick={() => void takePhoto()}
        >
          {picking ? "请稍候…" : "手机拍照"}
        </button>
        <button
          type="button"
          className="btn-ghost"
          disabled={picking || loading}
          onClick={() => void choosePhoto()}
        >
          从相册选择
        </button>
      </div>

      {pickError && (
        <p role="alert" className="text-xs leading-5 text-red-700">
          {pickError}
        </p>
      )}

      {(checking || checks.length > 0) && (
        <div
          className="space-y-2 border-t border-ink/10 pt-4"
          aria-live="polite"
        >
          <p className="text-xs text-ink-soft">
            {checking ? "正在检查照片…" : "拍摄质量检查"}
          </p>
          {!checking &&
            checks.map((check) => (
              <div
                key={check.label}
                className="flex items-center justify-between gap-3 text-xs"
              >
                <span>
                  {check.passed ? "✓" : "!"} {check.label}
                </span>
                <span
                  className={
                    check.passed ? "text-emerald-700" : "text-amber-700"
                  }
                >
                  {check.detail}
                </span>
              </div>
            ))}
        </div>
      )}

      {analysis && (
        <>
          <label className="flex items-center gap-2 text-xs text-ink-soft">
            <input type="checkbox" checked={showOverlay} onChange={event => setShowOverlay(event.target.checked)} className="accent-gold" />
            显示拍摄诊断标注
          </label>
          <CaptureAdvice analysis={analysis} agentic={pairedMode} disabled={loading || picking} onReplace={() => void choosePhoto()} />
          {(analysis.risks.includes("side-shadow") || analysis.risks.includes("plain-glaze")) && (
            <p className="rounded border border-gold/25 bg-gold/5 p-2 text-xs leading-5 text-ink-soft">
              {analysis.risks.includes("plain-glaze") ? "疑似单色低纹理釉面。" : ""}
              {analysis.risks.includes("side-shadow") ? "照片有明显明暗落差，建议用柔和光线并让镜头与器腹齐平。" : ""}
              {pairedMode ? "本地重建会复核阴影、口沿和圆器轮廓。" : ""}
            </p>
          )}
        </>
      )}

      {pairedMode && file && (
        <details className="rounded-lg border border-gold/30 bg-gold/5 p-3 text-xs">
          <summary className="cursor-pointer font-medium">{dgx ? "上传右侧 90° 实拍图（DGX 必需）" : "补充一张 90° 侧面实拍图（可选）"}</summary>
          <p className="mt-2 leading-5 text-ink-soft">扁壶和扁瓶尤其适用。保持器物完整入镜，手机与器腹齐平。</p>
          <input type="file" accept="image/*" ref={sideInputRef} hidden onChange={event => onPick(event, "side")} />
          <input type="file" accept="image/*" capture="environment" ref={sideCameraRef} hidden onChange={event => onPick(event, "side")} />
          <div className="mt-2 flex flex-wrap gap-2">
            <button type="button" className="btn-ghost !min-h-8 !px-2 !py-1 text-xs" disabled={loading || picking} onClick={() => void takePhoto("side")}>拍侧面</button>
            <button type="button" className="btn-ghost !min-h-8 !px-2 !py-1 text-xs" disabled={loading || picking} onClick={() => void choosePhoto("side")}>选择侧面照片</button>
            {sideImage && <button type="button" className="text-gold underline" disabled={loading} onClick={clearSide}>清空侧面图</button>}
          </div>
          {dgx && (["back", "left"] as const).map(k => <label key={k} className="block mt-2">
            {k === "back" ? "背面 180°" : "左侧 90°"}（可选）
            <input type="file" accept="image/*" disabled={loading} onChange={e => {
              const f = e.target.files?.[0]; setExtraViews(prev => ({ ...prev, [k]: f }));
            }} />
          </label>)}
          {sidePreview && <div className="relative mt-3 inline-block max-w-full">
            <img src={sidePreview} alt="侧面预览" className="block max-h-36 max-w-full rounded" />
            {showOverlay && sideAnalysis && <CaptureOverlay analysis={sideAnalysis} />}
          </div>}
          {sideImage && <div className="mt-2 space-y-2 leading-5 text-ink-soft" aria-live="polite">
            {sideChecking ? <p>正在检查侧面照片…</p> : sideAnalysis && <p>侧面体检 · {sideAnalysis.checks.find(check => check.label === "器型完整")?.detail}</p>}
            {ratio !== undefined && validOverride && <p className="font-medium text-ink">基于正面与侧面照片{depthEdit === "" ? "初估" : "手动约束"}：腹部厚宽比 ≈ {ratio.toFixed(2)}。{ratio < .78 ? "疑似扁腹，出模后会核对侧面厚度。" : "接近较厚或圆腹器型。"}</p>}
            {roughRatio === undefined && !sideChecking && <p>预览暂未测出比例。提交后会用净化轮廓重新核验。</p>}
            <label className="flex items-center justify-between gap-2">
              手动调整（留空由后端核验）
              <input type="number" min=".22" max="1.15" step=".01" value={depthEdit} disabled={loading}
                onChange={event => setDepthEdit(event.target.value)} placeholder={roughRatio?.toFixed(2) ?? "自动"}
                className="w-20 rounded border border-ink/20 bg-paper px-2 py-1" />
            </label>
            {!validOverride && <p role="alert" className="text-red-700">厚宽比请填写 0.22–1.15。</p>}
          </div>}
        </details>
      )}

      {file && (
        <label className="flex items-center gap-2 text-xs text-ink-soft">
          器口
          <select
            className="min-w-0 flex-1 rounded border border-ink/20 bg-transparent px-2 py-2 text-ink"
            value={mouth}
            disabled={loading}
            onChange={(event) => setMouth(event.target.value as MouthChoice)}
          >
            <option value="auto">自动判断</option>
            <option value="open">敞口</option>
            <option value="covered">有盖／封闭</option>
          </select>
        </label>
      )}
      {file && mode === "silhouette" && (
        <label className="flex items-center gap-2 text-xs text-ink-soft">
          通高（cm，可不填）
          <input
            className="min-w-0 flex-1 rounded border border-ink/20 bg-transparent px-2 py-2 text-ink"
            inputMode="decimal"
            placeholder="留空按器型推测，例如 32.1"
            value={heightCm}
            disabled={loading}
            onChange={(event) => setHeightCm(event.target.value)}
          />
        </label>
      )}
      <button
        type="button"
        className="btn-gold disabled:cursor-not-allowed disabled:opacity-50"
        disabled={!file || loading || checking || (dgx && !sideImage) || (pairedMode && (sideChecking || !validOverride))}
        onClick={() =>
          file &&
          onReconstruct(
            file,
            mouth,
            mode === "silhouette" ? heightCm.trim() || undefined : undefined,
            {
              risks: analysis?.risks ?? [],
              extraViews: dgx ? extraViews : undefined,
              sideImage: pairedMode ? sideImage ?? undefined : undefined,
              depthHint: roughRatio,
              depthOverride: depthEdit === "" ? undefined : ratio,
            },
          )
        }
      >
        {loading ? "正在复原…" : "开始三维复原"}
      </button>
    </div>
  );
}

export default UploadPanel;
