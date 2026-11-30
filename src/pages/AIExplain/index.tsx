import { useState } from "react";
import { useSearchParams } from "react-router-dom";
import { PorcelainViewer } from "../../components/PorcelainViewer";
import { AIExplainPanel } from "../../components/AIExplainPanel";
import { useCatalog } from "../../stores/Platform";
import type { Porcelain } from "../../types/porcelain";

export default function AIExplain() {
  const { items, error, loading } = useCatalog();
  const [params, setParams] = useSearchParams();
  const artifactParam = params.get("artifact");
  const porcelain = items.find((item) => item.id === artifactParam) ?? items[0];

  return (
    <div className="page-shell">
      <h1 className="font-display text-3xl">AI瓷器讲解</h1>
      <p className="mt-2 text-sm text-ink-soft">
        点击三维器物部位，结合馆藏资料提问并查看来源。
      </p>
      {porcelain ? (
        <>
          <select
            aria-label="讲解器物"
            className="field mt-6 sm:w-auto sm:max-w-full"
            value={porcelain.id}
            onChange={(e) => {
              const next = new URLSearchParams(params);
              next.set("artifact", e.target.value);
              setParams(next, { replace: true });
            }}
          >
            {items.map((item) => (
              <option key={item.id} value={item.id}>
                {item.dynastyName} · {item.name}
              </option>
            ))}
          </select>
          <ArtifactExplanation key={porcelain.id} porcelain={porcelain} />
        </>
      ) : (
        <p className="mt-10">
          {error || (loading ? "加载馆藏…" : "馆藏数据为空")}
        </p>
      )}
    </div>
  );
}

function ArtifactExplanation({ porcelain }: { porcelain: Porcelain }) {
  const [part, setPart] = useState("body");

  return (
    <div className="mt-6 grid gap-5 sm:mt-8 sm:gap-8 lg:grid-cols-[1fr_400px]">
      <div>
        <div className="panel h-[360px] overflow-hidden sm:h-[440px] lg:h-[520px]">
          <PorcelainViewer
            photoTexture={!!porcelain.textureProjection}
            frontAccurate={
              porcelain.textureProjection?.geometry === "front-silhouette"
            }
            modelUrl={porcelain.modelUrl}
            shape={porcelain.shape}
            glaze={porcelain.glaze}
            parts={porcelain.parts}
            selectedPartId={part}
            onPartSelect={setPart}
            showControls
          />
        </div>
        <p className="mt-3 text-xs text-ink-soft">
          拖动旋转 · 滚轮缩放 · 右键平移 · 双击聚焦
        </p>
        {porcelain.imageUrl && (
          <img
            src={porcelain.imageUrl}
            alt={porcelain.name}
            className="mt-4 h-32 w-full object-contain sm:mt-5 sm:h-40"
          />
        )}
      </div>
      <AIExplainPanel
        porcelain={porcelain}
        selectedPartId={part}
        onSelectPart={setPart}
      />
    </div>
  );
}
