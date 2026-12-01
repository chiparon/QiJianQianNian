import { useEffect, useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { useCatalog } from "../../stores/Platform";
import { usePorcelainModel } from "../../stores/PorcelainModelManager";
import { FingerprintService } from "../../services/FingerprintService";
import type {
  FingerprintMetrics,
  FingerprintSchema,
  FingerprintSearchResult,
} from "../../services/FingerprintService";
import { backendEndpoint } from "../../api/client";

/** 特征条形图：把 14 维指纹画成可读的横向条，避免只看一串数字。 */
function FeatureBars({
  result,
  schema,
}: {
  result: FingerprintSearchResult;
  schema: FingerprintSchema | null;
}) {
  const values = result.fingerprint.values;
  const keys = result.fingerprint.keys;
  // 每一维用它在全库里的量级做归一，条长才有可比性。
  const ranges = useMemo(() => {
    const map: Record<string, number> = {};
    for (const key of keys) {
      const value = Math.abs(values[key] ?? 0);
      map[key] = Math.max(value, key.startsWith("harm") ? 1 : 0.001);
    }
    return map;
  }, [keys, values]);
  return (
    <div className="grid gap-x-6 gap-y-2 sm:grid-cols-2">
      {keys.map((key) => {
        const value = values[key] ?? 0;
        const label = schema?.labels[key]?.name ?? key;
        const note = schema?.labels[key]?.note ?? "";
        const width = Math.min(100, (Math.abs(value) / ranges[key]) * 100);
        return (
          <div key={key} className="text-xs" title={note}>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-ink-soft">{label}</span>
              <span className="font-medium tabular-nums">{value.toFixed(3)}</span>
            </div>
            <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-ink/10">
              <div
                className={
                  "h-full rounded-full " +
                  (value < 0 ? "bg-slate-400" : "bg-gold/70")
                }
                style={{ width: `${width}%` }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

function MetricsPanel({ metrics }: { metrics: FingerprintMetrics }) {
  const misses = metrics.details.filter((row) => row.top1 !== row.truth);
  type ScoreRow = { top1: number; top3: number; top5: number; total: number };
  const rows: [string, ScoreRow][] = [["馆藏轮廓查询", metrics.category]];
  if (metrics.photoQuery) rows.push(["照片轮廓查询", metrics.photoQuery]);
  return (
    <div className="panel p-5">
      <span className="eyebrow">检索精度 · 留一验证</span>
      <p className="mt-2 text-xs leading-5 text-ink-soft">
        每次取一件当查询、其余 {metrics.total - 1} 件当库，看检索结果是否同器型。
        查询件的全部表征都不进库，权重与尺度也只由其余样本估计，指标可复现。
      </p>
      <div className="mt-4 space-y-3">
        {rows.map(([label, data]) => (
          <div key={label}>
            <p className="text-[11px] text-ink-soft">{label}</p>
            <div className="mt-1 grid grid-cols-3 gap-2 text-center">
              {(
                [
                  ["Top-1", data.top1],
                  ["Top-3", data.top3],
                  ["Top-5", data.top5],
                ] as const
              ).map(([name, value]) => (
                <div
                  key={name}
                  className="rounded border border-gold/25 bg-gold/5 py-2"
                >
                  <p className="font-display text-xl text-gold">
                    {(value * 100).toFixed(0)}%
                  </p>
                  <p className="text-[10px] text-ink-soft">{name}</p>
                </div>
              ))}
            </div>
          </div>
        ))}
      </div>
      <p className="mt-3 text-xs leading-5 text-ink-soft">
        按朝代检索：Top-3 {(metrics.dynasty.top3 * 100).toFixed(0)}%
        。朝代跨度大、同型延续久，单看形制不足以断代，这一项只作参考。
      </p>
      {misses.length > 0 && (
        <div className="mt-4 border-t border-ink/10 pt-3">
          <p className="text-xs text-ink-soft">未命中的 {misses.length} 件：</p>
          <ul className="mt-1.5 space-y-1 text-xs text-ink-soft">
            {misses.map((row) => (
              <li key={row.id}>
                {row.name}：馆藏归为「{row.truth}」，形制最接近「{row.top1}」
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default function Fingerprint() {
  const { items: porcelains, error: catalogError } = useCatalog();
  const { current } = usePorcelainModel();
  const [params] = useSearchParams();
  const [artifactId, setArtifactId] = useState(params.get("id") ?? "");
  const [useMine, setUseMine] = useState(params.get("mine") === "1");
  const [schema, setSchema] = useState<FingerprintSchema | null>(null);
  const [metrics, setMetrics] = useState<FingerprintMetrics | null>(null);
  const [result, setResult] = useState<FingerprintSearchResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    FingerprintService.schema().then(setSchema).catch(() => undefined);
    FingerprintService.metrics().then(setMetrics).catch(() => undefined);
  }, []);

  useEffect(() => {
    if (!porcelains.length || artifactId) return;
    const preferred = porcelains.find((item) => item.id === "cma-134979");
    setArtifactId((preferred ?? porcelains[0]).id);
  }, [porcelains, artifactId]);

  const mineUrl = current?.modelUrl ?? null;
  const target = useMine && mineUrl ? { modelUrl: mineUrl } : { artifactId };

  useEffect(() => {
    if (!useMine && !artifactId) return;
    if (useMine && !mineUrl) return;
    let alive = true;
    setLoading(true);
    setError("");
    FingerprintService.search(target, 5)
      .then((data) => {
        if (alive) setResult(data);
      })
      .catch((e: Error) => {
        if (alive) setError(e.message);
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, [artifactId, useMine, mineUrl]);

  const selected = porcelains.find((item) => item.id === artifactId);

  return (
    <div className="page-shell">
      <h1 className="font-display text-3xl">形制检索</h1>
      <p className="mt-2 max-w-3xl text-sm leading-relaxed text-ink-soft">
        把器物轮廓换算成 14 维形制指纹，在馆藏里找形制最接近的器物。
        指纹只看形状比例，不受尺寸大小、釉色和纹饰影响，所以「大罐」和「小罐」只要形制相同就会靠得很近。
      </p>

      <div className="panel mt-6 flex flex-wrap items-end gap-4 p-4 sm:p-5">
        <label className="flex min-w-56 flex-1 flex-col gap-1.5 text-xs text-ink-soft">
          查询器物
          <select
            className="rounded border border-ink/20 bg-transparent px-3 py-2 text-sm text-ink"
            value={useMine ? "__mine__" : artifactId}
            disabled={loading}
            onChange={(event) => {
              const value = event.target.value;
              if (value === "__mine__") {
                setUseMine(true);
              } else {
                setUseMine(false);
                setArtifactId(value);
              }
            }}
          >
            {mineUrl && (
              <option value="__mine__">
                我的重建：{current?.name ?? "上传器物"}
              </option>
            )}
            {porcelains.map((item) => (
              <option key={item.id} value={item.id}>
                {item.dynastyName} · {item.name}
              </option>
            ))}
          </select>
        </label>
        {!mineUrl && (
          <p className="text-xs text-ink-soft">
            想用自己的照片检索？先去{" "}
            <Link to="/reconstruction" className="text-gold underline">
              三维复原
            </Link>{" "}
            生成模型。
          </p>
        )}
        {result && (
          <p className="text-xs text-ink-soft">
            库内 {result.librarySize} 件 · 查询件本身已排除
          </p>
        )}
      </div>

      {(error || catalogError) && (
        <p role="alert" className="panel mt-5 p-5 text-sm text-red-700">
          {error || catalogError}
        </p>
      )}

      {loading && !result && (
        <p className="panel mt-5 p-5 text-sm text-ink-soft">正在计算形制指纹…</p>
      )}

      {result && (
        <div className="mt-6 grid gap-6 lg:grid-cols-[1fr_340px]">
          <div className="space-y-6">
            <div className="panel p-5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <span className="eyebrow">形制最接近的馆藏</span>
                <span className="text-xs text-ink-soft">
                  查询：{result.query.name}
                  {result.query.category ? `（${result.query.category}）` : ""}
                </span>
              </div>
              <ul className="mt-4 space-y-3">
                {result.results.map((hit, index) => (
                  <li key={hit.id}>
                    <Link
                      to={`/library/${hit.id}`}
                      className="flex items-center gap-4 rounded border border-ink/10 bg-ivory/50 p-3 transition-colors hover:border-gold/50"
                    >
                      <span className="w-5 shrink-0 text-center font-display text-lg text-gold">
                        {index + 1}
                      </span>
                      {hit.imageUrl && (
                        <img
                          src={backendEndpoint(hit.imageUrl)}
                          alt={hit.name}
                          loading="lazy"
                          className="h-16 w-16 shrink-0 rounded object-cover"
                        />
                      )}
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium">{hit.name}</p>
                        <p className="mt-0.5 text-xs text-ink-soft">
                          {hit.dynasty} · {hit.category}
                          {result.query.category && (
                            <span
                              className={
                                "ml-2 " +
                                (hit.sameCategory
                                  ? "text-emerald-700"
                                  : "text-amber-700")
                              }
                            >
                              {hit.sameCategory ? "同器型" : "异器型"}
                            </span>
                          )}
                          <span className="ml-2 text-ink-soft/70">
                            按{hit.matchedBy === "photo" ? "照片轮廓" : "馆藏轮廓"}匹配
                          </span>
                        </p>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-ink/10">
                          <div
                            className="h-full rounded-full bg-gold"
                            style={{ width: `${hit.similarity * 100}%` }}
                          />
                        </div>
                      </div>
                      <span className="shrink-0 font-display text-lg tabular-nums text-gold">
                        {(hit.similarity * 100).toFixed(1)}%
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
              <p className="mt-4 text-xs leading-5 text-ink-soft">
                相似度由加权欧氏距离映射而来，100% 表示形制完全一致。
                每件馆藏同时存了「馆藏轮廓」和「馆藏照片轮廓」两套指纹，
                取更接近的一套匹配，所以手机照片也能直接查；
                接近 100% 通常说明拍的就是馆藏里的这一件。
                跨朝代的高相似度往往说明这一器型被长期沿用，可以顺着看{" "}
                <Link
                  to={
                    selected
                      ? `/comparison?left=${selected.id}&right=${result.results[0]?.id ?? ""}`
                      : "/comparison"
                  }
                  className="text-gold underline"
                >
                  形态对比
                </Link>
                。
              </p>
            </div>

            <div className="panel p-5">
              <span className="eyebrow">形制指纹 · 14 维</span>
              <p className="mt-2 text-xs leading-5 text-ink-soft">
                {schema?.method ?? "轮廓归一化 + 比例特征 + 傅里叶描述子"}
                ；距离度量：{schema?.distance ?? "加权欧氏距离"}。
              </p>
              <div className="mt-4">
                <FeatureBars result={result} schema={schema} />
              </div>
            </div>
          </div>

          <div className="space-y-6">
            {metrics && <MetricsPanel metrics={metrics} />}
            <div className="panel p-5 text-xs leading-6 text-ink-soft">
              <span className="eyebrow">这套方法解决什么</span>
              <p className="mt-2">
                三维重建的终点不是「看起来像」，而是「可计算」。
                轮廓一旦变成向量，器物就能被检索、聚类和排序，
                博物馆的形制谱系整理才有可自动化的入口。
              </p>
              <p className="mt-2">
                局限也要说清楚：耳、流等附加构件会被算进轮廓，
                影响个别器物的判别；单看形制无法断代，朝代检索只作参考。
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}