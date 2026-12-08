import { useRef, useState } from 'react'
import { ModelCompareViewer } from '../../components/ModelCompareViewer'
import type { SynchronizedOrbit } from '../../components/ModelCompareViewer'
import type { AgentDiagnosis, AgentTaskDetails, AgentVersion, RefineMode } from '../../types/porcelain'

const STEP_NAMES = [
  ['diagnose', '视觉诊断'],
  ['purify', '领域净化'],
  ['multiview', '多视角约束'],
  ['generate', '3D 生成'],
  ['critic', '联合质检'],
  ['retry', '自动返工'],
  ['refine', '人机精修'],
]

const DIAGNOSTIC_LABELS = [
  ['hasReflection', '桌面倒影'],
  ['hasWatermark', '画面水印'],
  ['hasSpecularGlare', '强高光'],
  ['hasOcclusion', '外物遮挡'],
  ['hasTilt', '拍摄倾斜'],
] as const

const VIEW_LABELS = { right: '右视 · 推断', back: '背视 · 推断', left: '左视 · 推断' }
const CUT_LABELS = { auto: '像素自动检测', manual: '手动设置', vlm: '视觉模型建议' }
const REFINE_ASSISTANT_ID = 'agent-refine-assistant'

function Diagnosis({ data }: { data: AgentDiagnosis }) {
  const flags = DIAGNOSTIC_LABELS.filter(([key]) => data[key] === true)
  if (data.source === 'unavailable' && flags.length === 0 && data.flatProfile !== true && !data.captureRisks?.length && !data.glazeEvidence) return <p>{data.summary}</p>
  return (
    <div className="space-y-2">
      <div className="flex flex-wrap gap-2">
        {[data.type, data.flatProfile && '扁平器型', data.axisSymmetric && '主体旋转对称',
          ...data.attachments, ...flags.map(([, label]) => label)].filter(Boolean).map((label, index) =>
          <span key={index} className="rounded-full border border-gold/35 bg-gold/10 px-3 py-1">{label}</span>)}
      </div>
      {data.regions.map((region) => <p key={region}>{region}</p>)}
      {!!data.captureRisks?.length && <p>拍摄风险 · {data.captureRisks.join('、')}</p>}
      {data.glazeEvidence?.lowTexture && <p>单色低纹理釉面{data.glazeEvidence.sideShadow && ' · 已抑制纹理里的强光影'}
        {data.glazeEvidence.overheadOpening && ' · 俯拍瓶口的暗影已排除出外壁贴图'}</p>}
    </div>
  )
}

function ImageComparison({ original, purified }: { original: string; purified: string }) {
  const [split, setSplit] = useState(50)
  return (
    <div className="max-w-xl">
      <div className="relative h-52 overflow-hidden rounded-lg border border-ink/10 bg-[#f0efeb] sm:h-64">
        <img className="absolute inset-0 h-full w-full object-contain" src={purified} alt="分割与净化后的参考图" />
        <img className="absolute inset-0 h-full w-full bg-[#f0efeb] object-contain" src={original} alt="上传原图"
          style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }} />
        <span aria-hidden className="absolute inset-y-0 w-px bg-white shadow" style={{ left: `${split}%` }} />
      </div>
      <label className="mt-2 flex items-center gap-3 text-xs text-ink-soft">
        原图
        <input type="range" min={0} max={100} value={split} aria-label="原图与净化图分界位置"
          onChange={(event) => setSplit(Number(event.target.value))} className="min-w-0 flex-1 accent-gold" />
        净化参考
      </label>
    </div>
  )
}

export function AgentTrace({ data, ready }: { data: AgentTaskDetails; ready: boolean }) {
  const trace = data.agentTrace ?? []
  const pair = data.diagnosis?.sideEvidence
  const withRound = trace.some(step => step.agent === 'round')
  const steps = data.resolvedEngine === 'external-glb' ? [['import', '外部模型导入'], ...STEP_NAMES]
    : pair ? [...STEP_NAMES.slice(0, 4), ['calibrate', '侧图厚度校准'], ...STEP_NAMES.slice(4)] : STEP_NAMES
  const visibleSteps = withRound ? [...steps.slice(0, -2), ['round', '圆器规整'], ...steps.slice(-2)] : steps
  const stepIndex = new Map(trace.map((step, index) => [step.agent, index]))
  const [selected, choose] = useState<{ agent: string; index?: number } | null>(null)
  const entryIndex = selected ? selected.index ?? stepIndex.get(selected.agent) : trace.length - 1
  const entry = entryIndex === undefined ? undefined : trace[entryIndex]
  const activeAgent = selected?.agent ?? entry?.agent
  const activeLabel = visibleSteps.find(([key]) => key === activeAgent)?.[1]
  const assessment = entry?.agent === 'critic'
    ? data.versions?.find((version) => version.id === entry.version)?.assessment
    : undefined
  const defects = assessment?.defects ?? entry?.defects
  const emptyMessage = activeAgent === 'retry'
    ? '这条记录暂无自动返工。生成流程会根据质检结果决定是否返工。'
    : activeAgent === 'refine'
      ? '这条记录暂无手动精修。'
      : '该步骤暂无执行记录。'
  return (
    <section className="panel mt-5 space-y-4 p-4 sm:p-6" aria-label="智能体协作时间轴">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="font-display text-xl">智能体协作时间轴</h2>
        {data.resolvedEngine && <span className="text-xs text-ink-soft">{data.resolvedEngine === 'external-glb' ? '外部 GLB' : data.resolvedEngine}</span>}
      </div>
      <div className="flex flex-wrap gap-2">
        {visibleSteps.map(([key, label]) => (
          <button type="button" key={key} aria-pressed={activeAgent === key}
            className={`cursor-pointer rounded-full border px-3 py-1.5 text-xs transition-colors focus-visible:outline-2 focus-visible:outline-gold ${activeAgent === key ? 'border-gold bg-gold/15' : 'border-ink/15 hover:border-gold/60'}`}
            onClick={() => choose({ agent: key })}>{label}</button>
        ))}
        {selected !== null && <button type="button" className="text-xs text-gold underline" onClick={() => choose(null)}>跟随进度</button>}
      </div>
      <div className="space-y-3 text-sm text-ink-soft">
        <div aria-live="polite">
          {entry ? (
            <p><strong className="text-ink">{entry.stage}{entry.version && ` · ${entry.version}`}</strong> · {assessment
              ? `${assessment.score.toFixed(1)} 分 · ${assessment.note}` : entry.summary}</p>
          ) : activeLabel && <p><strong className="text-ink">{activeLabel}</strong> · {emptyMessage}</p>}
        </div>
        {activeAgent === 'refine' && ready && (
          <a className="inline-block text-gold underline" href={`#${REFINE_ASSISTANT_ID}`}>前往 AI 精修助手</a>
        )}
        {entry?.agent === 'diagnose' && data.diagnosis && <Diagnosis data={data.diagnosis} />}
        {entry?.agent === 'purify' && data.originalImageUrl && (entry.imageUrl ?? data.purifiedImageUrl) ? (
          <ImageComparison original={data.originalImageUrl} purified={(entry.imageUrl ?? data.purifiedImageUrl)!} />
        ) : entry?.imageUrl && (
          <img className="max-h-72 w-auto max-w-full rounded-lg border border-ink/10 bg-[#f0efeb] object-contain"
            src={entry.imageUrl} alt={entry.agent === 'critic' ? '模型正、右、背、底四视图'
              : entry.agent === 'multiview' ? '正面参考与合成右、背、左视图' : entry.stage} />
        )}
        {entry?.agent === 'critic' && entry.topViewUrl && (
          <a className="inline-block text-gold underline" href={entry.topViewUrl} target="_blank" rel="noreferrer">查看本次质检的 TOP 俯视图</a>
        )}
        {entry?.agent === 'multiview' && entry.imageUrl && (
          <p>顺序为正面参考、合成右视、合成背视、合成左视。</p>
        )}
        {entry?.agent === 'multiview' && entry.imageUrl && entry.version === data.currentVersion && (
          <div className="flex flex-wrap gap-3">
            {Object.entries(data.multiviewUrls ?? {}).map(([key, url]) => (
              <a key={key} href={url} download className="text-gold underline">{data.resolvedEngine === 'dgx' ? ({right:'右视',back:'背视',left:'左视'}[key] + ' · 上传参考') : VIEW_LABELS[key as keyof typeof VIEW_LABELS]}</a>
            ))}
          </div>
        )}
        {pair && (activeAgent === 'multiview' || activeAgent === 'calibrate') && (
          <div className="space-y-2 rounded-lg border border-gold/25 p-3" aria-label="正面与侧面参考">
            <p>{pair.ratio === undefined ? pair.warning : `双图厚宽比 ${pair.ratio.toFixed(2)} · ${pair.source === 'manual' ? '手动调整' : '后端净化轮廓核验'}`}</p>
            {pair.source === 'manual' && pair.measuredRatio !== undefined && <p>后端测算原值 {pair.measuredRatio.toFixed(2)}</p>}
            <div className="grid grid-cols-2 gap-3">
              {(data.purifiedImageUrl ?? data.originalImageUrl) && <figure>
                <img className="h-36 w-full rounded bg-ivory object-contain" src={data.purifiedImageUrl ?? data.originalImageUrl} alt="正面参考图" />
                <figcaption>正面参考</figcaption>
              </figure>}
              <figure>
                <img className="h-36 w-full rounded bg-ivory object-contain" src={pair.purifiedUrl ?? pair.originalUrl} alt="用户提交的侧面参考图" />
                <figcaption>侧面参考</figcaption>
              </figure>
            </div>
            <a href={pair.originalUrl} target="_blank" rel="noreferrer" className="text-gold underline">查看侧面原图</a>
          </div>
        )}
        {entry?.reflectionCut && (
          <p className="rounded border border-gold/30 bg-gold/5 px-3 py-2">
            {CUT_LABELS[entry.reflectionCut.source]} · 器足线第 {entry.reflectionCut.row} / {entry.reflectionCut.height} 行
            （{Math.round(entry.reflectionCut.ratio * 1000) / 10}%） · 移除 {entry.reflectionCut.removedPixels.toLocaleString('zh-CN')} 个倒影区域像素
          </p>
        )}
        {!!defects?.length && <ul className="list-disc space-y-1 pl-5">{defects.map((item, i) => <li key={i}>{item}</li>)}</ul>}
        {entry?.warnings?.map((warning) => <p key={warning} className="text-amber-800">{warning}</p>)}
      </div>
      {trace.length > 1 && (
        <details className="border-t border-ink/10 pt-3 text-sm">
          <summary className="cursor-pointer text-ink-soft">全部执行记录</summary>
          <ol className="mt-3 space-y-2">
            {trace.map((step, index) => (
              <li key={index} className="flex items-baseline gap-3">
                <button type="button" className="min-w-24 text-left text-gold underline" onClick={() => choose({ agent: step.agent, index })}>
                  {step.version ? `${step.version} · ` : ''}{step.stage}
                </button>
                <span className="text-ink-soft">{step.summary}</span>
              </li>
            ))}
          </ol>
        </details>
      )}
    </section>
  )
}

const SOURCE_LABELS = { baseline: '原图直出', initial: '初版', imported: '外部 GLB', texture: '角向重贴图', 'side-calibrated': '侧图校准', auto: '自动返工', fast: '几何快修', deep: '定向重绘' }
const SCORE_LABELS = { geometry: '几何', 'geometry-vision': '联合' }
const CAPSULES = ['清理底缘局部凸起', '强化左右对称', '压扁侧面厚度', '拉平器口', '重绘模糊双耳']
const MOUTH_LABELS = { open: '敞口', sealed: '封口', covered: '有盖 · 保留', unknown: '待确认' }

function VersionCompare({ left, right }: { left: AgentVersion; right: AgentVersion }) {
  const sync = useRef<SynchronizedOrbit | null>(null)
  const axes = Object.entries(left.quality.items)
  const point = (index: number, score: number) => {
    const angle = index * Math.PI * 2 / axes.length - Math.PI / 2
    return [100 + 66 * score / 100 * Math.cos(angle), 92 + 66 * score / 100 * Math.sin(angle)]
  }
  const polygon = (scores: number[]) => scores.map((score, index) => point(index, score).join(',')).join(' ')
  const sameBasis = left.assessment.basis === right.assessment.basis
  const delta = sameBasis
    ? right.assessment.score - left.assessment.score
    : right.assessment.geometryScore - left.assessment.geometryScore
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-2 sm:gap-4">
        {[left, right].map((version) => (
          <div key={version.id} className="min-w-0 overflow-hidden rounded-lg border border-ink/10">
            <div className="flex flex-wrap justify-between gap-2 border-b border-ink/10 bg-ivory/60 px-3 py-2 text-xs">
              <span>{version.id} · {SOURCE_LABELS[version.source]}</span>
              <strong className="text-gold">{SCORE_LABELS[version.assessment.basis]} {version.assessment.score.toFixed(1)} 分</strong>
            </div>
            <div className="h-44 bg-ivory/30 sm:h-72">
              <ModelCompareViewer url={version.modelUrl} sync={sync} />
            </div>
          </div>
        ))}
      </div>
      <div className="grid items-center gap-4 rounded-lg border border-ink/10 p-3 sm:grid-cols-[13rem_1fr]">
        <svg viewBox="0 0 200 175" className="mx-auto w-full max-w-52" role="img" aria-label="两个版本的五项几何评分雷达图">
          {[25, 50, 75, 100].map((score) => <polygon key={score} points={polygon(axes.map(() => score))}
            fill="none" stroke="#d8d0be" />)}
          {axes.map(([key], index) => {
            const [x, y] = point(index, 100)
            return <line key={key} x1="100" y1="92" x2={x} y2={y} stroke="#d8d0be" />
          })}
          <polygon points={polygon(axes.map(([, item]) => item.score))} fill="#73939a" fillOpacity=".25" stroke="#436e77" strokeWidth="2" />
          <polygon points={polygon(axes.map(([key]) => right.quality.items[key].score))} fill="#ab842f" fillOpacity=".25" stroke="#956e1b" strokeWidth="2" />
        </svg>
        <div className="text-sm">
          <p className="mb-2 text-ink-soft">{sameBasis ? '同口径分差' : '几何分差'} {delta > 0 ? '+' : ''}{delta.toFixed(1)}
            <span className="mx-2 text-ink/30">·</span><span className="text-[#436e77]">{left.id}</span> / <span className="text-gold">{right.id}</span></p>
          <dl className="grid grid-cols-2 gap-x-4 gap-y-1 text-xs tabular-nums">
            {axes.map(([key, item]) => (
              <div key={key} className="flex flex-wrap justify-between gap-1 border-b border-ink/10 py-1">
                <dt>{item.name}</dt><dd>{item.score.toFixed(0)} → {right.quality.items[key].score.toFixed(0)}</dd>
              </div>
            ))}
          </dl>
        </div>
      </div>
    </div>
  )
}

export function AgentVersions({
  data, ready, deepAvailable, selectedVersion, switching, onSelectVersion, onRefine, onCancel,
}: {
  data: AgentTaskDetails
  ready: boolean
  deepAvailable: boolean
  selectedVersion?: string
  switching: boolean
  onSelectVersion: (version: string) => void
  onRefine: (instruction: string, mode: RefineMode, base: string, visualReview: boolean) => void
  onCancel: () => void
}) {
  const versions = data.versions ?? []
  const latest = versions[versions.length - 1]
  const [compare, setCompare] = useState(false)
  const [pair, setPair] = useState<{ anchor: string; left: string; right: string } | null>(null)
  const [instruction, setInstruction] = useState('')
  const [mode, setMode] = useState<RefineMode>('auto')
  const [visualReview, setVisualReview] = useState(false)
  const chosen = versions.find((entry) => entry.id === selectedVersion)
    ?? versions.find((entry) => entry.id === data.currentVersion) ?? latest
  if (!chosen) return null
  const before = versions.find((entry) => entry.id === chosen.parentId) ?? versions[0]
  const anchor = `${data.currentVersion}/${chosen.id}`
  const defaults = before.id === chosen.id ? [chosen, versions[1]] : [before, chosen]
  const left = (pair?.anchor === anchor ? versions.find((entry) => entry.id === pair.left) : undefined) ?? defaults[0]
  const right = (pair?.anchor === anchor ? versions.find((entry) => entry.id === pair.right) : undefined) ?? defaults[1]
  const busy = data.refinement?.status === 'processing'
  const assessment = chosen.assessment
  const mouth = assessment.measurements
  return (
    <section className="panel mt-5 space-y-4 p-4 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-display text-xl">模型版本与质检</h2>
        {versions.length > 1 && (
          <button type="button" className="btn-ghost !min-h-8 !px-3 !py-1 text-xs"
            aria-expanded={compare} onClick={() => { setPair(null); setCompare(!compare) }}>
            {compare ? '收起对比' : '同步旋转对比'}
          </button>
        )}
      </div>
      {data.importStats && (
        <div className="rounded-lg border border-ink/10 p-3 text-sm text-ink-soft" aria-label="导入轻量化结果">
          <p>原文件 → v1 浏览模型</p>
          <p>{(data.importStats.sourceBytes / 1024 ** 2).toFixed(2)} → {(data.importStats.browseBytes / 1024 ** 2).toFixed(2)} MiB</p>
          <p>{data.importStats.sourceFaces.toLocaleString('zh-CN')} → {data.importStats.browseFaces.toLocaleString('zh-CN')} 面</p>
          <p>焊接重合顶点后 {data.importStats.sourceWatertight ? '水密' : '非水密'} → {data.importStats.browseWatertight ? '水密' : '非水密'}</p>
          {data.importStats.sourceIndexedWatertight === false && data.importStats.sourceWatertight && (
            <p className="text-xs">原文件直接按索引检查会显示非水密，焊接贴图接缝处的重合顶点后闭合。</p>
          )}
        </div>
      )}
      <div className="flex flex-wrap gap-2">
        {versions.map((entry) => (
          <button type="button" key={entry.id} aria-pressed={chosen.id === entry.id} disabled={switching || !ready}
            onClick={() => onSelectVersion(entry.id)}
            className={`rounded-lg border px-3 py-2 text-left text-xs ${chosen.id === entry.id ? 'border-gold bg-gold/10' : 'border-ink/15'}`}>
            <strong className="block">{entry.id} · {SOURCE_LABELS[entry.source]}{entry.id === data.currentVersion && ' · 当前'}</strong>
            <span className="mt-1 block tabular-nums text-ink-soft">{SCORE_LABELS[entry.assessment.basis]} {entry.assessment.score.toFixed(1)} 分{entry.parentId && ` · 来自 ${entry.parentId}`}</span>
          </button>
        ))}
      </div>
      <div className="space-y-2 text-sm text-ink-soft">
        {chosen.reviewNote && <p className="text-amber-800">{chosen.reviewNote}</p>}
        {chosen.sideCalibration && <p>侧图目标 {chosen.sideCalibration.target.toFixed(2)} · 腹部由 {chosen.sideCalibration.before.toFixed(2)} 校准至 {chosen.sideCalibration.after.toFixed(2)}</p>}
        {chosen.roundRegularization && <p>肩部圆度误差 {(chosen.roundRegularization.before.shoulderRoundError * 100).toFixed(1)}%
          {' → '}{(chosen.roundRegularization.after.shoulderRoundError * 100).toFixed(1)}%</p>}
        {chosen.instruction && <p>修改要求「{chosen.instruction}」</p>}
        <p>几何 {assessment.geometryScore.toFixed(1)} · {assessment.visualScore === null ? '几何评分' : `视觉 ${assessment.visualScore.toFixed(1)} · 联合评分`}
          {assessment.critical && ' · 待处理严重缺陷'}</p>
        {assessment.visualScore === null && <p>{assessment.note}</p>}
        {assessment.measurements.depthRatio != null && (
          <p>腹部厚宽比 {Math.round(assessment.measurements.depthRatio * 100)}%
            {assessment.measurements.expectedDepthRatio != null && ` · 器型先验 ${Math.round(assessment.measurements.expectedDepthRatio * 100)}%`}</p>
        )}
        {assessment.measurements.neckDepthRatio != null && (
          <p>颈部截面厚宽比 {Math.round(assessment.measurements.neckDepthRatio * 100)}%
            {assessment.measurements.rimDepthRatio != null && ` · 器口 ${Math.round(assessment.measurements.rimDepthRatio * 100)}%`}</p>
        )}
        {!!assessment.defects.length && <ul className="list-disc space-y-1 pl-5">{assessment.defects.map((defect, index) => <li key={index}>{defect}</li>)}</ul>}
        {chosen.topViewUrl && (
          <figure className="max-w-60 space-y-2">
            <figcaption className="font-medium text-ink">TOP 俯视图</figcaption>
            <a href={chosen.topViewUrl} target="_blank" rel="noreferrer">
              <img src={chosen.topViewUrl} alt={`${chosen.id} TOP 瓶口俯视图`} className="w-full rounded border border-ink/10" />
            </a>
            {mouth.mouthState && <p>器口 {MOUTH_LABELS[mouth.mouthState]}</p>}
            {mouth.cavityDepthRatio != null && <p>开口深度比 {mouth.cavityDepthRatio.toFixed(2)}</p>}
            {mouth.cavitySaturationRatio != null && <p>内腔高饱和面积 {(mouth.cavitySaturationRatio * 100).toFixed(1)}%</p>}
          </figure>
        )}
        <div className="flex flex-wrap gap-3">
          <a href={chosen.modelUrl} download={`${chosen.id}.glb`} className="text-gold underline">下载 {chosen.id} 模型</a>
          <a href={chosen.renderUrl} target="_blank" rel="noreferrer" className="text-gold underline">查看四视图</a>
        </div>
      </div>
      {compare && left && right && left.id !== right.id && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3 text-sm">
            <label className="min-w-0">左侧版本
              <select className="field mt-1 w-full" value={left.id}
                onChange={(event) => setPair({ anchor, left: event.target.value, right: right.id })}>
                {versions.map((entry) => <option key={entry.id} value={entry.id} disabled={entry.id === right.id}>{entry.id} · {SOURCE_LABELS[entry.source]}</option>)}
              </select>
            </label>
            <label className="min-w-0">右侧版本
              <select className="field mt-1 w-full" value={right.id}
                onChange={(event) => setPair({ anchor, left: left.id, right: event.target.value })}>
                {versions.map((entry) => <option key={entry.id} value={entry.id} disabled={entry.id === left.id}>{entry.id} · {SOURCE_LABELS[entry.source]}</option>)}
              </select>
            </label>
          </div>
          <VersionCompare key={`${left.id}/${right.id}`} left={left} right={right} />
        </div>
      )}
      {ready && (
        <form id={REFINE_ASSISTANT_ID} onSubmit={(event) => { event.preventDefault(); if (instruction.trim().length >= 2) onRefine(instruction.trim(), mode, chosen.id, visualReview) }}
          className="scroll-mt-24 space-y-3 border-t border-ink/10 pt-4">
          <h3 className="font-display text-lg">AI 精修助手</h3>
          <div className="flex flex-wrap gap-2">
            {CAPSULES.map((label, index) => (
              <button key={label} type="button" className="rounded-full border border-gold/40 px-3 py-1.5 text-xs disabled:opacity-45"
                disabled={busy || (index === CAPSULES.length - 1 && !deepAvailable)} onClick={() => { setInstruction(label); setMode('auto') }}>{label}</button>
            ))}
            {['打开瓶口', '清理瓶口内部拉丝'].map(label => (
              <button key={label} type="button" className="rounded-full border border-gold/40 px-3 py-1.5 text-xs disabled:opacity-45"
                disabled={busy || switching || mouth.mouthState === 'covered'}
                onClick={() => onRefine(label, 'fast', chosen.id, false)}>{label}</button>
            ))}
          </div>
          <div className="flex flex-wrap gap-2">
            <input aria-label="精修指令" className="min-w-40 flex-1 rounded border border-ink/20 bg-transparent px-3 py-2 text-sm"
              placeholder={`描述要对 ${chosen.id} 的修改`} maxLength={400} value={instruction} disabled={busy}
              onChange={(event) => setInstruction(event.target.value)} />
            <select aria-label="精修方式" disabled={busy} value={mode} onChange={(event) => setMode(event.target.value as RefineMode)}
              className="rounded border border-ink/20 bg-transparent px-2 text-sm">
              <option value="auto">自动选择</option><option value="fast">本地快修</option><option value="deep" disabled={!deepAvailable}>定向重绘</option>
            </select>
            <button type="submit" disabled={switching || busy || instruction.trim().length < 2} className="btn-gold disabled:opacity-45">生成新版本</button>
          </div>
          <label className="flex items-center gap-2 text-xs text-ink-soft">
            <input type="checkbox" checked={visualReview} disabled={busy} className="accent-gold"
              onChange={(event) => setVisualReview(event.target.checked)} />同时进行视觉复评（可能延长等待）
          </label>
          {busy && (
            <div className="flex flex-wrap items-center gap-3 text-sm" role="status">
              <span>{data.refinement?.stage ?? '精修中'}</span>
              <progress aria-label="精修进度" value={data.refinement?.progress ?? 0} max={100} className="accent-gold" />
              <button type="button" onClick={onCancel} className="text-gold underline">取消精修</button>
            </div>
          )}
          {data.refinement?.error && <p role="alert" className="text-sm text-red-700">{data.refinement.error}</p>}
        </form>
      )}
    </section>
  )
}
