import { Link } from 'react-router-dom'
import type { CaptureRisk } from '../../types/porcelain'
import type { CaptureAnalysis } from './captureAnalysis'

const actions: Record<CaptureRisk, string> = {
  top: '后退一步并略抬镜头，给口沿上方留出余量。',
  bottom: '后退一步并略放低镜头，完整拍进圈足。',
  left: '把器物移回画面中央，给左缘留出空间。',
  right: '把器物移回画面中央，给右缘留出空间。',
  glare: '朝高光的反方向横移半步，避开玻璃正对的射灯。',
  reflection: '稍贴近玻璃，保持镜头与器腹齐平，减少台面入镜。',
  tilt: '参照画面竖线让手机回正，保持与器腹齐平。',
  dim: '对焦器腹并稳住手机，必要时稍提高曝光。',
  clutter: '靠近玻璃并把器物居中，减少标签和邻近展品入镜。',
  'side-shadow': '用柔和的正侧光拍摄，让暗侧保留可见纹理。',
  'plain-glaze': '对焦口沿和浅纹，单色釉面尤其适合补拍侧面。',
}

export function CaptureGuide() {
  return (
    <details className="rounded-lg border border-gold/35 bg-gold/5 px-3 py-2.5 text-sm">
      <summary className="cursor-pointer font-medium text-ink">博物馆实拍向导</summary>
      <ul className="mt-2 space-y-1 text-xs leading-5 text-ink-soft">
        <li>把镜头靠近玻璃，避开正上方射灯。曝光稍暗也比高光泛白好。</li>
        <li>手机与器腹齐平，尽量避免大角度俯拍。</li>
        <li>上下预留约 5–10%，完整拍进器口和圈足。</li>
      </ul>
      <dl className="mt-3 divide-y divide-gold/20 text-xs leading-5 text-ink-soft">
        <div className="py-2"><dt className="font-medium text-ink">1 张正面 · 靠墙展柜</dt><dd>尝试自动去倒影并单图复原，用热力图提示推断区域。</dd></div>
        <div className="py-2"><dt className="font-medium text-ink">正面 + 90° 侧面 · 推荐</dt><dd>用两张实拍估算腹部厚宽比，尤其适合抱月瓶、扁壶与双耳瓶。</dd></div>
        <div className="py-2"><dt className="font-medium text-ink">15–40 张 · 可绕拍展柜</dt><dd>沿一圈稳步重叠拍摄，适合做多视角建档。</dd></div>
      </dl>
      <Link to="/multiview" className="text-xs font-medium text-gold underline">切换至多视角环绕建档</Link>
    </details>
  )
}

export function CaptureOverlay({ analysis }: { analysis: CaptureAnalysis }) {
  const { risks, hotspots, reflection, tilt } = analysis
  const vertical = tilt ? (tilt.topX + tilt.bottomX) * 50 : 50
  return (
    <svg role="img" aria-label="拍摄诊断标注层" className="pointer-events-none absolute inset-0 h-full w-full"
      viewBox="0 0 100 100" preserveAspectRatio="none">
      <rect x="6" y="6" width="88" height="88" fill="none" stroke="white" strokeDasharray="5 4" vectorEffect="non-scaling-stroke" />
      {(['top', 'bottom', 'left', 'right'] as const).filter(edge => risks.includes(edge)).map(edge => {
        const fixed = edge === 'top' || edge === 'left' ? 2 : 98
        const horizontal = edge === 'top' || edge === 'bottom'
        return <line key={edge} data-capture-edge={edge} x1={horizontal ? 2 : fixed} x2={horizontal ? 98 : fixed}
          y1={horizontal ? fixed : 2} y2={horizontal ? fixed : 98} stroke="#fb5555" strokeWidth="3" vectorEffect="non-scaling-stroke"
          className="motion-safe:animate-pulse" />
      })}
      {hotspots.map((zone, index) => <rect key={index} data-capture-hotspot="true" x={zone.x * 100} y={zone.y * 100} width={zone.width * 100}
        height={zone.height * 100} fill="#ffbf49" fillOpacity=".42" stroke="#ffbf49" strokeWidth="2" vectorEffect="non-scaling-stroke" />)}
      {reflection !== null && <rect data-capture-reflection="true" x="2" y={reflection * 100} width="96" height={98 - reflection * 100}
        fill="#7dd3fc" fillOpacity=".24" stroke="#9de8ff" strokeWidth="2" strokeDasharray="6 4" vectorEffect="non-scaling-stroke" />}
      {tilt && <>
        <line x1={vertical} x2={vertical} y1="7" y2="93" stroke="white" strokeDasharray="5 4" vectorEffect="non-scaling-stroke" />
        <line data-capture-tilt="true" x1={tilt.topX * 100} y1={tilt.top * 100} x2={tilt.bottomX * 100} y2={tilt.bottom * 100}
          stroke="#ffe28b" strokeWidth="2" vectorEffect="non-scaling-stroke" />
      </>}
    </svg>
  )
}

export function CaptureAdvice({ analysis, agentic, onReplace, disabled }: {
  analysis: CaptureAnalysis; agentic: boolean; onReplace: () => void; disabled?: boolean
}) {
  const { risks, tilt } = analysis
  const repairable = risks.some(risk => ['reflection', 'clutter', 'dim'].includes(risk))
  if (!risks.length && analysis.checks.every(check => check.passed)) return null
  const edgeWarnings = { top: '顶部器口可能被裁', bottom: '底部器足贴边', left: '器身左侧贴边', right: '器身右侧贴边' }
  return (
    <div className="space-y-3 text-xs leading-5">
      <div className="space-y-1 rounded-lg border border-gold/30 bg-gold/5 p-3">
        {(['top', 'bottom', 'left', 'right'] as const).filter(edge => risks.includes(edge)).map(edge => <p key={edge} className="text-red-700">{edgeWarnings[edge]}</p>)}
        {risks.includes('reflection') && <p className="text-sky-800">检测到疑似玻璃台面倒影。提交智能体重建后，净化环节会核验并尝试切除。</p>}
        {tilt && <p>器身中轴约倾斜 {Math.abs(tilt.degrees).toFixed(1)}°，可对照图中竖线回正。</p>}
        <p className="font-medium text-ink">还在展柜前</p>
        <ul className="list-disc space-y-0.5 pl-4 text-ink-soft">
          {risks.length ? risks.map(risk => <li key={risk}>{actions[risk]}</li>) : <li>稳住手机，对焦器身，拍一张清晰且完整的照片。</li>}
        </ul>
        <button type="button" className="btn-gold mt-2 !min-h-8 !py-1.5 text-xs" disabled={disabled} onClick={onReplace}>重新拍摄 / 替换照片</button>
      </div>
      {repairable && <div className="rounded-lg border border-sky-700/25 bg-sky-50 p-3 text-sky-900">
        <p className="font-medium">已离馆，无法重拍？</p>
        <p>{agentic ? '可以继续三维复原。智能体 2 会尝试分离杂乱背景和可确认的倒影。' : '切换到智能体重建可尝试分离杂乱背景和可确认的倒影。'}原图被裁掉的部分、完全过曝的纹饰只能推断。</p>
      </div>}
    </div>
  )
}
