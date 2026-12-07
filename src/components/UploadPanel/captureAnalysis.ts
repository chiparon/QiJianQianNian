import type { CaptureRisk } from '../../types/porcelain'

type Check = { label: string; passed: boolean; detail: string }
type Box = { x: number; y: number; width: number; height: number }
export type CaptureAnalysis = {
  checks: Check[]
  risks: CaptureRisk[]
  hotspots: Box[]
  reflection: number | null
  tilt: { degrees: number; topX: number; bottomX: number; top: number; bottom: number } | null
  bodyRatio: number | null
}

const quantile = (xs: number[], q: number) => xs.sort((a, b) => a - b)[Math.floor((xs.length - 1) * q)] ?? 0

function components(mask: Uint8Array, width: number, height: number) {
  const regions: { points: number[]; left: number; right: number; top: number; bottom: number }[] = []
  const seen = new Uint8Array(mask.length)
  for (let start = 0; start < mask.length; start++) {
    if (!mask[start] || seen[start]) continue
    const points = [start]
    seen[start] = 1
    let left = width, right = 0, top = height, bottom = 0
    for (let cursor = 0; cursor < points.length; cursor++) {
      const i = points[cursor], x = i % width, y = Math.floor(i / width)
      left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y)
      for (const next of [x > 0 ? i - 1 : -1, x < width - 1 ? i + 1 : -1, y > 0 ? i - width : -1, y < height - 1 ? i + width : -1]) {
        if (mask[next] && !seen[next]) { seen[next] = 1; points.push(next) }
      }
    }
    regions.push({ points, left, right, top, bottom })
  }
  return regions.sort((a, b) => b.points.length - a.points.length)
}

function detectReflection(gray: Float32Array, widths: number[], width: number, height: number, center: number) {
  const widest = Math.max(...widths), radius = Math.round(widest * .20)
  const gap = Math.max(2, Math.round(height * .008)), reach = Math.max(gap + 4, Math.round(height * .048))
  if (radius < 5) return null
  let best = 0.38, found = null
  for (let row = Math.round(height * .62); row < Math.min(height - reach, height * .95); row++) {
    const aboveWidth = widths.slice(row - reach, row - gap).reduce((a, b) => a + b, 0) / (reach - gap)
    const belowWidth = widths.slice(row + gap, row + reach).reduce((a, b) => a + b, 0) / (reach - gap)
    if (aboveWidth < widest * .20 || widths[row] > aboveWidth * .96 || belowWidth < aboveWidth * .4 || belowWidth > aboveWidth * 1.25) continue
    const a: number[] = [], b: number[] = []
    let seam = 0, seamCount = 0
    for (let x = Math.max(0, center - radius); x <= Math.min(width - 1, center + radius); x += 2) {
      seam += gray[row * width + x]; seamCount++
      for (let d = gap; d < reach; d++) { a.push(gray[(row - d) * width + x]); b.push(gray[(row + d) * width + x]) }
    }
    const meanA = a.reduce((u, v) => u + v, 0) / a.length, meanB = b.reduce((u, v) => u + v, 0) / b.length
    if (meanA < 24 || meanB < meanA * .22 || meanB > meanA * .96 || seam / seamCount > Math.min(meanA, meanB) * .79) continue
    let covariance = 0, aa = 0, bb = 0
    a.forEach((sample, i) => { const u = sample - meanA, v = b[i] - meanB; covariance += u * v; aa += u * u; bb += v * v })
    const correlation = covariance / Math.max(1, Math.sqrt(aa * bb))
    if (correlation > best) { best = correlation; found = row / height }
  }
  return found
}

export async function analyzeCapture(file: File): Promise<CaptureAnalysis> {
  const bitmap = await createImageBitmap(file)
  const originalWidth = bitmap.width, originalHeight = bitmap.height
  const scale = Math.min(1, 320 / Math.max(originalWidth, originalHeight))
  const width = Math.max(1, Math.round(originalWidth * scale)), height = Math.max(1, Math.round(originalHeight * scale))
  const canvas = document.createElement('canvas')
  canvas.width = width; canvas.height = height
  const context = canvas.getContext('2d', { willReadFrequently: true })
  if (!context) { bitmap.close(); throw new Error('无法检查这张照片') }
  context.drawImage(bitmap, 0, 0, width, height); bitmap.close()
  const { data } = context.getImageData(0, 0, width, height)
  const gray = new Float32Array(width * height), mask = new Uint8Array(gray.length), white = new Uint8Array(gray.length)
  const hasAlpha = data.some((value, i) => i % 4 === 3 && value < 128)
  let brightness = 0, sharpness = 0
  for (let y = 0; y < height; y++) {
    const edge = Math.max(1, Math.floor(width * .045))
    const bg: number[][] = [[], [], []]
    for (let dy = Math.max(0, y - 2); dy < Math.min(height, y + 3); dy++) {
      for (let x = 0; x < edge; x++) for (let c = 0; c < 3; c++) {
        bg[c].push(data[(dy * width + x) * 4 + c], data[(dy * width + width - 1 - x) * 4 + c])
      }
    }
    const color = bg.map(values => quantile(values, .5))
    for (let x = 0; x < width; x++) {
      const p = y * width + x, i = p * 4
      gray[p] = data[i] * .299 + data[i + 1] * .587 + data[i + 2] * .114
      brightness += gray[p]
      const distance = Math.hypot(...color.map((c, k) => c - data[i + k]))
      if (hasAlpha ? data[i + 3] > 160 : distance > 47) mask[p] = 1
      if (gray[p] > 245 && data[i + 3] > 160) white[p] = 1
    }
  }
  brightness /= gray.length
  for (let y = 1; y < height - 1; y++) for (let x = 1; x < width - 1; x++) {
    const i = y * width + x
    sharpness += Math.abs(4 * gray[i] - gray[i - 1] - gray[i + 1] - gray[i - width] - gray[i + width])
  }
  sharpness /= gray.length
  const regions = components(mask, width, height)
  const main = regions[0]
  const lefts = Array<number>(height).fill(width), rights = Array<number>(height).fill(-1)
  const fullWidths = Array<number>(height).fill(0)
  for (let i = 0; i < mask.length; i++) if (mask[i]) fullWidths[Math.floor(i / width)]++
  for (const i of main?.points ?? []) {
    const y = Math.floor(i / width), x = i % width
    lefts[y] = Math.min(lefts[y], x); rights[y] = Math.max(rights[y], x)
  }
  const reflection = main ? detectReflection(gray, fullWidths, width, height, Math.round((main.left + main.right) / 2)) : null
  const bottom = main ? Math.min(main.bottom, reflection === null ? height - 1 : Math.floor(reflection * height) - 1) : 0
  const edges: CaptureRisk[] = []
  if (main && main.points.length > gray.length * .02) {
    if (main.top <= height * .05) edges.push('top')
    if (bottom >= height * .95) edges.push('bottom')
    if (main.left <= width * .05) edges.push('left')
    if (main.right >= width * .95) edges.push('right')
  }
  const hotspots = components(white, width, height).slice(0, 10).filter(r => r.points.length >= gray.length * .001 &&
    r.points.length < gray.length * .45 && (!main || (r.right >= main.left && r.left <= main.right && r.bottom >= main.top && r.top <= bottom)))
    .map(r => ({ x: r.left / width, y: r.top / height, width: (r.right - r.left + 1) / width, height: (r.bottom - r.top + 1) / height }))
  const subjectHeight = main ? bottom - main.top + 1 : 0
  const rows = Array.from({ length: height }, (_, y) => y).filter(y => main && y >= main.top + .28 * subjectHeight && y <= main.top + .77 * subjectHeight && rights[y] > lefts[y])
  const bodyRatio = rows.length > height * .10 && subjectHeight > height * .25
    ? quantile(rows.map(y => rights[y] - lefts[y] + 1), .90) / subjectHeight : null
  let tilt: CaptureAnalysis['tilt'] = null
  if (rows.length > 10) {
    const midY = rows.reduce((sum, y) => sum + y, 0) / rows.length
    const midX = rows.reduce((sum, y) => sum + (lefts[y] + rights[y]) / 2, 0) / rows.length
    const slope = rows.reduce((sum, y) => sum + (y - midY) * ((lefts[y] + rights[y]) / 2 - midX), 0) / rows.reduce((sum, y) => sum + (y - midY) ** 2, 0)
    const degrees = Math.atan(slope) * 180 / Math.PI
    if (Math.abs(degrees) > 4) tilt = { degrees, top: rows[0] / height, bottom: rows[rows.length - 1] / height,
      topX: (midX + slope * (rows[0] - midY)) / width, bottomX: (midX + slope * (rows[rows.length - 1] - midY)) / width }
  }
  const fill = main ? Math.max((main.right - main.left + 1) / width, subjectHeight / height) : 0
  const risks: CaptureRisk[] = [...edges]
  if (hotspots.length) risks.push('glare')
  if (reflection !== null) risks.push('reflection')
  if (tilt) risks.push('tilt')
  if (brightness < 50) risks.push('dim')
  if (regions.slice(1).reduce((sum, r) => sum + r.points.length, 0) > gray.length * .08) risks.push('clutter')
  if (main && main.points.length > gray.length * .12) {
    const left: number[] = [], right: number[] = [], tones: number[] = [], chroma: number[] = []
    for (const i of main.points) {
      const y = Math.floor(i / width), x = i % width
      if (y < main.top + .26 * subjectHeight || y > main.top + .77 * subjectHeight) continue
      const rowWidth = rights[y] - lefts[y]
      if (rowWidth < width * .15) continue
      const across = (x - lefts[y]) / rowWidth
      if (across < .10 || across > .90) continue
      const rgb = data.subarray(i * 4, i * 4 + 3)
      tones.push(gray[i]); chroma.push(Math.max(...rgb) - Math.min(...rgb))
      if (across < .42) left.push(gray[i])
      if (across > .58) right.push(gray[i])
    }
    if (tones.length > 250 && quantile(chroma, .92) < 25 && quantile(tones, .78) >= 115) risks.push('plain-glaze')
    if (left.length && right.length && (Math.abs(quantile(left, .5) - quantile(right, .5)) > 20 ||
      (risks.includes('plain-glaze') && quantile(tones, .78) - quantile(tones, .15) > 39))) risks.push('side-shadow')
  }
  return { risks, hotspots, reflection, tilt, bodyRatio, checks: [
    { label: '分辨率', passed: Math.max(originalWidth, originalHeight) >= 720, detail: `${originalWidth} × ${originalHeight}` },
    { label: '曝光', passed: brightness >= 40 && brightness <= 215, detail: brightness < 40 ? '画面偏暗' : brightness > 215 ? '画面偏亮' : '亮度可用' },
    { label: '细节', passed: sharpness >= 5, detail: sharpness >= 5 ? '边缘较清楚' : '请稳住手机并对焦器身' },
    { label: '器型完整', passed: !!main && !edges.length, detail: edges.length ? '器物贴边，查看照片上的红线' : main ? '主体四周留有余量' : '请确认器物完整入镜' },
    { label: '反光', passed: !hotspots.length, detail: hotspots.length ? `标出 ${hotspots.length} 处疑似高光` : '高光可控' },
    { label: '占幅', passed: fill >= .4 && fill <= .98, detail: `主体约占 ${Math.round(fill * 100)}%` },
  ] }
}
