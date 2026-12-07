import { request } from './client'
import type {
  AIAnswer,
  AIQueryAnswer,
  AIQuerySuggestion,
  Porcelain,
} from '../types/porcelain'
function context(p: Porcelain) {
  return {
    porcelainId: p.id,
    category: p.category,
    context:
      p.dynasty === 'unknown'
        ? JSON.stringify({
            visibleFeatures: p.formFeatures,
            decoration: p.decorationFeatures,
            category: p.category,
            modelUrl: p.modelUrl,
            modelMeasurements: p.params,
          })
        : '',
  }
}
export function fetchPartExplanation(
  p: Porcelain,
  partId: string,
  signal?: AbortSignal,
): Promise<AIAnswer> {
  return request('/ask/part', {
    method: 'POST',
    body: JSON.stringify({ ...context(p), partId }),
    signal,
  })
}
export interface ExplainAllResult {
  parts: Record<string, AIAnswer>
  cached: boolean
  source: 'preset' | 'model' | 'geometry'
}
/** 一次取回这件器物的全部部位讲解：馆藏命中预置文件，上传器物只调用一次模型。 */
export function fetchAllPartExplanations(
  p: Porcelain,
  signal?: AbortSignal,
): Promise<ExplainAllResult> {
  const features = [...(p.formFeatures ?? []), ...(p.decorationFeatures ?? [])]
  const context =
    p.dynasty === 'unknown'
      ? [...features, p.summary, p.description,
          `归一化网格测量（通高30）：口径 ${p.params.mouthDiameter.toFixed(1)}、腹径 ${p.params.maxBellyDiameter.toFixed(1)}、足径 ${p.params.footDiameter.toFixed(1)}`].filter(Boolean).join('；').slice(0, 3000)
      : ''
  return request('/explain/all', {
    method: 'POST',
    body: JSON.stringify({
      porcelainId: p.id,
      name: p.name,
      category: p.category,
      modelUrl: p.dynasty === 'unknown' && p.modelUrl?.startsWith('/files/') ? p.modelUrl : undefined,
      context,
    }),
    signal,
  })
}
export function fetchSuggestions(): Promise<AIQuerySuggestion[]> {
  return request('/ask/suggestions')
}
export function askQuestion(
  question: string,
  p?: Porcelain,
  signal?: AbortSignal,
): Promise<AIQueryAnswer> {
  return request('/ask', {
    method: 'POST',
    body: JSON.stringify({ question, ...(p ? context(p) : {}) }),
    signal,
  })
}
