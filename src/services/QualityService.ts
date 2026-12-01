import { request } from '../api/client'

export interface QualityItem {
  name: string
  note: string
  weight: number
  score: number
  detail: Record<string, number | string | boolean | number[] | undefined>
}

export interface QualityReport {
  version: number
  engine: string
  score: number
  grade: string
  items: Record<string, QualityItem>
  method: string
  source?: string
  taskId?: string
  faces?: number
  elapsedMs?: number
}

export interface QualitySchema {
  version: number
  keys: string[]
  labels: Record<string, { name: string; note: string; weight: number }>
  grades: { min: number; label: string }[]
  faceIdeal: number[]
  faceHardMax: number
  method: string
  caveat: string
}

export interface QualityEngineSummary {
  engine: string
  total: number
  scoreMean: number
  scoreMedian: number
  items: Record<string, { mean: number; min: number }>
  iouMean: number
  iouMin: number
  facesMedian: number
  elapsedMedianMs: number
}

export interface QualityMetrics {
  available: boolean
  note?: string
  generatedAt?: string
  weights?: Record<string, number>
  caveat?: string
  engines?: QualityEngineSummary[]
  rows?: {
    id: string
    name: string
    engine: string
    score: number
    grade: string
    faces: number
    elapsedMs: number
  }[]
}

export const QualityService = {
  schema(): Promise<QualitySchema> {
    return request('/quality/schema')
  },
  metrics(): Promise<QualityMetrics> {
    return request('/quality/metrics')
  },
  report(target: { taskId?: string; modelUrl?: string }): Promise<QualityReport> {
    return request('/quality', { method: 'POST', body: JSON.stringify(target) })
  },
}

export default QualityService