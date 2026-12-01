import { request } from '../api/client'
import type { MorphologyMeasurement } from '../types/porcelain'

export interface Fingerprint {
  version: number
  keys: string[]
  vector: number[]
  values: Record<string, number>
  labels: Record<string, string>
  method: string
}

export interface FingerprintSchema {
  version: number
  keys: string[]
  labels: Record<string, { name: string; note: string }>
  method: string
  distance: string
  sampleCount: number
}

export interface FingerprintHit {
  id: string
  name: string
  category: string
  dynasty: string
  period: string
  imageUrl?: string | null
  similarity: number
  matchedBy?: 'catalog' | 'photo'
  sameCategory: boolean
}

export interface FingerprintSearchResult {
  query: {
    artifactId?: string | null
    modelUrl?: string | null
    name: string
    category?: string | null
  }
  fingerprint: Fingerprint
  measurement: MorphologyMeasurement
  results: FingerprintHit[]
  librarySize: number
}

export interface FingerprintMetrics {
  total: number
  weighting: string
  dualRepresentation: boolean
  category: { top1: number; top3: number; top5: number; total: number }
  photoQuery: { top1: number; top3: number; top5: number; total: number } | null
  dynasty: { top1: number; top3: number; top5: number; total: number }
  details: {
    id: string
    name: string
    truth: string
    top1: string | null
    top3: string[]
    similarity: number
  }[]
}

export interface FingerprintTarget {
  artifactId?: string
  modelUrl?: string
}

export const FingerprintService = {
  schema(): Promise<FingerprintSchema> {
    return request('/fingerprint/schema')
  },
  metrics(): Promise<FingerprintMetrics> {
    return request('/fingerprint/metrics')
  },
  search(target: FingerprintTarget, top = 5): Promise<FingerprintSearchResult> {
    return request('/fingerprint/search', {
      method: 'POST',
      body: JSON.stringify({ ...target, top }),
    })
  },
}

export default FingerprintService