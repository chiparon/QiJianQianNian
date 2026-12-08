export type DynastyId = 'tang' | 'song' | 'yuan' | 'ming' | 'qing'

export type DecorationStyle =
  'celadon' | 'bluewhite' | 'fencai' | 'sancai' | 'plain'

/** 器物侧面轮廓 [半径, 高度]，展示坐标统一高度为30。 */
export type ShapeProfile = Array<[number, number]>

/** 别名：轮廓类型在查看器组件中的惯用名 */
export type PorcelainShape = ShapeProfile
export type MouthChoice = 'auto' | 'open' | 'covered'

export interface GlazeStyle {
  /** 材质基色（celadon 为青釉色，bluewhite/fencai 为近白釉色） */
  color: string
  roughness: number
  metalness: number
  clearcoat: number
  decoration: DecorationStyle
  exposedClayFoot?: boolean
  bumpScale?: number
}

export interface PorcelainParams {
  height: number
  maxBellyDiameter: number
  mouthDiameter: number
  footDiameter: number
}

export interface PorcelainPart {
  id: string
  name: string
  /** 归一化到器物高度坐标系的区域范围（单位 cm，与 ShapeProfile 同坐标系） */
  yMin: number
  yMax: number
  formDescription: string
  history: string
  knowledge: string
}

export interface Porcelain {
  id: string
  name: string
  dynasty: DynastyId | 'unknown'
  dynastyName: string
  period: string
  summary: string
  description: string
  shape: ShapeProfile
  glaze: GlazeStyle
  /** 未来后端返回的真实 GLB 地址，前端优先使用，缺省时回退到程序化轮廓 */
  modelUrl?: string
  imageUrl?: string
  params: PorcelainParams
  formFeatures: string[]
  decorationFeatures: string[]
  craftFeatures: string[]
  history: string
  parts: PorcelainPart[]
  category?: string
  sources?: Source[]
  measurementsText?: string
  modelMethod?: string
  /** 测量轨：按用户输入的通高换算出的厘米级尺寸 */
  measured?: {
    heightCm: number
    mouthCm: number
    bellyCm: number
    footCm: number
    bellyPosition: number
    heightSource?: "input" | "estimated"
    unit: string
    method: string
  } | null
  institution?: string
  accessionNumber?: string
  originalName?: string
  /** 重建质量评分，随后端 quality_report 落库；旧记录可能没有。 */
  quality?: {
    version: number
    engine: string
    score: number
    grade: string
    items: Record<string, { name: string; score: number; weight: number }>
    method: string
  } | null
  textureProjection?: {
    version: number
    geometry?: 'front-silhouette' | 'photo-aligned'
    coverage: 'front-half' | 'symmetric-full'
    method: string
    sourceBounds: number[]
    mouth?: 'open' | 'covered' | 'unknown'
    mouthSource?: 'photo' | 'user' | 'uncertain'
    handleOpenings?: number
  }
}

export interface DynastyInfo {
  id: DynastyId
  name: string
  years: string
  intro: string
  porcelainId: string
  evolutionNote: string
}

export interface ReconstructionResult {
  id: string
  status: 'processing' | 'done'
  porcelain: Porcelain
  note: string
}

export interface ComparisonRow {
  label: string
  left: string
  right: string
}

export interface ComparisonPair {
  id: string
  leftId: string
  rightId: string
  rows: ComparisonRow[]
  insight: string
  featureRows?: ComparisonRow[]
  sources?: Source[]
  leftLabel?: string
  rightLabel?: string
  leftMeasurement?: MorphologyMeasurement
  rightMeasurement?: MorphologyMeasurement
}

export interface MorphologyMeasurement extends PorcelainParams {
  heightBellyRatio: number
  bellyPosition: number
  bellyPositionLabel: string
  shape: PorcelainShape
  source: 'mesh' | 'profile'
  method: string
  unit: string
}

export interface ComparisonRequest {
  leftId: string
  rightId: string
  leftModelUrl?: string
  rightModelUrl?: string
}

export interface AIAnswer {
  partId: string
  partName: string
  formDescription: string
  history: string
  knowledge: string
  sources?: Source[]
}

export interface AIQueryAnswer {
  question: string
  answer: string
  sources?: Source[]
}

export interface AIQuerySuggestion {
  id: string
  question: string
}

/** 上传图片后的模拟器型识别结果 */
export interface RecognitionResult {
  category: string
  type: string
  features: string[]
  note: string
  decorationFeatures?: string[]
  /** 按器形釉色推断的粗略年代范围，如“唐—五代”“待定” */
  period?: string
  /** 年代的推断依据 */
  periodBasis?: string
}

/** 个性化演化中，某朝代的历史参考案例匹配结果 */
export interface PersonalizedMatch {
  dynasty: DynastyId
  porcelainId: string | null
  difference: string
  emptyReason?: string
}

export type TaskStatus =
  'idle' | 'processing' | 'success' | 'error' | 'cancelled'

export type AgentEngine = 'auto' | 'dgx' | 'hunyuan_cloud' | 'tripo_cloud' | 'hunyuan' | 'triposr' | 'silhouette'
export type RefineMode = 'auto' | 'fast' | 'deep'
export type CaptureRisk = 'top' | 'bottom' | 'left' | 'right' | 'glare' | 'reflection' | 'tilt' | 'dim' | 'clutter' | 'side-shadow' | 'plain-glaze'
export interface CaptureEvidence {
  extraViews?: Partial<Record<"left" | "back", File>>
  risks: CaptureRisk[]
  sideImage?: File
  depthHint?: number
  depthOverride?: number
}

export interface AgentDiagnosis {
  source: 'vlm' | 'unavailable'
  category: string
  type: string
  summary: string
  axisSymmetric: boolean | null
  flatProfile: boolean | null
  depthRatio: number | null
  attachments: string[]
  regions: string[]
  hasReflection: boolean | null
  hasWatermark: boolean | null
  hasSpecularGlare: boolean | null
  hasOcclusion: boolean | null
  hasTilt: boolean | null
  captureRisks?: string[]
  glazeEvidence?: { lowTexture: boolean; sideShadow: boolean; overheadOpening: boolean }
  sideEvidence?: {
    originalUrl: string
    purifiedUrl?: string
    source: 'photo-pair' | 'manual' | 'unverified'
    hint?: number | null
    ratio?: number
    measuredRatio?: number
    frontWidthHeight?: number
    sideWidthHeight?: number
    frontMethod?: string
    sideMethod?: string
    warning?: string
  }
}

export interface AgentTraceEntry {
  agent: string
  stage: string
  summary: string
  at: number
  version?: string | null
  imageUrl?: string
  topViewUrl?: string
  defects?: string[]
  warnings?: string[]
  reflectionCut?: { ratio: number; source: 'auto' | 'manual' | 'vlm'; row: number; height: number; removedPixels: number } | null
}

export interface AgentVersion {
  id: string
  parentId: string | null
  source: 'baseline' | 'initial' | 'imported' | 'texture' | 'side-calibrated' | 'auto' | 'fast' | 'deep'
  instruction: string | null
  reviewNote?: string
  sideCalibration?: { before: number; target: number; after: number }
  roundRegularization?: {
    before: { shoulderRoundError: number; rimRoundError: number }
    after: { shoulderRoundError: number; rimRoundError: number }
  }
  modelUrl: string
  renderUrl: string
  topViewUrl?: string
  elapsedMs: number
  quality: import('../services/QualityService').QualityReport
  assessment: {
    score: number
    geometryScore: number
    visualScore: number | null
    basis: 'geometry' | 'geometry-vision'
    critical: boolean
    defects: string[]
    note: string
    measurements: {
      baseExpansion: number | null
      depthRatio: number | null
      neckDepthRatio?: number | null
      rimDepthRatio?: number | null
      mouthState?: 'open' | 'sealed' | 'covered' | 'unknown'
      cavityDepthRatio?: number | null
      cavitySaturationRatio?: number | null
      cavityChromaSpread?: number | null
      expectedDepthRatio: number | null
      symmetryError: number | null
    }
  }
}

export interface AgentTaskDetails {
  mode?: 'agentic' | 'cloud-direct' | 'multiview'
  resolvedEngine?: string
  agentTrace?: AgentTraceEntry[]
  diagnosis?: AgentDiagnosis
  originalImageUrl?: string
  purifiedImageUrl?: string
  multiviewUrls?: Partial<Record<'right' | 'back' | 'left', string>>
  versions?: AgentVersion[]
  currentVersion?: string
  importStats?: {
    sourceBytes: number
    sourceFaces: number
    sourceWatertight: boolean
    sourceIndexedWatertight?: boolean
    browseBytes: number
    browseFaces: number
    browseWatertight: boolean
  }
  refinement?: {
    status: TaskStatus
    stage?: string
    progress?: number
    error?: string
    version?: string
    parentId?: string
  }
}

export interface ReconstructTask extends AgentTaskDetails {
  taskId: string
  status: TaskStatus
  stage?: string
  progress?: number
  error?: string
}

/** 三维重建得到的模型信息。modelUrl 为真实 GLB 地址，Mock 时为 null（用程序化轮廓）。 */
export interface ModelInfo extends AgentTaskDetails {
  selectedVersion?: string
  engine?: string
  /** 程序化兜底瓷器（Mock 或真实后端缺失时用于展示/识别） */
  porcelain: Porcelain
  modelUrl: string | null
  previewUrl?: string
  recognition?: RecognitionResult
  recognitionWarning?: string
  taskId?: string
  /** 不确定性热力图 GLB 地址（真实重建时返回） */
  heatmapUrl?: string | null
  /** 粗略侧面轮廓 [半径, 高度]，用于取景 / 程序化兜底 */
  shape?: PorcelainShape | null
  /** 重建质量报告 */
  report?: ReconstructionReport | null
  note: string
}

export interface Source {
  id?: number
  title: string
  url: string
  institution?: string
  license?: string
}

/** 重建质量报告（含可观测性/不确定性启发式统计与已知局限）。 */
export interface ReconstructionReport {
  vertices: number
  faces: number
  watertight: boolean
  bbox: [number, number, number]
  observedRatio: number
  inferredRatio: number
  elapsedMs: number
  note: string
}

export type ModelSource = 'uploaded' | 'historical' | 'demo'

/** 共享的"当前瓷器"信息（上传对象 / 演示对象）。 */
export interface CurrentPorcelain {
  id: string
  version?: string
  name: string
  imageUrl: string | null
  modelUrl: string | null
  previewUrl?: string
  engine?: ModelInfo['engine']
  heatmapUrl?: string | null
  source: ModelSource
  status: TaskStatus
  dynasty: DynastyId | null
  category: string | null
  porcelain: Porcelain | null
  recognition: RecognitionResult | null
  report?: ReconstructionReport | null
}
