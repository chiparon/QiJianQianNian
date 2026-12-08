import { request } from '../api/client'
import type {
  AgentEngine,
  CaptureEvidence,
  CurrentPorcelain,
  ModelInfo,
  MouthChoice,
  ReconstructTask,
  RefineMode,
} from '../types/porcelain'
export function asCurrent(model: ModelInfo): CurrentPorcelain {
  return {
    id: model.porcelain.id,
    version: model.selectedVersion ?? model.currentVersion,
    name: model.porcelain.name,
    imageUrl: model.porcelain.imageUrl ?? null,
    modelUrl: model.modelUrl,
    previewUrl: model.mode === 'multiview' ? undefined : model.previewUrl,
    engine: model.resolvedEngine ?? model.engine,
    heatmapUrl: model.heatmapUrl,
    source: 'uploaded',
    status: 'success',
    dynasty: null,
    category: model.recognition?.category ?? null,
    porcelain: model.porcelain,
    recognition: model.recognition ?? null,
    report: model.report,
  }
}
export const PorcelainReconstructionService = {
  async reconstruct(
    image: File | string,
    engine?: string,
    mouth: MouthChoice = 'auto',
    heightCm?: string,
  ): Promise<ReconstructTask> {
    if (!(image instanceof File)) throw new Error('请选择本地图片')
    const body = new FormData()
    body.append('file', image)
    if (engine && engine !== 'auto') body.append('engine', engine)
    if (mouth !== 'auto') body.append('mouth', mouth)
    if (heightCm) body.append('height', heightCm)
    return request('/reconstruct', { method: 'POST', body })
  },
  reconstructAgentic(
    image: File,
    engine: AgentEngine,
    enableMultiview: boolean,
    shapePrior: 'auto' | 'flat' = 'auto',
    reflectionCut?: number,
    capture?: CaptureEvidence,
    mouth: MouthChoice = 'auto',
  ): Promise<ReconstructTask> {
    const body = new FormData()
    body.append('file', image)
    body.append('engine', engine)
    body.append('enableMultiview', String(enableMultiview))
    body.append('shapePrior', shapePrior)
    body.append('mouth', mouth)
    if (reflectionCut !== undefined) body.append('reflectionCut', String(reflectionCut))
    if (capture?.risks.length) body.append('capture_risks', capture.risks.join(','))
    if (engine === 'dgx') for (const [angle, f] of Object.entries(capture?.extraViews ?? {})) {
      if (f) body.append(angle + '_image', f)
    }
    if (capture?.sideImage) {
      body.append('side_image', capture.sideImage)
      if (capture.depthHint !== undefined) body.append('depth_width_ratio_hint', String(capture.depthHint))
      if (capture.depthOverride !== undefined) body.append('depth_width_ratio_override', String(capture.depthOverride))
    }
    return request('/reconstruct/agentic', { method: 'POST', body })
  },
  importModel(body: FormData): Promise<ReconstructTask> {
    if (!(body.get('photo') as File | null)?.size) body.delete('photo')
    return request('/reconstruct/import', { method: 'POST', body })
  },
  refine(taskId: string, instruction: string, mode: RefineMode, baseVersion: string, visualReview: boolean): Promise<ReconstructTask> {
    return request('/models/' + taskId + '/refine', {
      method: 'POST',
      body: JSON.stringify({ instruction, mode, baseVersion, visualReview }),
    })
  },
  getTask(taskId: string): Promise<ReconstructTask> {
    return request('/task/' + taskId)
  },
  /** 环绕建档：2～40 张多视角照片，走摄影测量（Meshroom）。 */
  async reconstructMultiview(files: File[]): Promise<ReconstructTask> {
    if (files.length < 2) throw new Error('至少需要 2 张照片')
    if (files.length > 40) throw new Error('最多 40 张照片')
    const body = new FormData()
    files.forEach((file) => body.append('files', file))
    return request('/reconstruct/multiview', { method: 'POST', body })
  },
  async getTaskStatus(taskId: string) {
    return (await this.getTask(taskId)).status
  },
  getModel(taskId: string, version?: string): Promise<ModelInfo> {
    return request('/model/' + taskId + (version ? '?version=' + encodeURIComponent(version) : ''))
  },
  deleteModel(taskId: string): Promise<{ ok: boolean; removedFiles: number }> {
    return request('/models/' + taskId, { method: 'DELETE' })
  },
}
export default PorcelainReconstructionService
