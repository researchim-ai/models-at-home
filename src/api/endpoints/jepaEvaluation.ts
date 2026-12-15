import { authHeaders, getBaseUrl, request } from '../transport'

export interface Encoder {
  name: string
  repo: string
  revision: string
  frames: number
  gb: number
  license: string
}

export interface EvaluationConfig {
  previews?: boolean
  encoder: string
  source: 'demo' | 'folder'
  dataset_path: string
  k: number
  batch_size: number
  gpu: number
  device: 'cuda' | 'cpu'
}
export interface Evaluation {
  id: string
  encoder: string
  source: string
  status: string
  protocol?: string
  linear?: number
  knn?: number
  error?: string
  total?: number
  done?: number
}
export interface Point {
  index?: number
  nearest_index?: number
  name: string
  split: 'train' | 'test'
  label: string
  x: number
  y: number
  knn?: string
  linear?: string
  nearest?: string
  cosine?: number
}
interface Scores {
  accuracy: number
  balanced: number
  confusion: number[][]
}
export interface EvaluationReport {
  settings: Omit<EvaluationConfig, 'dataset_path'> & {frames: number; revision?: string; repo?: string}
  seconds?: number
  peak_mib?: number | null
  dimension: number
  train: number
  test: number
  classes: string[]
  points: Point[]
  variance: number[]
  linear: Scores
  knn: Scores
}
const base = '/jepa/evaluations'
export const jepaEvaluationApi = {
  jepaEncoders: () => request<Record<string, Encoder>>('/jepa/encoders'),
  jepaEvaluations: () => request<Evaluation[]>(base),
  jepaEvaluate: (config: EvaluationConfig) => request<{id: string}>(base, {method:'POST', body:JSON.stringify(config)}),
  jepaReport: (id: string) => request<EvaluationReport>(base + '/' + encodeURIComponent(id) + '/report'),
  jepaStopEvaluation: (id: string) => request(base + '/' + encodeURIComponent(id) + '/stop', {method:'POST'}),
  jepaPreview: async (id: string, index: number) => {
    const url = await getBaseUrl() + base + '/' + encodeURIComponent(id) + '/preview/' + index
    const response = await fetch(url, {headers: await authHeaders()})
    if (!response.ok) throw new Error('Preview unavailable')
    return response.blob()
  },
  jepaFeatures: async (id: string) => {
    const response = await fetch(await getBaseUrl() + base + '/' + encodeURIComponent(id) + '/features',
      {headers: await authHeaders()})
    if (!response.ok) throw new Error('Feature export failed · ' + response.status)
    return response.blob()
  },
}
