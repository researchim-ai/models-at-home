import { authHeaders, getBaseUrl, request } from '../transport'

export interface Recipe {
  method: string
  source: 'demo' | 'folder'
  dataset_path: string
  batch_size: number
  steps: number
  lr: number
  device: 'cpu' | 'cuda'
  gpu: number
  seed: number
  blocks: number
  ema: number
  alpha: number
  regularization: number
}

export interface Method {
  name: string
  paper: string
  formula: string
  family: string
  frames: number
  ru: string
  en: string
}

export interface Report {
  preview: string
  samples: number
  parameters: number
  device: string
  peak_mib: number | null
  seconds: number
  loss: number
}

interface Point { step: number; loss: number; spread: number; main: number; aux: number }
interface Progress {
  status: string
  step?: number
  error?: string
  seconds?: number
  peak_mib?: number | null
}
export interface Run extends Progress { id: string; config: Recipe; last?: Point }
const post = (body: Recipe) => ({ method: 'POST', body: JSON.stringify(body) })
export interface VisionComponent {
  id: string
  sha256: string
  method: string
  frozen: boolean
}

export const jepaApi = {
  jepaComponents: () => request<VisionComponent[]>('/jepa/components'),
  jepaCatalog: () => request<Record<string, Method>>('/jepa/catalog'),
  jepaCheck: (c: Recipe) => request<Report>('/jepa/preflight', post(c)),
  jepaStart: (c: Recipe) => request<{id: string}>('/jepa/jobs', post(c)),
  jepaJobs: () => request<Run[]>('/jepa/jobs'),
  jepaDetails: (id: string) => request<Progress & { history?: Point[]; output?: string }>('/jepa/jobs/' + encodeURIComponent(id)),
  jepaStop: (id: string) => request('/jepa/jobs/' + encodeURIComponent(id) + '/stop', {method:'POST'}),
  jepaEncoder: async (id: string) => {
    const url = await getBaseUrl() + '/jepa/jobs/' + encodeURIComponent(id) + '/encoder'
    const response = await fetch(url, {headers: await authHeaders()})
    if (!response.ok) throw new Error('Encoder export failed · ' + response.status)
    return response.blob()
  },
  jepaNotebook: (c: Recipe, lang: string) => request('/jepa/notebook?lang=' + lang, post(c)),
}
