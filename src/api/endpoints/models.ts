import { request } from '../transport'

export const modelsApi = {
  ensureModelDownload: (data: import('../model-download-types').ModelDownloadRequest) =>
    request<import('../model-download-types').ModelDownloadStatus>('/models/downloads', {method:'POST',body:JSON.stringify(data)}),
  modelDownloadStatus: (id: string) => request<import('../model-download-types').ModelDownloadStatus>(`/models/downloads/${encodeURIComponent(id)}`),
  cancelModelDownload: (id: string) => request<import('../model-download-types').ModelDownloadStatus>(`/models/downloads/${encodeURIComponent(id)}/cancel`, {method:'POST'}),
  listModels: () => request<{ models: import('../types').ModelInfo[] }>('/models/local'),
  listTrainedModels: () => request<{ models: import('../types').ModelInfo[] }>('/models/trained'),
  downloadModel: (data: import('../types').HFDownloadRequest) =>
    request<{ success: boolean; path: string }>('/models/download', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  deleteLocalModel: (name: string) =>
    request<{ success: boolean }>(`/models/local/${encodeURIComponent(name)}`, { method: 'DELETE' }),
  estimateMemory: (config: Record<string, unknown>) =>
    request<{ vram_gb: number; params: number }>('/models/estimate-memory', {
      method: 'POST',
      body: JSON.stringify(config),
    }),
  estimateMemoryDetailed: (config: Record<string, unknown>, batchSize: number, distributedMode: string, numGpus: number) =>
    request<Record<string, unknown>>('/models/estimate-memory-detailed', {
      method: 'POST',
      body: JSON.stringify({ config, batch_size: batchSize, distributed_mode: distributedMode, num_gpus: numGpus }),
    }),
  getChatTemplate: (modelPath: string) =>
    request<{ has_template: boolean; template: string | null }>(`/models/chat-template?model_path=${encodeURIComponent(modelPath)}`),
}
