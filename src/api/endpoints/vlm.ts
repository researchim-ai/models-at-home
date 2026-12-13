import { request } from '../transport'

export const vlmApi = {
  preflightVLM: (config: Record<string, unknown>) => request<import('../types').VLMPreflightReport>('/vlm/preflight', {
    method: 'POST', body: JSON.stringify(config),
  }),
  startVLMTraining: (config: Record<string, unknown>) =>
    request<{ run_id: string }>('/vlm/start', {
      method: 'POST',
      body: JSON.stringify(config),
    }),
  stopVLMTraining: (runId: string) =>
    request<{ success: boolean }>(`/vlm/stop/${runId}`, { method: 'POST' }),
  listVLMRuns: () => request<{ runs: import('../types').TrainingRun[] }>('/vlm/runs'),
  vlmStatus: () => request<{ loaded: boolean; model_path: string | null }>('/vlm/status'),
  loadVLM: (modelPath: string) =>
    request<{ success: boolean }>('/vlm/load', {
      method: 'POST',
      body: JSON.stringify({ model_path: modelPath }),
    }),
  unloadVLM: () => request<{ success: boolean }>('/vlm/unload', { method: 'POST' }),
  generateVLM: (data: { prompt: string; image_base64: string; max_tokens?: number; temperature?: number }) =>
    request<{ text: string }>('/vlm/generate', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
}
