import { request } from '../transport'

export const trainingApi = {
  startTraining: (config: Record<string, unknown>) =>
    request<{ run_id: string }>('/training/start', {
      method: 'POST',
      body: JSON.stringify(config),
    }),

  stopTraining: (runId: string) =>
    request<{ success: boolean }>(`/training/stop/${runId}`, { method: 'POST' }),

  listRuns: () => request<{ runs: import('../types').TrainingRun[] }>('/training/runs'),

  runMetrics: (runId: string) => request<{ metrics: import('../types').MetricsSnapshot | null; history: import('../types').MetricsSnapshot[] }>(`/training/runs/${encodeURIComponent(runId)}/metrics`),

  getRun: (runId: string) => request<import('../types').TrainingRun>(`/training/runs/${runId}`),

  deleteRun: (runId: string) =>
    request<{ success: boolean }>(`/training/runs/${runId}`, { method: 'DELETE' }),

  continueTraining: (runId: string, config?: Record<string, unknown>) =>
    request<{ run_id: string }>(`/training/runs/${runId}/continue`, {
      method: 'POST',
      body: JSON.stringify(config ?? {}),
    }),
  grpoSamples: (runId: string) =>
    request<{ samples: Array<Record<string, unknown>> }>(`/training/runs/${runId}/grpo-samples`),
  runLogs: (runId: string, lines = 500) =>
    request<{ run_id: string; stdout: string; stderr: string }>(`/training/runs/${runId}/logs?lines=${lines}`),
}
