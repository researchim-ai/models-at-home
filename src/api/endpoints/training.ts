import { request } from '../transport'

type OnlinePart = {scenario:string; count:number; validation:number}
type OnlineRequest = {seed:number;demonstrations?:boolean} & (OnlinePart | {mix:OnlinePart[]})

export const trainingApi = {
  rolloutEngines:()=>request<{linux:boolean;installed:Record<string,boolean>}>('/training/rollout-engines'),
  onlineScenarios:()=>request<Array<{id:string;name:string;turns:number;tools:string[];preview:string;advanced?:boolean}>>('/training/online-environments'),
  playEpisode:(scenario:string,seed:number,actions:string[]) =>
    request<{prompt:string;initial:string;tools:string[];turns:number;done:boolean;passed:boolean;
      steps:Array<{action:string;observation:string;ok:boolean}>}>('/training/online-environments/play',
      {method:'POST',body:JSON.stringify({scenario,seed,actions})}),
  prepareScenarios:(config:OnlineRequest)=>
    request<{train:string;validation:string;turns:number;preview:string;demonstrations?:string;sizes?:{count:number;validation:number}}>('/training/online-environments',{method:'POST',body:JSON.stringify(config)}),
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
  policySteps: (runId:string, step?:number) =>
    request<import('../policy-inspector').PolicySteps>(`/training/runs/${encodeURIComponent(runId)}/policy-steps${step==null?'':'?step='+step}`),
  grpoSamples: (runId: string) =>
    request<{ samples: Array<Record<string, unknown>> }>(`/training/runs/${runId}/grpo-samples`),
  runLogs: (runId: string, lines = 500) =>
    request<{ run_id: string; stdout: string; stderr: string }>(`/training/runs/${runId}/logs?lines=${lines}`),
}
