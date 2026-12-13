import { request } from '../transport'

export const agentApi = {
  startAgentServer: (config?: Record<string, unknown>) =>
    request<{ success: boolean }>('/agent/start-server', {
      method: 'POST',
      body: JSON.stringify(config ?? {}),
    }),
  stopAgentServer: () =>
    request<{ success: boolean }>('/agent/stop-server', { method: 'POST' }),
  agentServerStatus: () =>
    request<{ running: boolean; model?: string }>('/agent/server-status'),
  listAgentSessions: () =>
    request<{ sessions: import('../types').AgentSession[] }>('/agent/sessions'),
  createAgentSession: () =>
    request<import('../types').AgentSession>('/agent/sessions', { method: 'POST' }),
  deleteAgentSession: (id: string) =>
    request<{ success: boolean }>(`/agent/sessions/${id}`, { method: 'DELETE' }),
  agentTools: () =>
    request<{ groups: import('../types').AgentToolGroup[]; tools: import('../types').AgentTool[] }>('/agent/tools'),
  agentCapabilities: () =>
    request<{ capabilities: Record<string, unknown> }>('/agent/capabilities'),
  agentRuns: (status: string = 'all') =>
    request<{ status_filter: string; count: number; runs: import('../types').AgentRun[] }>(`/agent/runs?status=${encodeURIComponent(status)}`),
  stopAgentRun: (runId: string) =>
    request<{ run_id: string; stopped: boolean; reason?: string }>(`/agent/runs/${encodeURIComponent(runId)}/stop`, { method: 'POST' }),
}
