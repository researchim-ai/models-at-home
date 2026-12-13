import { request } from '../transport'
import type { Notebook } from '../notebook-types'

export type PipelineKind = 'llm' | 'vlm' | 'vla'

export interface PolicyDefaults {
  grpo_kl_weight: number
  grpo_clip_eps_high: number
}

export interface PolicyOption {
  id: string
  label: string
  description: string
  description_ru: string
  native_only: boolean
  text_defaults: PolicyDefaults
}

export type SecondaryReward = { id: string; percent: number }
export interface RewardExample {
  primary: string
  secondary?: SecondaryReward
  answer: string
  reference: string
}
export type RewardScores = { primary: number; secondary: number | null; total: number }

export interface RewardOption {
  mixable?: boolean
  id: string
  label: string
  native_only: boolean
  api_only: boolean
}

export const pipelinesApi = {
  previewReward: (kind: 'llm' | 'vlm', example: RewardExample) =>
    request<RewardScores>('/training/rewards/' + kind + '/preview', {
      method: 'POST', body: JSON.stringify(example),
    }),
  trainingRewards: (kind: 'llm' | 'vlm') => request<RewardOption[]>('/training/rewards/' + kind),
  trainingObjectives: () => request<PolicyOption[]>('/training/objectives'),
  pipelineNotebook: (kind: PipelineKind, config: object) =>
    request<Notebook>('/training/notebook/' + kind, {
      method: 'POST',
      body: JSON.stringify(config),
    }),
}
