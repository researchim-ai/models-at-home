import { request } from '../transport'
import type { Notebook } from '../notebook-types'

export type PipelineKind = 'llm' | 'vlm' | 'vla'
export type ExportKind = PipelineKind | 'diffusion' | 'distillation' | 'selection' | 'world' | 'workflow'
export interface ReplayOptions {run_all:boolean; include_data:boolean}

export interface PolicyDefaults {
  grpo_kl_weight: number
  grpo_clip_eps_high: number
  grpo_clip_eps_low?: number
}

export interface Lesson {
  use: string
  experiment: string
  diagnostic: string
  formula: string
}

export interface PolicyControl {
  key:'preference_beta'|'preference_margin'
  label:string
  default:number
  min:number
  max:number
  step:number
}

export interface PlaygroundInput {
  parameters?:Record<string,Record<string,number>>
  methods:string[]
  rewards:number[]
  lengths:number[]
  focus:number
  delta:number
  spread:number
  reference_delta:number
  clip?:number
  kl?:number
  threshold:number
  expired:number
  beta?:number
  margin?:number
}

export type PlaygroundResult = {id:string; skipped:'tie'} | {
  id:string; skipped?:never; indices:number[]; loss:number; advantages:number[]|null
  clip?:number[]|null; kl?:number|null
  gradients:number[][]; uniform:boolean; curve:{x:number; loss:number; gradient:number}[]
}

export interface PolicyOption {
  parameters?: Array<Omit<PolicyControl,'key'> & {key:string;label_ru:string}>
  controls?: PolicyControl[]
  retry?: boolean
  lookup?: boolean
  prefetch?: boolean
  clipping?: 'smooth'|'sequence'|'token'
  base?: string
  guide?: Record<'ru'|'en', Lesson>
  examples?: Record<'llm'|'vlm', Record<string,string>>
  mode?: 'rollout'|'online'|'pairs'|'teacher'
  needs_reference?: boolean
  version?: number
  id: string
  label: string
  description: string
  description_ru: string
  paper?: string
  example_ru?: string
  example_rewards?: number[] | null
  native_only: boolean
  text_defaults: PolicyDefaults
}

export type RewardTerm = { id: string; weight: number; param?: string }
type PairStats = {count:number;before:number;after:number;ties:number;mean_gap:number}
export type CalibrationResult = {recipe:RewardRecipe;train:PairStats;validation:PairStats}
export type RewardRecipe = { terms: RewardTerm[]; neural?:{version:1;hidden:number[][];bias:number[];output:number[]} }
export type RewardSample = { answer: string; reference: string }
export type RewardReport = {
  rows: { total: number; parts: { id: string; score: number; contribution: number }[] }[]
  mean: number
  deviation: number
  warnings: string[]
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
  optimizerMethods: () => request<{id:string; label:string; url:string; ru:Lesson; en:Lesson}[]>('/training/optimizers'),
  adapterMethods: () => request<{id:string; label:string; paper:string; ru:Lesson; en:Lesson}[]>('/training/adapters'),
  distillationMethods: () => request<{id:string; label:string; paper:string; ru:Lesson; en:Lesson}[]>('/training/distillation/methods'),
  checkDistillation: (config:object) => request<{rows:number; vocab:number; device:string; base_gib:number; free_gib:number}>('/training/distillation/check', {
    method:'POST', body:JSON.stringify(config),
  }),
  startDistillation: (config:object) => request<{run_id:string}>('/training/distillation/start', {
    method:'POST', body:JSON.stringify(config),
  }),
  calibrateRewards: (kind:'llm'|'vlm',recipe:RewardRecipe,pairs:unknown[],mode="linear") =>
    request<CalibrationResult>('/training/rewards/'+kind+'/calibrate',{method:'POST',body:JSON.stringify({recipe,pairs,mode})}),
  inspectRewards: (kind: 'llm' | 'vlm', recipe: RewardRecipe, samples: RewardSample[]) =>
    request<RewardReport>('/training/rewards/' + kind + '/lab', {
      method: 'POST', body: JSON.stringify({ recipe, samples }),
    }),
  previewReward: (kind: 'llm' | 'vlm', example: RewardExample) =>
    request<RewardScores>('/training/rewards/' + kind + '/preview', {
      method: 'POST', body: JSON.stringify(example),
    }),
  trainingRewards: (kind: 'llm' | 'vlm') => request<RewardOption[]>('/training/rewards/' + kind),
  compareAdvantages: (methods:string[],rewards:number[]) =>
    request<Array<{id:string;advantages:number[]}>>('/training/playground', {
      method:'POST', body:JSON.stringify({methods,rewards,lengths:rewards.map(()=>1),advantages_only:true}),
    }),
  playground: (input:PlaygroundInput) => request<PlaygroundResult[]>('/training/playground', {
    method:'POST', body:JSON.stringify(input),
  }),
  trainingGuides: () => request<Record<string, Record<string,{label:string; ru:Lesson; en:Lesson; paper?:string; actions?:string[]}>>>('/training/guides'),
  trainingObjectives: () => request<PolicyOption[]>('/training/objectives'),
  pipelineNotebook: (kind:ExportKind, config:object, options?:ReplayOptions) =>
    request<Notebook>('/training/notebook/' + kind + (options ? '?'+new URLSearchParams({
      run_all:String(options.run_all),include_data:String(options.include_data),
    }) : ''), {
      method: 'POST',
      body: JSON.stringify(config),
    }),
}
