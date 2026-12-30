export interface PolicyRow {
  more_calls?:boolean
  calls?: Array<{frame_tokens?:number;observation?:string;truncated?:boolean;tool?:string;key:string;found:boolean;state?:string;next_state?:string;goal?:boolean}>
  group: string
  position: number | null
  version: number | null
  reward: number
  advantage: number
  text: string
  shortened: boolean
  tokens: number
  outside: number
  loss: number
  weight: number
  ids: number[]
  pieces?: string[]
  mask: boolean[]
  old: number[]
  current: number[]
  reference: number[] | null
  correction?: number[] | null
  sampler: number[] | null
  sampler_gap: number | null
}

export interface PolicySnapshot {
  step: number
  version: number
  algorithm: string
  max_age: number | null
  responses: number
  zero_advantages: number
  tokens: number
  outside: number
  low: number
  high: number
  mean_abs_delta: number
  groups: Record<string, {vision?:boolean;messages?:Array<{role:'user'|'assistant'|'system';content:string}>;prompt:string; index:number; size:number|null; rewards:number[]|null}>
  rows: PolicyRow[]
}

export interface PolicySteps {
  steps: number[]
  snapshot: PolicySnapshot | null
}
