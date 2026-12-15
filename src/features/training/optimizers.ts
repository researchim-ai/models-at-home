import type { OptimizerName } from '@/api/types'

export interface OptimizerContext {
  stage?: string
  training_backend?: string
  tuning_method?: string
  use_lora?: boolean
  peft_variant?: string
  parallel_mode?: string
}

export function availableOptimizer(name: OptimizerName, c: OptimizerContext) {
  if (name === 'adamw' || name === 'adamw_8bit') return true
  if (c.stage?.endsWith('grpo') || c.training_backend === 'unsloth' || c.peft_variant === 'loraplus') return false
  if (['adafactor', 'galore'].includes(name) && (c.parallel_mode ?? 'single') !== 'single') return false
  if (['galore', 'muon'].includes(name) && (c.use_lora || (c.tuning_method ?? 'full') !== 'full')) return false
  return true
}
