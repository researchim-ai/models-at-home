import type { PolicyOption, PipelineKind } from '@/api/endpoints/pipelines'

const limits = {
  learning_rate: [Number.MIN_VALUE, 10],
  batch_size: [1, 256],
  gradient_accumulation: [1, 128],
  max_steps: [1, 1_000_000_000],
  num_epochs: [1, 10],
  warmup_steps: [0, 10000],
  save_every: [1, 1_000_000_000],
  eval_every: [1, 1_000_000_000],
  ngu_continue_prob: [0, 1],
  ngu_threshold: [-Number.MAX_VALUE, Number.MAX_VALUE],
  ngu_max_rounds: [1, 64],
  ngu_max_age: [1, 16],
  ngu_token_budget: [2, 262144],
  preference_beta: [0.01, 10],
  preference_margin: [0, 10],
  grpo_group_size: [2, 64],
  grpo_max_new_tokens: [1, 16384],
  grpo_prompt_batch_size: [1, 64],
  grpo_train_batch_size: [1, 32],
  grpo_temperature: [0.1, 2],
  grpo_max_prompts: [10, 100000],
} as const

export type Parameter = keyof typeof limits
export type Parameters = Partial<Record<Parameter, number>>
export type ParameterSet = { version: 1; scope: string; name: string; values: Parameters }

export function parameterScope(kind: PipelineKind, config: Record<string, unknown>, policy?:PolicyOption) {
  const stage = String(config.stage ?? 'pretrain')
  const epochs = kind === 'llm' && (config.training_mode ?? (stage === 'sft' ? 'epochs' : 'steps')) === 'epochs'
  const fields: Parameter[] = ['learning_rate', epochs ? 'num_epochs' : 'max_steps',
    stage === 'grpo' ? 'grpo_train_batch_size' : 'batch_size']
  if (kind !== 'vlm') fields.push('gradient_accumulation')
  if (kind === 'llm') fields.push('warmup_steps')
  if (kind === 'vla') fields.push('save_every', 'eval_every')
  const mode = stage.endsWith('grpo') ? (policy?.mode ?? 'rollout') : 'rollout'
  if (stage.endsWith('grpo') && (mode === 'rollout' || mode === 'online')) {
    if (policy?.retry) fields.push('ngu_continue_prob', 'ngu_threshold', 'ngu_max_rounds', 'ngu_max_age', 'ngu_token_budget')
    fields.push('grpo_group_size', 'grpo_max_new_tokens')
    if (stage === 'grpo') {
      if (mode === 'rollout') fields.push('grpo_prompt_batch_size')
      fields.push('grpo_temperature', 'grpo_max_prompts')
    }
  }
  const controls = stage.endsWith('grpo') ? policy?.controls ?? [] : []
  for (const field of controls) fields.push(field.key)
  const scope = [kind, stage, epochs ? 'epochs' : 'steps', ...(mode === 'rollout' && !fields.includes('ngu_threshold') ? [] : [config.grpo_algorithm])].join('/')
  const values = Object.fromEntries(fields.map(key => [key, config[key]])) as Parameters
  if (epochs && values.num_epochs === undefined) values.num_epochs = config.epochs as number
  const caps: Parameters = kind === 'vlm' ? { batch_size: 16, max_steps: 10000 }
    : kind === 'vla' ? { batch_size: 128 }
    : { gradient_accumulation: 32, grpo_group_size: 32, max_steps: stage === 'pretrain' ? 1000000 : 100000 }
  for (const field of controls) caps[field.key] = field.max
  return { scope, fields, values, caps }
}

export function validSet(data: unknown, context: ReturnType<typeof parameterScope>): data is ParameterSet {
  const item = data as ParameterSet
  if (item?.version !== 1 || item.scope !== context.scope || typeof item.name !== 'string'
      || !item.name.trim() || item.name.length > 60 || !item.values
      || Object.keys(item).length !== 4 || Object.keys(item.values).length !== context.fields.length) return false
  const { grpo_train_batch_size, grpo_prompt_batch_size, grpo_group_size } = item.values
  if (grpo_train_batch_size && grpo_prompt_batch_size && grpo_group_size &&
      grpo_train_batch_size > grpo_prompt_batch_size * grpo_group_size) return false
  if (item.values.ngu_token_budget && grpo_group_size && item.values.ngu_token_budget < grpo_group_size) return false
  return context.fields.every(key => {
    const value = item.values[key]
    const [min, max] = limits[key]
    if (typeof value !== 'number' || !Number.isFinite(value) || value < min || value > (context.caps[key] ?? max)) return false
    return key === 'ngu_continue_prob' || key === 'ngu_threshold' || key === 'learning_rate' || key === 'preference_beta' || key === 'preference_margin' || key === 'grpo_temperature' || Number.isInteger(value)
  })
}

export function pickValues(values: Parameters, fields: Parameter[]): Parameters {
  return Object.fromEntries(fields.map(key => [key, values[key]]))
}

// Undo only settings that still have their applied value. Manual edits take precedence.
export function reversibleFields(current: Parameters, applied: Parameters, previous: Parameters) {
  return (Object.keys(applied) as Parameter[]).filter(key =>
    current[key] === applied[key] && Number.isFinite(previous[key]))
}

export function llmPatch(values: Parameters, grpo = false) {
  return {
    ...values,
    ...(values.num_epochs !== undefined && { epochs: values.num_epochs }),
    ...(values.grpo_train_batch_size !== undefined && { batch_size: values.grpo_train_batch_size }),
    ...(grpo && values.learning_rate !== undefined && { grpo_learning_rate: 0 }),
    ...(grpo && values.max_steps !== undefined && { grpo_max_steps: 0, grpo_max_optim_steps: 0 }),
  }
}
