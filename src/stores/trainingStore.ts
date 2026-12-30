import { availableOptimizer } from '@/features/training/optimizers'
import { create } from 'zustand'
import type { TrainingConfig, TrainingRun, MetricsSnapshot, TrainingStage } from '@/api/types'

interface TrainingState {
  activeRunId: string | null
  runs: TrainingRun[]
  currentMetrics: MetricsSnapshot | null
  metricsHistory: MetricsSnapshot[]
  config: Partial<TrainingConfig>
  selectedChatModel: string | null

  setActiveRunId: (id: string | null) => void
  setRuns: (runs: TrainingRun[]) => void
  pushMetrics: (m: MetricsSnapshot) => void
  hydrateMetrics: (runId: string, history: MetricsSnapshot[], latest: MetricsSnapshot | null) => void
  clearMetrics: () => void
  updateConfig: (partial: Partial<TrainingConfig>) => void
  setStage: (stage: TrainingStage) => void
  resetConfig: () => void
  setSelectedChatModel: (path: string | null) => void
}

// Baseline common to every stage. Values mirror the defaults in the original
// models-at-home Streamlit LLM page (homellm/app/LLM.py) so behaviour matches.
const baseDefaults: Partial<TrainingConfig> = {
  model_type: 'home',
  optimizer: 'adamw',
  batch_size: 4,
  gradient_accumulation: 8,
  weight_decay: 0.1,
  betas: '0.9,0.95',
  eps: 1e-8,
  mixed_precision: 'bf16',
  fp16_pure: false,
  flash_attention: true,
  use_flash_attention: true,
  gradient_checkpointing: true,
  grad_checkpoint: true,
  liger_kernel: true,
  use_liger: true,
  liger_fused_ce: true,
  output_dir: 'out',
  save_every: 100,
  log_every: 10,
  export_on_checkpoint: true,
  merge_lora: true,
  max_grad_norm: 1.0,
  min_lr_ratio: 0.0,
  scheduler_resync_on_resume: true,
  parallel_mode: 'single',
  training_backend: 'models-at-home',
  // Architecture (used for pretrain from scratch)
  hidden_size: 512,
  num_layers: 8,
  n_heads: 8,
  vocab_size: 50257,
  num_experts: 8,
  num_experts_per_tok: 2,
  expert_type: 'swiglu',
  // Tuning
  tuning_method: 'full',
  use_lora: false,
  lora_rank: 32,
  lora_r: 32,
  lora_alpha: 32,
  lora_dropout: 0.05,
  lora_target_modules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
}

// Stage-specific presets — these ONLY get applied when switching to that stage
// and replace stage-owned fields without clobbering general toggles the user set.
export const stagePresets: Record<TrainingStage, Partial<TrainingConfig>> = {
  pretrain: {
    stage: 'pretrain',
    learning_rate: 5e-4,
    lr_scheduler: 'cosine',
    warmup_steps: 1000,
    training_mode: 'steps',
    max_steps: 10000,
    num_epochs: 1,
    epochs: 1,
    seq_len: 2048,
    hidden_size: 512,
    num_layers: 8,
    n_heads: 8,
  },
  continual_pretrain: {
    stage: 'continual_pretrain',
    learning_rate: 5e-5,
    lr_scheduler: 'cosine',
    warmup_steps: 200,
    training_mode: 'steps',
    max_steps: 10000,
    num_epochs: 1,
    epochs: 1,
    seq_len: 2048,
  },
  sft: {
    stage: 'sft',
    learning_rate: 2e-5,
    lr_scheduler: 'cosine',
    warmup_steps: 100,
    training_mode: 'epochs',
    max_steps: 1000,
    num_epochs: 3,
    epochs: 3,
    sft_max_seq_length: 2048,
    sft_data_format: 'chat',
    sft_packing: false,
    sft_train_on_completions_only: false,
  },
  grpo: {
    stage: 'grpo',
    learning_rate: 5e-6,
    lr_scheduler: 'constant_with_warmup',
    warmup_steps: 0,
    training_mode: 'steps',
    max_steps: 500,
    grpo_algorithm: 'grpo',
    grpo_group_size: 8,
    grpo_temperature: 0.7,
    grpo_max_new_tokens: 1024,
    grpo_kl_weight: 0,
    grpo_clip_eps_high: 0.2,
    grpo_clip_eps_low: 0.2,
    grpo_prompt_batch_size: 8,
    grpo_train_batch_size: 2,
    grpo_max_prompts: 1000,
    grpo_reward_fn: 'exact_match',
    grpo_secondary_reward: undefined,
    grpo_reward_recipe: undefined,
    grpo_reward_rules: [],
  },
}

const defaultConfig: Partial<TrainingConfig> = {
  ...baseDefaults,
  ...stagePresets.pretrain,
}

export const useTrainingStore = create<TrainingState>((set) => ({
  activeRunId: null,
  runs: [],
  currentMetrics: null,
  metricsHistory: [],
  config: { ...defaultConfig },
  selectedChatModel: null,

  setActiveRunId: (activeRunId) => set(state => activeRunId === state.activeRunId
    ? state
    : { activeRunId, currentMetrics: null, metricsHistory: [] }),
  setSelectedChatModel: (selectedChatModel) => set({ selectedChatModel }),
  setRuns: (runs) => set({ runs }),

  pushMetrics: (m) => set(state => {
    const points = new Map(state.metricsHistory.map(point => [point.step, point]))
    const previous = points.get(m.step)
    if (!previous || m.timestamp >= previous.timestamp) points.set(m.step, m)
    const current = state.currentMetrics
    const newest = !current || m.step > current.step || (m.step === current.step && m.timestamp >= current.timestamp)
    return { currentMetrics: newest ? m : current,
      metricsHistory: [...points.values()].sort((a, b) => a.step - b.step).slice(-500) }
  }),

  hydrateMetrics: (runId, history, latest) => set(state => {
    if (state.activeRunId !== runId) return state
    const points = new Map(history.map(point => [point.step, point]))
    if (latest) points.set(latest.step, latest)
    for (const point of state.metricsHistory) {
      const previous = points.get(point.step)
      if (!previous || point.timestamp >= previous.timestamp) points.set(point.step, point)
    }
    const merged = [...points.values()].sort((a, b) => a.step - b.step).slice(-500)
    const candidates = [state.currentMetrics, latest, merged.at(-1)].filter((point): point is MetricsSnapshot => !!point)
    const current = candidates.sort((a, b) => b.step - a.step || b.timestamp - a.timestamp)[0] ?? null
    return { metricsHistory: merged, currentMetrics: current }
  }),

  clearMetrics: () => set({ currentMetrics: null, metricsHistory: [] }),

  updateConfig: (partial) =>
    set((s) => {
      const config = { ...s.config, ...partial }
      if (config.tuning_method !== 'lora' || (config.stage==='grpo' && config.fp16_pure && config.mixed_precision==='fp16') || (config.parallel_mode ?? 'single') !== 'single' ||
          (config.training_backend === 'unsloth' && config.peft_variant !== 'rslora') ||
          (config.peft_variant === 'adalora' && (config.stage !== 'sft' || config.training_mode === 'epochs'))) {
        config.peft_variant = undefined
      }
      if (config.optimizer && !availableOptimizer(config.optimizer, config)) config.optimizer = 'adamw'
      if (config.parallel_mode === 'multi_gpu' || (config.fp16_pure && config.mixed_precision === 'fp16')) {
        config.policy_turns = undefined
      }
      if (config.stage !== 'grpo' || config.grpo_algorithm !== 'grpo' || config.parallel_mode === 'multi_gpu' ||
          (config.fp16_pure && config.mixed_precision === 'fp16')) {
        config.policy_curriculum = undefined
        config.policy_record_observations = undefined
      }
      if (config.stage !== 'grpo' || config.grpo_algorithm !== 'grpo' || config.training_backend !== 'models-at-home' ||
          config.tuning_method !== 'lora' || config.fp16_pure || (config.lora_r ?? 0) > 64 ||
          (config.policy_rollout_gpu != null && (config.gpu_ids?.length !== 1 || config.gpu_ids.includes(config.policy_rollout_gpu))) ||
          (config.peft_variant && config.peft_variant !== 'lora') ||
          config.policy_token_budget || config.mixed_precision === 'no' ||
          (config.parallel_mode ?? 'single') !== 'single') {
        config.policy_rollout_gpu = undefined
      }
      const changedSplit = (['dataset_path','data_path','grpo_dataset_path','val_data_path'] as const)
        .some(key=>key in partial && partial[key]!==s.config[key])
      if (config.stage !== 'grpo' || !['grpo','ngu'].includes(config.grpo_algorithm ?? 'grpo') ||
          (config.policy_turns ?? 1) < 4 || (config.grpo_max_new_tokens ?? 0) < 128 ||
          config.grpo_reward_fn !== 'exact_match' || config.grpo_reward_recipe || config.grpo_secondary_reward ||
          config.grpo_reward_rules?.length || (changedSplit && !partial.policy_transfer_count))
        config.policy_transfer_count = undefined
      if (!config.policy_curriculum || (config.policy_turns ?? 1) <= 1 || !config.val_data_path ||
          (changedSplit && !partial.policy_round_steps))
        config.policy_round_steps = undefined
      if (!config.policy_round_steps || (changedSplit && !partial.policy_round_steps)) {
        config.policy_error_replay = undefined
        config.policy_fade_demos = undefined
      }
      if ((config.policy_turns ?? 1) <= 1) config.policy_record_observations = undefined
      if (config.policy_rollout_gpu == null) config.policy_rollout_mode = undefined
      if (config.stage !== 'grpo' || config.grpo_algorithm !== 'grpo' || config.training_backend !== 'models-at-home' ||
          config.fp16_pure || (config.parallel_mode ?? 'single') !== 'single' ||
          (config.policy_rollout_gpu != null && config.policy_rollout_engine !== 'transformers')) {
        config.policy_deterministic = undefined
      }
      return {config}
    }),

  setStage: (stage) =>
    set((s) => {
      const preset = { ...stagePresets[stage], preference_beta: undefined, preference_margin: undefined }
      const next = { ...s.config, ...preset, model_type: stage === 'pretrain' ? 'home' : 'hf' }
      next.peft_variant = undefined
      next.policy_params = undefined
      next.policy_transfer_count = undefined
      next.policy_round_steps = undefined
      next.policy_fade_demos = undefined
      next.policy_error_replay = undefined
      next.policy_rollout_gpu = undefined
      next.policy_deterministic = undefined
      if (next.optimizer && !availableOptimizer(next.optimizer, next)) next.optimizer = 'adamw'
      if (stage !== 'grpo') {
        next.val_data_path = undefined
        next.policy_save_best = undefined
        next.policy_turns = undefined
        next.policy_curriculum = undefined
        next.policy_record_observations = undefined
        next.policy_patience = undefined
        next.policy_token_budget = undefined
        next.grpo_reward_recipe = undefined
        next.grpo_secondary_reward = undefined
      }
      return { config: next }
    }),

  resetConfig: () => set({ config: { ...defaultConfig } }),
}))
