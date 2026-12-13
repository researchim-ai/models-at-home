import { api } from '@/api/client'

export const defaults = { architecture: 'latent_gru', dataset_path: '', val_data_path: '', action_type: 'continuous', action_dim: 2,
  discrete_classes: [] as number[], state_dim: 0, image_size: 32, sequence_length: 4, latent_dim: 32, hidden_dim: 128,
  batch_size: 8, learning_rate: .001, max_steps: 500, save_every: 100, eval_every: 20, kl_weight: .001, free_nats: 1,
  device: 'auto', mixed_precision: 'no' }

export type Report = Awaited<ReturnType<typeof api.preflightWorld>>

export type Trajectory = Awaited<ReturnType<typeof api.rolloutWorld>>
