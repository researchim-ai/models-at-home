import type { BlueprintAnalysis } from './builder'
export type ResearchTask = 'llm' | 'vlm' | 'vla'
export interface LabProfile {
  task: ResearchTask; batch_size: number; seq_len: number; seed: number; steps: number; learning_rate: number
  vision_component?: import('@/api/endpoints/jepa').VisionComponent | null
  vision_image_size: number; vision_patch_size: number; action_type: 'continuous' | 'discrete' | 'hybrid'
  action_dim: number; action_horizon: number; state_dim: number; hidden_dim: number; discrete_classes: number[]
}
export const defaultLabProfile: LabProfile = { task:'llm',batch_size:1,seq_len:16,seed:42,steps:2,learning_rate:.001,
  vision_image_size:32,vision_patch_size:8,action_type:'continuous',action_dim:7,action_horizon:4,state_dim:7,hidden_dim:64,discrete_classes:[4] }
export interface PaperReference { title:string; authors:string; year:number|null; url:string; relationship:string }
export interface BlockResearch { summary:{ru:string;en:string}; formula:string; shape_contract:string; origin:{ru:string;en:string}; references:PaperReference[]; tradeoffs:string[]; experiments:string[] }
export interface BlockTrace { path:string; parent:string|null; type:string; input_shape:number[]; input_shapes?:number[][]; output_shape:number[]; parameters:number; own_parameters:number; train_calls_max:number; dense_macs_estimate:number; inputs?:string[] }
export interface LabAnalysis extends BlueprintAnalysis {
  blueprint:Record<string,unknown>; effective_blueprint:Record<string,unknown>; source_hash:string; effective_hash:string; profile:LabProfile
  blocks:BlockTrace[]; dense_macs_estimate:number; eval_dense_macs_estimate?:number; fp32_adam_parameter_floor_mib:number; output_tensor_volume_mib:number
  hardware:{ram_available_mib:number;torch_cuda_available:boolean;fit_status:string}
  contracts:{task:ResearchTask;text_tokens:number;vision_tokens:number;vocabulary:number;output:string;adapter:string}
  capabilities:Record<ResearchTask,{supported:boolean;modes:string[];notes:string[]}>
}
export interface ActivationStats { shape:number[];finite_fraction:number;mean:number|null;std:number|null;rms:number|null;abs_max:number|null;zero_fraction:number|null;token_variation?:number;relative_change?:number|null;optimizer_step?:number }
export interface ProbeResult {
  source_hash:string; effective_hash:string; data_fingerprint:string; profile:LabProfile; device:string;precision:string; loss_history:number[];optimizer_steps:number;weight_update_norm:number
  elapsed_ms:number; process_peak_rss_mib:number; causality:{passed:boolean;max_prefix_change:number}; image_sensitivity:number|null
  blocks:Array<{path:string;type:string;observed_forward_calls:number;last_activation:ActivationStats; samples:ActivationStats[]; gradient_norm:number|null; parameters_without_grad:number}>
  gradients:Array<{name:string;parameters:number;gradient_norm:number|null;update_norm:number}>
  operators:Array<{name:string;calls:number;self_cpu_ms:number;flops:number}>;warnings:string[]
}

export interface RuntimeSignalsData {graph?:Array<{id:string;type:string;inputs:string[]}>;step:number;device:string;gradient_stage:string;note:string;blocks:Array<{path:string;type:string;shape:number[];sampled_values:number;finite_fraction:number;rms:number|null;std:number|null;gradient_rms_sampled:number|null;parameters_without_grad:number}>}
