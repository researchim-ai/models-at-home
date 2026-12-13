import type { DiffusionConfig } from '@/api/diffusion-types'

export const defaults:DiffusionConfig={model_id:'native_unet',native_size:'tiny',noise_schedule:'cosine',operation:'generate',model_path:'',adapter_path:'',dataset_path:'',validation_path:'',eval_every:50,prompt:'A red cube on a wooden table',device:'auto',gpu_ids:[0],image_size:32,seq_len:128,batch_size:2,max_steps:100,save_every:50,learning_rate:.0001,tuning_method:'full',sampling_steps:20,max_new_tokens:32,temperature:0,guidance_scale:7.5,seed:42,cpu_offload:true,allow_model_code:false,resume_from_checkpoint:''}
