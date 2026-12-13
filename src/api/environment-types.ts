export interface EnvironmentConfig {name:string;adapter:'grid'|'gymnasium'|'http';env_id:string;base_url:string;episodes:number;max_steps:number;seed:number;image_size:number;validation_fraction:number;policy:'random'|'expert';instruction:string}
export interface EnvironmentSpace {type:'discrete'|'continuous';n?:number;low?:number[];high?:number[]}
export interface EnvironmentProbe {ready:boolean;error?:string;action_space?:EnvironmentSpace;state_dim?:number;frame_size?:number[];note?:string}
export interface EnvironmentResult {dataset_paths:Record<'world_train'|'world_val'|'vla_train'|'vla_val',string>;episodes:number;transitions:number;returns:number[];action_space:EnvironmentSpace;state_dim:number;image_size:number;policy:string;stopped:boolean;quality_note:string}
export interface EnvironmentJob {run_id:string;config:EnvironmentConfig;metrics:{status:string;error?:string;episodes?:number;transitions?:number;returns?:number[]};result:EnvironmentResult|null;running:boolean}
export type EnvironmentConnection=Pick<EnvironmentConfig,'name'|'adapter'|'env_id'|'base_url'>&{id:string}
