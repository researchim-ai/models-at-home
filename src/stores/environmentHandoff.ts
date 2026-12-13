import {create} from 'zustand'
import type {EnvironmentResult} from '@/api/environment-types'
interface Dataset {dataset_path:string;val_data_path:string;action_type:'discrete'|'continuous';action_dim:number;state_dim:number;image_size:number}
export const useEnvironmentHandoff=create<{target:'vla'|'world'|null;config:Dataset|null;set:(target:'vla'|'world',result:EnvironmentResult,hasValidation:boolean)=>void;clear:()=>void}>(set=>({target:null,config:null,
 set:(target,result,hasValidation)=>set({target,config:{dataset_path:result.dataset_paths[target==='vla'?'vla_train':'world_train'],val_data_path:hasValidation?result.dataset_paths[target==='vla'?'vla_val':'world_val']:'',action_type:result.action_space.type,action_dim:result.action_space.type==='discrete'?result.action_space.n!:result.action_space.low!.length,state_dim:result.state_dim,image_size:result.image_size}}),
 clear:()=>set({target:null,config:null})}))
