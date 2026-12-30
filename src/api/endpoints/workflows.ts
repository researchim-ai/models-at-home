import type {RewardRecipe, SecondaryReward} from './pipelines'
import {request} from '../transport'

export interface Benchmark {tasks:string[];limit:number;device:'cpu'|'cuda'}
export interface ActionWorkflow {
  modality:'vla'
  environment:string
  device:'cpu'|'cuda'
  gpu:number
  seed:number
  sft_steps:number
  policy_steps:number
  group:number
  demonstrations:number
  policy_lr:number
  horizon:number
  episodes:number
  learning_rate:number
}
export type Draft=Workflow|ActionWorkflow
export interface Template {id:string;name:string;created:string;request:Draft}
export interface Workflow {
  benchmark?:Benchmark|null
  modality:'llm'|'vlm'
  backend:'transformers'|'unsloth'
  model_path:string
  dataset_path:string
  generator:string
  examples:number
  seed:number
  gpu:number|null
  sft_steps:number
  policy_steps:number
  holdout:number
  algorithm:string
  reward:string
  secondary?:SecondaryReward|null
  recipe?:RewardRecipe|null
  sft_lr:number
  policy_lr:number
}
export type Stage='data'|'sft'|'grpo'|'evaluate'|'benchmark'
export interface Plan {
  id:string
  stages:Stage[]
  data:{rows:number;removed:number;train:number;test:number;prompt:string;answer:string;image?:string;images?:number}
  gpu:{id:number;name:string;free:number}
  memory:number
  disk:number
  method:string
}
interface Entry {
  modality?:Draft['modality']
  id:string
  model:string
  created:string
  stage:Stage
  running:boolean
  status:string
  parent?:string
}
interface Episode {seed:number;success:boolean;total:number;steps:number}
interface Step {
  episodes?:Array<{step:number;count:number;success:number;mean_return:number;episodes:Episode[]}>
  policy?:string
  dataset?:string
  dataset_mae?:number|null
  dataset_accuracy?:number|null
  task?:string
  requests?:number
  report?:string
  groups?:number|null
  uniform?:number|null
  max_grad_norm?:number|null
  reward?:number|null
  run_id?:string
  step?:number
  total?:number
  loss?:number
  adapter?:string
  model_id?:string
  model?:string
}
export interface Run<T extends Draft=Workflow> extends Entry {
  benchmark?:{
    status:string
    harness_version:string
    protocol_sha256:string
    protocol:Benchmark
    rows:Array<{task:string;metric:string;value:number;samples:number|null}>
    tasks:Array<{id:string;error?:string}>
  }
  summary:Plan
  request:T
  metrics:{current?:Step;error?:string;completed:Partial<Record<Stage,Step>>}
  comparison?:{scores:Record<string,number>; rows:Array<{image?:string;thumbnail?:string;prompt:string;answer:string;predictions:Record<string,{answer:string;correct:boolean}>}>}
}
const base='/training/workflows'
const submit=(url:string,body?:object)=>request<{id:string}>(base+url,{method:'POST',body:JSON.stringify(body)})
export const workflowApi={
  workflowTemplates:()=>request<Template[]>(base+'/library'),
  workflowSave:(body:{name:string;request:Draft})=>submit('/library',body),
  workflowRemove:(key:string)=>request<{id:string}>(base+'/library/'+key,{method:'DELETE'}),
  workflowTasks:()=>request<Array<{id:string;name:string;metric:string}>>(base+'/benchmark-tasks'),
  actionRun:(key:string)=>request<Run<ActionWorkflow>>(base+'/runs/'+key),
  workflowPlan:(body:Draft,signal:AbortSignal)=>request<Plan|{issue:string}>(base+'/plan',{method:'POST',body:JSON.stringify(body),signal}),
  workflowStart:(body:Draft & {id:string})=>submit('/start',body),
  workflowStop:(key:string)=>submit('/runs/'+key+'/stop'),
  workflowRepeat:(key:string,stage:Stage)=>submit('/runs/'+key+'/repeat/'+stage),
  workflowRuns:()=>request<Entry[]>(base+'/runs'),
  workflowRun:(key:string)=>request<Run>(base+'/runs/'+key),
}