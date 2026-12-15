import {request} from '../transport'
import type {Lesson,RewardRecipe} from './pipelines'

export interface SelectionConfig {
  method:string; source:'file'|'generate'; dataset:string; model:string
  recipe:RewardRecipe; threshold:number; limit:number; n:number
  temperature:number; max_tokens:number; seed:number; rounds:number; learning_rate:number
  device:'cpu'|'cuda'; gpu:number
}
interface Candidate {
  answer:string; reason:string; hinted:boolean; total:number
  parts:{id:string;contribution:number}[]
}
interface SelectionResult {
  status:string; method:string; model:string; error?:string; step?:number; total?:number
  phase?:string; round?:number; rounds?:number; dataset?:string; trace?:string
  rows:{prompt:string;reference:string;candidates:Candidate[]}[]
  history?:{round:number;accepted:number;covered:number;hinted:number;candidates:number;adapter?:string;loss?:number}[]
}
const base='/training/selection'
export const selectionApi={
  selectionMethods:()=>request<{id:string;label:string;paper:string;ru:Lesson;en:Lesson}[]>(base+'/methods'),
  checkSelection:(config:SelectionConfig)=>request<{rows:number;base_gib?:number;free_gib?:number}>(base+'/check',{method:'POST',body:JSON.stringify(config)}),
  startSelection:(config:SelectionConfig)=>request<{id:string}>(base+'/jobs',{method:'POST',body:JSON.stringify(config)}),
  selectionJobs:()=>request<string[]>(base+'/jobs'),
  selectionJob:(id:string,offset:number,round:number)=>request<SelectionResult>(
    base+'/jobs/'+encodeURIComponent(id)+'?offset='+offset+'&round_id='+round),
  stopSelection:(id:string)=>request<{success:boolean}>(base+'/jobs/'+encodeURIComponent(id)+'/stop',{method:'POST'}),
}
