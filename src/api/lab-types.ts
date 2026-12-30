export type LabView='evaluation'|'experiments'|'models'|'data'|'jobs'|'interpretability'
export interface LabRun {id:string;kind:string;name:string;created_at:number;status:string;running:boolean;config:Record<string,unknown>;metrics:Record<string,unknown>;history:{step:number;loss:number|null;val_loss?:number|null;reward?:number|null}[];tags:string[];provenance?:Record<string,unknown>;dataset?:string;model?:string}
export interface LabModel {id:string;name:string;path:string;size_bytes:number;type:string;format:string;owned:boolean;can_trash:boolean;run_ids:string[];config:Record<string,unknown>;adapter:Record<string,unknown>;base_model?:string}
export interface LabDataset {id:string;name:string;target:string;counts:{train:number;validation:number};train_path:string;validation_path:string;evaluation_only:boolean;raw_only:boolean}
export interface LabInventory {experiments:LabRun[];models:LabModel[];datasets:LabDataset[]}
export interface LabJob {run_id:string;config:Record<string,unknown>;metrics:{status:string;error?:string;completed_rows?:number;scanned?:number;elapsed_seconds?:number;phase?:string;download_bytes?:number;download_total_bytes?:number;download_file?:string;current_task?:string;completed_tasks?:number;total_tasks?:number;completed_requests?:number;exported_bytes?:number;total_bytes?:number};result:Record<string,unknown>|null;running:boolean}
export interface QueueEntry {agent_pipeline?:string;agent_stage?:string;series_id?:string;id:string;kind:string;name:string;payload:Record<string,unknown>;priority:number;resource:'cpu'|'cuda';memory_gib:number;status:string;reason:string;run_id:string|null;created_at:number}
export interface LabQueue {enabled:boolean;entries:QueueEntry[];resources:{free_ram_gib:number;gpus:{id:number;free_gib:number;total_gib:number}[]}}
export interface ModelTrash {id:string;name:string;original_path:string;size_bytes:number;created_at:number}

export interface SeriesVariant {baseline?:boolean;blocks?:number;hidden_size?:number;algorithm:string;learning_rate:number;seed:number}
export interface SeriesPlan {series_id:string|null;jobs:number;variants:(SeriesVariant & {kl:number|null;clip_low:number|null;clip_high:number|null})[]}
interface SeriesMetric {benchmark:string;task:string;metric:string}
export interface SeriesReport {
  queue_enabled?:boolean
  architectures?:Record<string,Record<string,unknown>>
  files?:Record<string,{path:string;size:number;updated_ns:number}>|null
  rows:(SeriesVariant & {kind:string;status:string;reason:string;run_id:string|null;step?:number;loss_delta?:number;limit?:number|null;partial?:boolean;scores:(SeriesMetric & {value:number})[]})[]
  summary:(SeriesMetric & Omit<SeriesVariant,'seed'> & {count:number;mean:number;sd:number|null})[]
}
