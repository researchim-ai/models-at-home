export interface ModelDownloadRequest {repo_id?:string; revision?:string; world_model_id?:string; diffusion_model_id?:string; game?:string; start?:boolean}
export interface ModelDownloadStatus {
  id:string;status:'missing'|'queued'|'downloading'|'ready'|'error'|'cancelled';path?:string;error?:string;
  current_file?:string;completed_files?:number;total_files?:number;completed_bytes?:number;total_bytes?:number;local?:boolean;
}
