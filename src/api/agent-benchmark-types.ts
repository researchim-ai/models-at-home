export type AgentBenchmarkId='terminal_bench_41'|'swe_pro_v2'|'arc_agi_3'|'tau_bench_20'
export interface AgentBenchmarkSpec {tasks?:TerminalTask[];issues?:string[];id:AgentBenchmarkId;name:string;runtime:string;version:string;source:string;note:string;ready:boolean;python:string}
export interface AgentBenchmarkCatalog {benchmarks:AgentBenchmarkSpec[];endpoint_note:string}
export interface AgentBenchmarkConfig {benchmark:AgentBenchmarkId;name:string;policy_url:string;policy_model:string;user_url:string;user_model:string;limit:number|null;task_ids:string[];game_ids:string[];max_steps:number;policy_tokens:number;task_timeout_seconds:number;timeout_seconds:number;max_trace_mb:number;seed:number;cpus:number;memory_gib:number;swe_subset:'full'|'hard51';tau_domain:'all'|'airline'|'retail'|'telecom';language:string}
export interface AgentBenchmarkPreflight {ready:boolean;checks:{name:string;ready:boolean;detail:string}[];note:string;scope:string;estimate_note:string}
export interface TerminalTask {
 id:string
 cpus:number
 memory_mb:number
 storage_mb:number
 gpus:number
 gpu_types:string[]
}
