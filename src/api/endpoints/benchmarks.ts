import { request, authHeaders, getBaseUrl } from '../transport'

export const benchmarksApi = {
  agentBenchmarkCatalog: () => request<import('../agent-benchmark-types').AgentBenchmarkCatalog>('/lab/agent-benchmarking/catalog'),
  agentBenchmarkModels: (url:string) => request<{models:string[]}>('/lab/agent-benchmarking/models',{method:'POST',body:JSON.stringify({url})}),
  agentBenchmarkPreflight: (config:import('../agent-benchmark-types').AgentBenchmarkConfig) => request<import('../agent-benchmark-types').AgentBenchmarkPreflight>('/lab/agent-benchmarking/preflight',{method:'POST',body:JSON.stringify(config)}),
  agentBenchmarkStart: (config:import('../agent-benchmark-types').AgentBenchmarkConfig) => request<{run_id:string}>('/lab/agent-benchmarking/start',{method:'POST',body:JSON.stringify(config)}),
  agentBenchmarkInstall: (benchmark:import('../agent-benchmark-types').AgentBenchmarkId) => request<{run_id:string}>('/lab/agent-benchmarking/install',{method:'POST',body:JSON.stringify({benchmark})}),
  benchmarkCatalog: () => request<import('../benchmark-types').BenchmarkCatalog>('/lab/benchmarking/catalog'),
  benchmarkPreflight: (config:Record<string,unknown>) => request<import('../benchmark-types').BenchmarkPreflight>('/lab/benchmarking/preflight',{method:'POST',body:JSON.stringify(config)}),
  benchmarkStart: (config:Record<string,unknown>) => request<{run_id:string}>('/lab/benchmarking/start',{method:'POST',body:JSON.stringify(config)}),
  benchmarkSandbox: () => request<{run_id:string}>('/lab/benchmarking/sandbox',{method:'POST'}),
  benchmarkInstall: () => request<{run_id:string}>('/lab/benchmarking/install',{method:'POST'}),
  benchmarkRaw: async(id:string,task:string) => {
    const response=await fetch((await getBaseUrl())+'/lab/benchmarking/'+encodeURIComponent(id)+'/raw/'+encodeURIComponent(task),{headers:await authHeaders()})
    if(!response.ok)throw new Error(await response.text());return response.blob()
  },
  benchmarkTraces: (id:string,filters:{cursor?:number;limit?:number;task?:string;event?:string;q?:string;outcome?:string}) => {
    const query=new URLSearchParams(Object.entries(filters).map(([key,value])=>[key,String(value)]));return request<import('../benchmark-types').BenchmarkTracePage>('/lab/benchmarking/'+encodeURIComponent(id)+'/traces?'+query)
  },
  benchmarkTraceRecord: (id:string,offset:number) => request<import('../benchmark-types').BenchmarkTrace>('/lab/benchmarking/'+encodeURIComponent(id)+'/trace-record?offset='+offset),
  benchmarkHistory: () => request<import('../benchmark-types').BenchmarkHistory>('/lab/benchmarking/history'),
}
