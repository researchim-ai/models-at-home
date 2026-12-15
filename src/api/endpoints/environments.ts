import { request, authHeaders, getBaseUrl, datasetFile } from '../transport'

export const environmentsApi = {
  refreshEnvironmentProviders: () => request<import('../agent-data-types').AgentDataCatalog>('/environments/data/catalog?refresh=true'),
  agentDataLogs: (id:string) => request<{stdout:string;stderr:string}>(`/environments/data/jobs/${encodeURIComponent(id)}/logs`),
  trainingEnvironmentRuntime: (kind:'gem'|'harbor') => request<{status:string;ready:boolean;python:string;running:boolean;error?:string}>('/environments/data/training/runtime/'+kind),
  installTrainingEnvironmentRuntime: (kind:'gem'|'harbor') => request<{success:boolean}>('/environments/data/training/runtime/'+kind+'/install',{method:'POST'}),
  probeResearchEnvironment: (config:import('../agent-data-types').ResearchProbeConfig) => request<import('../agent-data-types').ResearchProbe>('/environments/data/research/probe',{method:'POST',body:JSON.stringify(config)}),
  agentGenerationConnections: () => request<{connections:{id:string;name:string;config:import('../agent-data-types').AgentDataConfig}[]}>('/environments/data/connections'),
  saveAgentGenerationConnection: (name:string,config:import('../agent-data-types').AgentDataConfig) => request<{id:string}>('/environments/data/connections',{method:'POST',body:JSON.stringify({name,config})}),
  agentDatasetImage: (id:string,split:string,index:number) => datasetFile(`/environments/data/jobs/${encodeURIComponent(id)}/records/${index}/image?split=${encodeURIComponent(split)}`),
  agentDatasetDownload: (id:string,split:string) => datasetFile(`/environments/data/jobs/${encodeURIComponent(id)}/download?split=${encodeURIComponent(split)}`),
  agentDatasetPage: (id:string,split:string,offset:number,search:string) => request<import('../agent-data-types').DatasetPage>(`/environments/data/jobs/${encodeURIComponent(id)}/records?split=${encodeURIComponent(split)}&offset=${offset}&limit=10&search=${encodeURIComponent(search)}`),
  agentDatasetRecord: (id:string,split:string,index:number) => request<{index:number;record:Record<string,unknown>}>(`/environments/data/jobs/${encodeURIComponent(id)}/records/${index}?split=${encodeURIComponent(split)}`),
  mergeAgentDatasets: (config:import('../agent-data-types').DatasetMergeConfig) => request<{run_id:string}>('/environments/data/merge',{method:'POST',body:JSON.stringify(config)}),
  probeOpenEnv: (url:string) => request<{action:Record<string,unknown>;protocol:string}>('/environments/data/openenv/probe',{method:'POST',body:JSON.stringify({url})}),
  openEnvRuntime: () => request<import('../agent-data-types').OpenEnvRuntime>('/environments/data/openenv/runtime'),
  stopOpenEnvInstall: () => request<{success:boolean}>('/environments/data/openenv/install/stop',{method:'POST',body:'{}'}),
  installOpenEnvRuntime: () => request<{success:boolean}>('/environments/data/openenv/install',{method:'POST',body:'{}'}),
  agentDataCatalog: () => request<import('../agent-data-types').AgentDataCatalog>('/environments/data/catalog'),
  agentDataJobs: () => request<{runs:import('../agent-data-types').AgentDataJob[]}>('/environments/data/jobs'),
  rlCandidateRecords: (id:string,offset=0) => request<{rows:{index:number;record:{messages:{role:string;content:string}[];environment_metadata:{reward:number|null;reward_method?:string;verification_scope?:string;runtime_error?:{exception_message?:string};attack_evaluated?:boolean;attack_success?:boolean|null;model:string}}}[];has_more:boolean;next_offset:number}>(`/environments/data/jobs/${encodeURIComponent(id)}/rollouts?offset=${offset}`),
  agentDataJob: (id:string) => request<import('../agent-data-types').AgentDataJob>(`/environments/data/jobs/${encodeURIComponent(id)}`),
  prepareAgentData: (c:import('../agent-data-types').AgentDataConfig) => request<{run_id:string}>('/environments/data/jobs',{method:'POST',body:JSON.stringify(c)}),
  stopAgentData: (id:string) => request<{success:boolean}>(`/environments/data/jobs/${encodeURIComponent(id)}/stop`,{method:'POST'}),
  environmentCatalog: () => request<{adapters:{id:string;name:string;available:boolean}[];gym_examples:string[]}>('/environments/catalog'),
  environmentConnections: () => request<{connections:import('../environment-types').EnvironmentConnection[]}>('/environments/connections'),
  saveEnvironment: (c:Pick<import('../environment-types').EnvironmentConfig,'name'|'adapter'|'env_id'|'base_url'>) => request<import('../environment-types').EnvironmentConnection>('/environments/connections',{method:'POST',body:JSON.stringify(c)}),
  nguNotebook: (config:import('../environment-types').EnvironmentConfig, language:'ru'|'en') =>
    request<object>(`/environments/ngu/notebook?language=${language}`, {method:'POST',body:JSON.stringify(config)}),
  probeEnvironment: (c:import('../environment-types').EnvironmentConfig) => request<import('../environment-types').EnvironmentProbe>('/environments/probe',{method:'POST',body:JSON.stringify(c)}),
  environmentJobs: () => request<{runs:import('../environment-types').EnvironmentJob[]}>('/environments/jobs'),
  environmentJob: (id:string) => request<import('../environment-types').EnvironmentJob>(`/environments/jobs/${encodeURIComponent(id)}`),
  collectEnvironment: (c:import('../environment-types').EnvironmentConfig) => request<{run_id:string}>('/environments/jobs',{method:'POST',body:JSON.stringify(c)}),
  stopEnvironment: (id:string) => request<{success:boolean}>(`/environments/jobs/${encodeURIComponent(id)}/stop`,{method:'POST'}),
  environmentPreview: async (id:string) => {
    const response=await fetch(`${await getBaseUrl()}/environments/jobs/${encodeURIComponent(id)}/preview`,{headers:await authHeaders()});
    if(!response.ok) throw new Error('Could not load environment frame');
    return response.blob();
  },
}
