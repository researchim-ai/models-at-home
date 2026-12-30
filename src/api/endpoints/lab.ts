import { request, authHeaders, getBaseUrl } from '../transport'

export const labApi = {
  labInventory: () => request<import('../lab-types').LabInventory>('/lab/inventory'),
  labExperiment: (id:string) => request<Record<string,unknown>>('/lab/experiments/'+encodeURIComponent(id)),
  labTags: (id:string,tags:string[]) => request('/lab/experiments/'+encodeURIComponent(id)+'/tags',{method:'PUT',body:JSON.stringify({tags})}),
  labStart: (kind:'evaluation'|'interpretability'|'data/audit'|'data/versions'|'data/mix',config:Record<string,unknown>) => request<{run_id:string}>('/lab/'+kind,{method:'POST',body:JSON.stringify(config)}),
  labJob: (id:string) => request<import('../lab-types').LabJob>('/lab/jobs/'+encodeURIComponent(id)),
  labStop: (id:string) => request('/lab/jobs/'+encodeURIComponent(id)+'/stop',{method:'POST'}),
  labTrash: () => request<{entries:import('../lab-types').ModelTrash[]}>('/lab/models/trash'),
  labTrashModel: (id:string) => request('/lab/models/'+encodeURIComponent(id)+'/trash',{method:'POST'}),
  labRestoreModel: (id:string) => request('/lab/models/trash/'+encodeURIComponent(id)+'/restore',{method:'POST'}),
  labPurgeModel: (id:string,confirmation:string) => request('/lab/models/trash/'+encodeURIComponent(id)+'/purge',{method:'POST',body:JSON.stringify({confirmation})}),
  labExport: (id:string) => request<{run_id:string}>('/lab/models/'+encodeURIComponent(id)+'/export',{method:'POST'}),
  labQueueTemplate: (id:string) => request<{kind:string;payload:Record<string,unknown>;resource:'cpu'|'cuda'}>('/lab/queue/template/'+encodeURIComponent(id)),
  agentPipeline: (config:object) => request<{pipeline_id:string;jobs:string[]}>('/lab/agent-pipeline',{method:'POST',body:JSON.stringify(config)}),
  labSeries: (config:object) => request<import('../lab-types').SeriesPlan>('/lab/series',{method:'POST',body:JSON.stringify(config)}),
  labSeriesReport: (id:string) => request<import('../lab-types').SeriesReport>('/lab/series/'+encodeURIComponent(id)),
  labQueue: () => request<import('../lab-types').LabQueue>('/lab/queue'),
  labEnqueue: (config:Record<string,unknown>) => request('/lab/queue',{method:'POST',body:JSON.stringify(config)}),
  labQueueControl: (enabled:boolean) => request('/lab/queue',{method:'PUT',body:JSON.stringify({enabled})}),
  labQueueAction: (id:string,operation:string,priority=0) => request('/lab/queue/'+encodeURIComponent(id),{method:'POST',body:JSON.stringify({operation,priority})}),
  labImage: async(id:string,index:number,side:'prediction'|'reference') => {
    const res=await fetch((await getBaseUrl())+'/lab/jobs/'+encodeURIComponent(id)+'/images/'+index+'/'+side,{headers:await authHeaders()});if(!res.ok)throw new Error(await res.text());return res.blob()
  },
  labSaveArchive: async(id:string) => {
    if(window.electronAPI){if(!window.electronAPI.lab)throw new Error('Restart the updated Studio to enable streamed archive saving');return window.electronAPI.lab.saveArchive(id)}
    const link=document.createElement('a');link.href=(await getBaseUrl())+'/lab/jobs/'+encodeURIComponent(id)+'/download?artifact=archive';link.download=id+'.zip';link.click();return {canceled:false}
  },
  labDownload: async (id:string,artifact:'result'|'records'|'archive'|'report'|'traces') => {
    const path=artifact==='report'?'/lab/experiments/'+encodeURIComponent(id)+'/report':'/lab/jobs/'+encodeURIComponent(id)+'/download?artifact='+artifact
    const res=await fetch((await getBaseUrl())+path,{headers:await authHeaders()})
    if(!res.ok)throw new Error(await res.text())
    return res.blob()
  },
}
