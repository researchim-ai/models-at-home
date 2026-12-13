import { request, authHeaders, getBaseUrl } from '../transport'

export const diffusionApi = {
  diffusionCatalog: () => request<{models: import('../diffusion-types').DiffusionModel[]}>('/diffusion/catalog'),
  diffusionPreflight: (config: import('../diffusion-types').DiffusionConfig) => request<import('../diffusion-types').DiffusionPreflight>('/diffusion/preflight', {method:'POST',body:JSON.stringify(config)}),
  startDiffusion: (config: import('../diffusion-types').DiffusionConfig) => request<{run_id:string}>('/diffusion/jobs', {method:'POST',body:JSON.stringify(config)}),
  diffusionJobs: () => request<{runs: import('../diffusion-types').DiffusionJob[]}>('/diffusion/jobs'),
  diffusionJob: (id:string) => request<import('../diffusion-types').DiffusionJob>(`/diffusion/jobs/${encodeURIComponent(id)}`),
  stopDiffusion: (id:string) => request<{success:boolean}>(`/diffusion/jobs/${encodeURIComponent(id)}/stop`, {method:'POST'}),
  diffusionExamples: () => request<{image_dataset:string;text_dataset:string;image_validation?:string;text_validation?:string}>('/diffusion/examples', {method:'POST'}),
  diffusionImage: async (id:string) => {
    const response=await fetch(`${await getBaseUrl()}/diffusion/jobs/${encodeURIComponent(id)}/image`,{headers:await authHeaders()});
    if(!response.ok) throw new Error('Could not load generated image');
    return response.blob();
  },
}
