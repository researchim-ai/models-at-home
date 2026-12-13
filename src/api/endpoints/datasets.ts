import { request } from '../transport'

export const datasetsApi = {
  listDatasets: () => request<{ datasets: import('../types').DatasetInfo[] }>('/datasets/local'),
  downloadDataset: (data: import('../types').HFDatasetDownloadRequest) =>
    request<{ success: boolean }>('/datasets/download', {
      method: 'POST',
      body: JSON.stringify(data),
    }),
  previewDataset: (name: string) =>
    request<{ rows: Record<string, unknown>[] }>(`/datasets/preview/${encodeURIComponent(name)}`),
  deleteDataset: (name: string) =>
    request<{ success: boolean }>(`/datasets/${encodeURIComponent(name)}`, { method: 'DELETE' }),
}
