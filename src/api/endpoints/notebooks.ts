import { request } from '../transport'

export const notebooksApi = {
  notebookLibrary: (lang: string) => request<{ notebooks: import('@/api/notebook-types').Lesson[]; runtime: { available: boolean; python: string; executable: string; install: string } }>(`/notebooks/library?lang=${encodeURIComponent(lang)}`),
  validateNotebook: (notebook: import('@/api/notebook-types').Notebook) => request<{ valid: boolean }>('/notebooks/validate', { method: 'POST', body: JSON.stringify({ notebook }) }),
  notebookDocument: (path: string) => request<{ notebook: import('@/api/notebook-types').Notebook; revision: string }>(`/notebooks/document?path=${encodeURIComponent(path)}`),
  saveNotebook: (path: string, notebook: import('@/api/notebook-types').Notebook, revision: string | null) => request<{ revision: string; path: string }>('/notebooks/document', { method: 'PUT', body: JSON.stringify({ path, notebook, revision }) }),
  startNotebook: (path: string) => request<import('@/api/notebook-types').NotebookSession>('/notebooks/sessions', { method: 'POST', body: JSON.stringify({ path }) }),
  notebookSession: (id: string) => request<import('@/api/notebook-types').NotebookSession>(`/notebooks/sessions/${encodeURIComponent(id)}`),
  executeNotebook: (id: string, code: string, cell_id: string) => request<import('@/api/notebook-types').NotebookSession>(`/notebooks/sessions/${encodeURIComponent(id)}/execute`, { method: 'POST', body: JSON.stringify({ code, cell_id }) }),
  interruptNotebook: (id: string) => request<import('@/api/notebook-types').NotebookSession>(`/notebooks/sessions/${encodeURIComponent(id)}/interrupt`, { method: 'POST' }),
  closeNotebook: (id: string) => request<{ success: boolean }>(`/notebooks/sessions/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  listNotebooks: () =>
    request<{ notebooks: Array<{ name: string; path: string; size_bytes: number; modified_at: string }> }>('/notebooks/list'),
  notebookTemplates: () =>
    request<{ templates: Array<{ name: string; description: string; file: string }> }>('/notebooks/templates'),
  jupyterStatus: (url: string) =>
    request<{ running: boolean; url: string }>(`/notebooks/jupyter-status?url=${encodeURIComponent(url)}`),
  startJupyter: () =>
    request<{ running: boolean; url: string; token: string; root_dir: string }>('/notebooks/jupyter-start', { method: 'POST' }),
  stopJupyter: () =>
    request<{ success: boolean }>('/notebooks/jupyter-stop', { method: 'POST' }),
}
