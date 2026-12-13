import { request } from '../transport'

export const studyApi = {
  studyIndex: (lang: string) =>
    request<{ documents: Array<{ name: string; path: string; source: 'local' | 'github' }> }>(`/study/index?lang=${lang}`),
  studyDocument: (p: string) =>
    request<{ content: string }>(`/study/document?path=${encodeURIComponent(p)}`),
}
