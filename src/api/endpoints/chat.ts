import { request } from '../transport'

export const chatApi = {
  loadChatModel: (modelPath: string, backend: string) =>
    request<{ success: boolean }>('/chat/load', {
      method: 'POST',
      body: JSON.stringify({ model_path: modelPath, backend }),
    }),
  unloadChatModel: () => request<{ success: boolean }>('/chat/unload', { method: 'POST' }),
  chatBackends: () => request<{ backends: Array<'transformers' | 'vllm' | 'llama.cpp'> }>('/chat/backends'),
}
