export async function resolvePort(): Promise<number> {
  return window.electronAPI ? window.electronAPI.backend.port() : 8000
}

export async function getBaseUrl(): Promise<string> {
  if (window.electronAPI) {
    const port = await resolvePort()
    return `http://127.0.0.1:${port}/api`
  }
  return '/api'
}


export async function authHeaders(): Promise<Record<string, string>> {
  const token = await window.electronAPI?.backend.token?.()
  return token ? { 'X-Studio-Token': token } : {}
}

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
    this.name = 'ApiError'
  }
}

export async function request<T>(path: string, options?: RequestInit): Promise<T> {
  const BASE_URL = await getBaseUrl()
  const res = await fetch(`${BASE_URL}${path}`, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...await authHeaders(), ...options?.headers },
  })

  if (!res.ok) {
    let message = await res.text().catch(() => 'Unknown error')
    try {
      const detail = JSON.parse(message).detail
      message = typeof detail === 'string' ? detail : JSON.stringify(detail ?? message)
    } catch { /* plain text error */ }
    throw new ApiError(res.status, message)
  }

  return res.json()
}

export async function datasetFile(path:string):Promise<Blob>{
  const response=await fetch(`${await getBaseUrl()}${path}`,{headers:await authHeaders()})
  if(!response.ok)throw new ApiError(response.status,await response.text())
  return response.blob()
}
