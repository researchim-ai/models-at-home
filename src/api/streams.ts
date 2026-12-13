import { authHeaders, getBaseUrl, resolvePort } from './transport'
import { consumeSSE } from './sse'

export function createMetricsWebSocket(
  runId: string,
  onMessage: (data: import('./types').MetricsSnapshot) => void,
  onError?: (err: Event) => void,
): Promise<WebSocket> {
  return resolvePort().then(async (port) => {
    const wsUrl = window.electronAPI
      ? `ws://127.0.0.1:${port}/ws/metrics/${runId}`
      : `${window.location.protocol === 'https:' ? 'wss:' : 'ws:'}//${window.location.host}/ws/metrics/${runId}`
    const token = await window.electronAPI?.backend.token?.()
    const ws = token ? new WebSocket(wsUrl, [`mah.${token}`]) : new WebSocket(wsUrl)

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data)
        onMessage(data)
      } catch { /* ignore malformed */ }
    }

    ws.onerror = (err) => onError?.(err)
    return ws
  })
}

function startStream(
  path: string,
  body: unknown,
  onEvent: (event: Record<string, unknown>) => void,
  onDone: () => void,
  onError?: (err: Error) => void,
): AbortController {
  const controller = new AbortController()
  void (async () => {
    try {
      const base = await getBaseUrl()
      const response = await fetch(`${base}${path}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json', ...await authHeaders() },
        body: JSON.stringify(body), signal: controller.signal,
      })
      if (!response.ok) throw new Error(await response.text())
      await consumeSSE(response, onEvent, controller.signal)
    } catch (err) {
      if (!controller.signal.aborted) onError?.(err instanceof Error ? err : new Error(String(err)))
    } finally {
      onDone()
    }
  })()
  return controller
}

export function createChatStream(
  request: import('./types').ChatRequest,
  onChunk: (text: string) => void,
  onDone: () => void,
  onError?: (err: Error) => void,
): AbortController {
  return startStream('/chat/generate', request, (event) => {
    if (typeof event.error === 'string') throw new Error(event.error)
    if (typeof event.text === 'string') onChunk(event.text)
  }, onDone, onError)
}

export function createAgentChatStream(
  sessionId: string,
  message: string,
  onChunk: (text: string) => void,
  onToolCall: (tool: string, args: Record<string, unknown>) => void,
  onDone: () => void,
  onError?: (err: Error) => void,
): AbortController {
  return startStream('/agent/chat', {session_id: sessionId, message}, (event) => {
    if (event.type === 'error') throw new Error(String(event.content ?? 'Agent error'))
    if (event.type === 'text') onChunk(String(event.content ?? ''))
    if (event.type === 'tool_call') onToolCall(String(event.tool ?? ''), (event.args ?? {}) as Record<string, unknown>)
  }, onDone, onError)
}
