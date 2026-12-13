import { useState, useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Gauge, RotateCw } from 'lucide-react'
import { api } from '@/api/client'
import { useTrainingStore } from '@/stores/trainingStore'
import { useModels, useTrainedModels } from '@/api/hooks'
import { toast } from 'sonner'
import { isDiffusionModel } from './modelKind'

const SYSTEM_PROMPT_PRESETS: Record<string, string> = {
  'chat.sys_none': '',
  'chat.sys_assistant': 'You are a helpful assistant.',
  'chat.sys_reasoning': 'You are a helpful assistant. Think step by step before answering.',
  'chat.sys_coder': 'You are an expert programmer. Provide clean, correct, well-explained code.',
  'chat.sys_translator': 'You are a professional translator. Translate accurately and naturally.',
}

export function ChatTab() {
  const { t } = useTranslation()
  const { selectedChatModel } = useTrainingStore()
  const streamRef = useRef<AbortController | null>(null)
  useEffect(() => () => streamRef.current?.abort(), [])
  const [messages, setMessages] = useState<{ role: string; content: string }[]>([])
  const [input, setInput] = useState('')
  const [modelPath, setModelPath] = useState('')
  const [backend, setBackend] = useState('transformers')
  const [isGenerating, setIsGenerating] = useState(false)
  const [availableBackends, setAvailableBackends] = useState<Array<'transformers' | 'vllm' | 'llama.cpp'>>(['transformers'])
  const [showParams, setShowParams] = useState(false)
  const [maxTokens, setMaxTokens] = useState(512)
  const [temperature, setTemperature] = useState(0.7)
  const [topP, setTopP] = useState(1.0)
  const [topK, setTopK] = useState(0)
  const [systemPreset, setSystemPreset] = useState('chat.sys_none')
  const [systemPrompt, setSystemPrompt] = useState('')
  const { data: trainedModels } = useTrainedModels()
  const { data: localModels } = useModels()

  const allModels = [
    ...(trainedModels?.models ?? []),
    ...(localModels?.models ?? []),
  ].filter(model=>!isDiffusionModel(model))

  useEffect(() => {
    api.chatBackends()
      .then((r) => setAvailableBackends(r.backends.length ? r.backends : ['transformers']))
      .catch(() => setAvailableBackends(['transformers']))
  }, [])

  useEffect(() => {
    if (selectedChatModel) setModelPath(selectedChatModel)
  }, [selectedChatModel])

  const handleSend = async () => {
    if (!input.trim() || !modelPath || isGenerating) return
    const userMsg = { role: 'user', content: input }
    const history = [...messages, userMsg]
    setMessages((prev) => [...prev, userMsg])
    setInput('')
    setIsGenerating(true)

    let assistantContent = ''
    setMessages((prev) => [...prev, { role: 'assistant', content: '' }])

    const outgoing = systemPrompt
      ? [{ role: 'system', content: systemPrompt }, ...history]
      : history

    const { createChatStream } = await import('@/api/client')
    streamRef.current = createChatStream(
      {
        messages: outgoing as any,
        model_path: modelPath,
        backend: backend as any,
        temperature,
        top_p: topP,
        top_k: topK,
        max_tokens: maxTokens,
        stream: true,
      },
      (text) => {
        assistantContent += text
        setMessages((prev) => {
          const copy = [...prev]
          copy[copy.length - 1] = { role: 'assistant', content: assistantContent }
          return copy
        })
      },
      () => setIsGenerating(false),
      (err) => { setIsGenerating(false); toast.error(err.message) },
    )
  }

  return (
    <div className="flex flex-col h-[calc(100vh-200px)]">
      <div className="flex gap-3 mb-3">
        <Select
          options={allModels.map((m) => ({ value: m.path, label: m.name }))}
          value={modelPath}
          onChange={(e) => setModelPath(e.target.value)}
          placeholder={t('chat.model_select')}
          className="flex-1"
        />
        <Select
          options={availableBackends.map((b) => ({
            value: b,
            label: b === 'vllm' ? 'vLLM' : b === 'llama.cpp' ? 'llama.cpp' : 'Transformers',
          }))}
          value={backend}
          onChange={(e) => setBackend(e.target.value)}
          className="w-40"
        />
        <Button variant="outline" size="icon" onClick={() => setShowParams((s) => !s)} title={t('chat.gen_params')}>
          <Gauge className="h-4 w-4" />
        </Button>
        <Button variant="ghost" size="icon" onClick={() => setMessages([])} title={t('chat.clear')}>
          <RotateCw className="h-4 w-4" />
        </Button>
      </div>

      {showParams && (
        <Card className="mb-3">
          <CardContent className="p-4 space-y-3">
            <div className="grid grid-cols-2 gap-4">
              <Slider label={t('chat.max_tokens')} value={maxTokens} onValueChange={setMaxTokens} min={16} max={4096} step={16} />
              <Slider label={t('chat.temperature')} value={temperature} onValueChange={setTemperature} min={0} max={2} step={0.05} formatValue={(v) => v.toFixed(2)} />
              <Slider label={t('chat.top_p')} value={topP} onValueChange={setTopP} min={0.1} max={1} step={0.05} formatValue={(v) => v.toFixed(2)} />
              <Slider label={t('chat.top_k')} value={topK} onValueChange={setTopK} min={0} max={100} step={1} />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">{t('chat.system_prompt')}</Label>
              <Select
                options={Object.keys(SYSTEM_PROMPT_PRESETS).map((k) => ({ value: k, label: t(k) }))}
                value={systemPreset}
                onChange={(e) => {
                  const k = e.target.value
                  setSystemPreset(k)
                  setSystemPrompt(SYSTEM_PROMPT_PRESETS[k] ?? '')
                }}
              />
              <textarea
                value={systemPrompt}
                onChange={(e) => setSystemPrompt(e.target.value)}
                rows={2}
                placeholder={t('chat.system_placeholder')}
                className="w-full rounded-md border border-border bg-transparent px-3 py-2 text-xs resize-y focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />
            </div>
          </CardContent>
        </Card>
      )}

      <ScrollArea className="flex-1 space-y-3 pr-2">
        {messages.map((msg, i) => (
          <div
            key={i}
            className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'} mb-3`}
          >
            <div
              className={`max-w-[70%] rounded-2xl px-4 py-2.5 text-sm whitespace-pre-wrap ${
                msg.role === 'user'
                  ? 'bg-primary text-primary-foreground'
                  : 'bg-muted'
              }`}
            >
              {msg.content || (isGenerating && i === messages.length - 1 ? t('chat.thinking') : '')}
            </div>
          </div>
        ))}
      </ScrollArea>

      <div className="mt-4 flex gap-2">
        <Input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && !e.shiftKey && handleSend()}
          placeholder={t('chat.message_placeholder')}
          disabled={isGenerating}
        />
        <Button onClick={handleSend} disabled={isGenerating || !modelPath}>
          {t('button.send')}
        </Button>
      </div>
    </div>
  )
}
