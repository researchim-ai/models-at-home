import { useEffect, useRef, useState } from 'react'
import { Loader2, Upload } from 'lucide-react'
import { api } from '@/api/client'
import type { VLAPrediction } from '@/api/types'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'

export function ActionPreview({ initialPath, gpuId, stateDim }: { initialPath: string; gpuId: number; stateDim: number }) {
  const uploadVersion = useRef(0)
  const [path, setPath] = useState(initialPath)
  const [instruction, setInstruction] = useState('move to target')
  const [state, setState] = useState(() => JSON.stringify(Array(stateDim).fill(0)))
  const [image, setImage] = useState('')
  const [result, setResult] = useState<VLAPrediction | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  useEffect(() => { if (initialPath) setPath(initialPath) }, [initialPath])
  async function predict() {
    setBusy(true); setError(null); setResult(null)
    try {
      const values: unknown = JSON.parse(state)
      if (!Array.isArray(values) || values.some(value => typeof value !== 'number' || !Number.isFinite(value))) throw new Error('State должен быть JSON-массивом чисел')
      setResult(await api.predictVLA({ model_path: path, instruction, state: values, image_base64: image, gpu_ids: [gpuId] }))
    } catch (value) { setError(value instanceof Error ? value.message : String(value)) } finally { setBusy(false) }
  }
  return <Card><CardHeader><CardTitle>Action preview</CardTitle><CardDescription>Предсказание action chunk из экспорта. Здесь возвращаются данные для проверки политики.</CardDescription></CardHeader><CardContent className="space-y-3">
    <Label htmlFor="vla-policy">Policy export</Label><Input id="vla-policy" placeholder="out/vla_.../final_model" disabled={busy} value={path} onChange={event => { setPath(event.target.value); setResult(null) }} />
    <Label htmlFor="vla-instruction">Инструкция</Label><Input id="vla-instruction" disabled={busy} value={instruction} onChange={event => { setInstruction(event.target.value); setResult(null) }} />
    <Label htmlFor="vla-state">State JSON</Label><Input id="vla-state" disabled={busy} value={state} onChange={event => { setState(event.target.value); setResult(null) }} />
    <Label htmlFor="vla-image" className="flex items-center gap-2"><Upload className="h-4 w-4" />Изображение / скриншот</Label>
    <Input id="vla-image" disabled={busy} type="file" accept="image/*" onChange={event => {
      const file = event.target.files?.[0]
      if (!file) return
      const requestVersion = ++uploadVersion.current
      if (file.size > 14_000_000) { setError('Изображение превышает 14 MB'); setImage(''); return }
      const reader = new FileReader()
      reader.onload = () => { if (requestVersion === uploadVersion.current) { setImage(String(reader.result)); setResult(null) } }
      reader.onerror = () => { if (requestVersion === uploadVersion.current) setError('Не удалось прочитать изображение') }
      reader.readAsDataURL(file)
    }} />
    {image && <img src={image} alt="Action observation" className="max-h-56 rounded object-contain" />}
    <Button onClick={predict} disabled={busy || !path || !image || !instruction.trim()}>{busy && <Loader2 className="h-4 w-4 animate-spin" />}Предсказать действия</Button>
    {result && <div><p className="text-xs text-muted-foreground">{result.action_type} · Horizon {result.action_horizon} · {result.action_names?.join(', ')}</p><pre className="max-h-96 overflow-auto rounded bg-muted p-3 text-xs">{JSON.stringify(result.actions, null, 2)}</pre>{result.discrete_labels && <p className="text-xs text-muted-foreground">{JSON.stringify(result.discrete_labels)}</p>}</div>}
    {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
  </CardContent></Card>
}
