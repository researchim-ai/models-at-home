import { useState, useRef, useEffect } from 'react'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { ImageIcon, Download, Send, Trash2, CheckCircle2, Loader2 } from 'lucide-react'
import { useModels } from '@/api/hooks'
import { api } from '@/api/client'
import { toast } from 'sonner'

export function VLMInferenceTab() {
  const { data: modelsData } = useModels()
  const [modelPath, setModelPath] = useState('')
  const [loaded, setLoaded] = useState(false)
  const [loading, setLoading] = useState(false)
  const [prompt, setPrompt] = useState('Describe this image.')
  const [imageData, setImageData] = useState<string | null>(null)
  const [response, setResponse] = useState('')
  const [generating, setGenerating] = useState(false)
  const [temperature, setTemperature] = useState(0.7)
  const [maxTokens, setMaxTokens] = useState(256)
  const fileInputRef = useRef<HTMLInputElement>(null)
  useEffect(() => {
    let active = true
    api.vlmStatus().then(status => {
      if (active && status.loaded) { setLoaded(true); setModelPath(status.model_path ?? '') }
    }).catch(() => {})
    return () => { active = false }
  }, [])

  const handleLoad = async () => {
    if (!modelPath) { toast.error('Select a model'); return }
    setLoading(true)
    try {
      await api.loadVLM(modelPath)
      setLoaded(true)
      toast.success(`Model loaded: ${modelPath}`)
    } catch (e) {
      toast.error(`Failed to load: ${e}`)
    } finally {
      setLoading(false)
    }
  }

  const handleUnload = async () => {
    try {
      await api.unloadVLM()
      setLoaded(false)
      toast.success('Model unloaded')
    } catch { /* ignore */ }
  }

  const handleImageUpload = (file: File) => {
    const reader = new FileReader()
    reader.onload = (e) => {
      const result = e.target?.result as string
      setImageData(result)
    }
    reader.readAsDataURL(file)
  }

  const handleGenerate = async () => {
    if (!imageData || !prompt) { toast.error('Image and prompt required'); return }
    setGenerating(true)
    setResponse('')
    try {
      const { text } = await api.generateVLM({
        prompt,
        image_base64: imageData,
        max_tokens: maxTokens,
        temperature,
      })
      setResponse(text)
    } catch (e) {
      toast.error(`Generation failed: ${e}`)
    } finally {
      setGenerating(false)
    }
  }

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle className="text-sm flex items-center gap-2">
            Model Loading
            {loaded && <CheckCircle2 className="h-4 w-4 text-green-500" />}
          </CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex gap-2">
            <div className="flex-1 space-y-1">
              <Select
                options={[
                  { value: '', label: '-- local model --' },
                  ...(modelsData?.models ?? []).map((m) => ({ value: m.path, label: m.name })),
                ]}
                value={modelPath}
                disabled={loaded || loading}
                onChange={(e) => setModelPath(e.target.value)}
              />
              <Input
                placeholder="or HF repo_id (e.g. Qwen/Qwen3.5-0.8B)"
                value={modelPath}
                disabled={loaded || loading}
                onChange={(e) => setModelPath(e.target.value)}
              />
            </div>
            {!loaded ? (
              <Button onClick={handleLoad} disabled={loading}>
                {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Download className="h-4 w-4" />}
                Load
              </Button>
            ) : (
              <Button variant="outline" onClick={handleUnload}>Unload</Button>
            )}
          </div>
        </CardContent>
      </Card>

      <div className="grid grid-cols-2 gap-4">
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Image</CardTitle>
          </CardHeader>
          <CardContent
            onDragOver={(e) => { e.preventDefault() }}
            onDrop={(e) => {
              e.preventDefault()
              const file = e.dataTransfer.files[0]
              if (file && file.type.startsWith('image/')) handleImageUpload(file)
            }}
          >
            {imageData ? (
              <div className="space-y-2">
                <img src={imageData} alt="Input" className="w-full rounded-lg max-h-96 object-contain bg-muted/30" />
                <Button variant="outline" size="sm" onClick={() => setImageData(null)}>
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear
                </Button>
              </div>
            ) : (
              <div
                onClick={() => fileInputRef.current?.click()}
                className="flex flex-col items-center justify-center h-64 border-2 border-dashed border-border rounded-lg cursor-pointer hover:bg-accent/20 transition-colors"
              >
                <ImageIcon className="h-12 w-12 text-muted-foreground/40 mb-2" />
                <p className="text-sm text-muted-foreground">Click or drag to upload image</p>
              </div>
            )}
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0]
                if (file) handleImageUpload(file)
              }}
            />
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Prompt & Settings</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            <div className="space-y-1">
              <Label className="text-xs">Prompt</Label>
              <textarea
                value={prompt}
                onChange={(e) => setPrompt(e.target.value)}
                rows={4}
                className="w-full rounded-md border border-border bg-transparent px-3 py-2 text-sm resize-none focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
              />
            </div>
            <Slider
              label="Temperature"
              value={temperature}
              onValueChange={setTemperature}
              min={0} max={2} step={0.1}
            />
            <Slider
              label="Max tokens"
              value={maxTokens}
              onValueChange={setMaxTokens}
              min={16} max={2048} step={16}
            />
            <Button
              onClick={handleGenerate}
              disabled={!loaded || !imageData || generating}
              className="w-full"
            >
              {generating ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              Generate
            </Button>
          </CardContent>
        </Card>
      </div>

      {(response || generating) && (
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">Response</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="rounded-lg bg-muted/30 p-4 text-sm whitespace-pre-wrap">
              {generating && !response ? (
                <span className="text-muted-foreground italic">Generating...</span>
              ) : (
                response
              )}
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
