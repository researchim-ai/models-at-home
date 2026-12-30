import { ModelDownload } from '@/components/models/ModelDownload'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Trash2, HardDrive, MessageSquare, Boxes } from 'lucide-react'
import { useTrainingStore } from '@/stores/trainingStore'
import { useModels, useTrainedModels, useDeleteLocalModel } from '@/api/hooks'
import { formatBytes } from '@/lib/utils'
import { toast } from 'sonner'
import { isDiffusionModel } from './modelKind'

const MODEL_PRESETS: { label: string; repo: string; save: string }[] = [
  { label: 'SmolLM2-135M', repo: 'HuggingFaceTB/SmolLM2-135M', save: 'SmolLM2-135M' },
  { label: 'SmolLM2-360M', repo: 'HuggingFaceTB/SmolLM2-360M', save: 'SmolLM2-360M' },
  { label: 'SmolLM2-1.7B', repo: 'HuggingFaceTB/SmolLM2-1.7B', save: 'SmolLM2-1.7B' },
  { label: 'Qwen2.5-0.5B', repo: 'Qwen/Qwen2.5-0.5B', save: 'Qwen2.5-0.5B' },
  { label: 'Qwen2.5-1.5B', repo: 'Qwen/Qwen2.5-1.5B', save: 'Qwen2.5-1.5B' },
  { label: 'TinyLlama-1.1B', repo: 'TinyLlama/TinyLlama-1.1B-Chat-v1.0', save: 'TinyLlama-1.1B' },
  { label: 'Pythia-160M', repo: 'EleutherAI/pythia-160m', save: 'pythia-160m' },
  { label: 'GPT-2', repo: 'openai-community/gpt2', save: 'gpt2' },
  { label: 'ruGPT3-Small', repo: 'ai-forever/rugpt3small_based_on_gpt2', save: 'rugpt3small' },
]

export function ModelsTab({ onNavigate, onBase }: { onNavigate: (tab: string) => void; onBase?: (path:string)=>void }) {
  const { t } = useTranslation()
  const { data: localModels, isLoading: loadingLocal, refetch: refreshModels } = useModels()
  const { data: trainedModels, isLoading: loadingTrained } = useTrainedModels()
  const deleteMutation = useDeleteLocalModel()
  const { updateConfig, setSelectedChatModel } = useTrainingStore()
  const [repoId, setRepoId] = useState('')
  const [autoDownload,setAutoDownload]=useState(false)
  const [downloadedPath,setDownloadedPath]=useState('')
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)

  const useAsBase = (m: any) => {
    if (onBase) onBase(m.path)
    else updateConfig({ base_model_path: m.path, model_path: m.path, model_type: 'hf' })
    toast.success(t('models.used_as_base'))
    onNavigate('launch')
  }

  const renderModelList = (
    models: any[] | undefined,
    loading: boolean,
    title: string,
    opts: { deletable?: boolean; chatable?: boolean },
  ) => (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm">{title}</CardTitle>
      </CardHeader>
      <CardContent>
        {loading ? (
          <div className="text-sm text-muted-foreground">{t('common.loading')}</div>
        ) : (
          <div className="space-y-2">
            {(models ?? []).map((m: any) => (
              <div key={m.path} className="flex items-center justify-between rounded-lg bg-muted/50 p-3">
                <div className="flex items-center gap-3 min-w-0">
                  <HardDrive className="h-4 w-4 text-muted-foreground shrink-0" />
                  <span className="text-sm font-medium truncate">{m.name}</span>
                  {m.architecture && <Badge variant="outline" className="text-[10px]">{m.architecture}</Badge>}
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="text-xs text-muted-foreground">{formatBytes(m.size_bytes)}</span>
                  {isDiffusionModel(m) ? <a href="#/diffusion" className="text-xs text-primary underline underline-offset-4">Diffusion Studio →</a> : <Button variant="outline" size="sm" onClick={() => useAsBase(m)} title={t('models.use_as_base')}>
                    <Boxes className="h-3.5 w-3.5" />
                    {t('models.use')}
                  </Button>}
                  {opts.chatable && !isDiffusionModel(m) && (
                    <Button variant="ghost" size="icon" onClick={() => { setSelectedChatModel(m.path); onNavigate('chat') }} title={t('tabs.chat')}>
                      <MessageSquare className="h-3.5 w-3.5" />
                    </Button>
                  )}
                  {opts.deletable && !m.cache_managed && (
                    confirmDelete === m.name ? (
                      <div className="flex items-center gap-1">
                        <Button variant="destructive" size="sm" onClick={() => { deleteMutation.mutate(m.name); setConfirmDelete(null) }}>
                          {t('common.yes')}
                        </Button>
                        <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(null)}>{t('common.no')}</Button>
                      </div>
                    ) : (
                      <Button variant="ghost" size="icon" onClick={() => setConfirmDelete(m.name)}>
                        <Trash2 className="h-3.5 w-3.5" />
                      </Button>
                    )
                  )}
                </div>
              </div>
            ))}
            {(models ?? []).length === 0 && (
              <div className="text-sm text-muted-foreground text-center py-4">
                {t('models.empty')}
              </div>
            )}
          </div>
        )}
      </CardContent>
    </Card>
  )

  return (
    <div className="space-y-6">
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">{t('models.download_hf')}</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-1.5">
            {MODEL_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => { setRepoId(p.repo); setAutoDownload(true);setDownloadedPath('') }}
                className="rounded-md border border-border bg-muted/40 px-2.5 py-1 text-xs hover:bg-muted transition-colors"
              >
                {p.label}
              </button>
            ))}
          </div>
          <div className="flex gap-3">
            <Input
              placeholder="e.g. Qwen/Qwen2.5-0.5B"
              value={repoId}
              onChange={(e) => {setRepoId(e.target.value);setAutoDownload(false);setDownloadedPath('')}} onBlur={()=>setAutoDownload(true)}
              className="flex-1"
            />
          </div>
          <ModelDownload repoId={repoId} auto={autoDownload} onReady={path=>{setDownloadedPath(path);void refreshModels()}}/>
          {downloadedPath&&<Button onClick={()=>useAsBase({path:downloadedPath})}>{t('models.use_as_base')}</Button>}
        </CardContent>
      </Card>

      {renderModelList(localModels?.models, loadingLocal, t('models.local_models'), { deletable: true })}
      {renderModelList(trainedModels?.models, loadingTrained, t('models.trained_models'), { chatable: true })}
    </div>
  )
}
