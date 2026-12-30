import { OnlineEnvironment } from './OnlineEnvironment'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Trash2, Download, RefreshCw, Database, Eye, MessageSquare } from 'lucide-react'
import { api } from '@/api/client'
import { useTrainingStore } from '@/stores/trainingStore'
import { useDatasets, useDownloadDataset, useDeleteDataset, useDatasetPreview } from '@/api/hooks'
import { formatBytes } from '@/lib/utils'
import { toast } from 'sonner'
import { type DatasetPreset, DATASET_PRESETS } from './datasets'

export function DataTab() {
  const { t } = useTranslation()
  const { data: datasets, isLoading } = useDatasets()
  const downloadMutation = useDownloadDataset()
  const deleteMutation = useDeleteDataset()
  const { config, updateConfig } = useTrainingStore()
  const stage = config.stage ?? 'pretrain'
  const presets = DATASET_PRESETS[stage] ?? DATASET_PRESETS.pretrain

  const [repoId, setRepoId] = useState('')
  const [subset, setSubset] = useState('')
  const [split, setSplit] = useState('train')
  const [saveAs, setSaveAs] = useState('')
  const [limitEnabled, setLimitEnabled] = useState(true)
  const [limit, setLimit] = useState(100000)
  const [previewName, setPreviewName] = useState<string | null>(null)
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null)
  const { data: preview } = useDatasetPreview(previewName)

  const applyPreset = (p: DatasetPreset) => {
    setRepoId(p.repo)
    setSubset(p.subset ?? '')
    setSplit(p.split ?? 'train')
    const base = p.repo.split('/').pop()!
    setSaveAs(p.subset ? `${base}-${p.subset}` : base)
  }

  const handleDownload = () => {
    if (!repoId) return
    downloadMutation.mutate(
      {
        repo_id: repoId,
        subset: subset || undefined,
        split: split || 'train',
        save_as: saveAs || repoId.split('/').pop()!,
        limit: limitEnabled ? limit : undefined,
      },
      {
        onSuccess: () => toast.success(t('success.downloaded')),
        onError: () => toast.error(t('error.generic')),
      },
    )
  }

  return (
    <div className="space-y-6">
      {stage==='grpo'&&['grpo','ngu'].includes(config.grpo_algorithm??'grpo')&&(config.parallel_mode??'single')==='single'&&
        !(config.mixed_precision==='fp16'&&config.fp16_pure)&&<OnlineEnvironment/>}
      <Card>
        <CardHeader>
          <CardTitle className="text-sm">{t('data.download_hf')}</CardTitle>
          <CardDescription>{t('data.presets_for')} {t(`stage.${stage}`)}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="flex flex-wrap gap-1.5">
            {presets.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => applyPreset(p)}
                className="rounded-md border border-border bg-muted/40 px-2.5 py-1 text-xs hover:bg-muted transition-colors"
              >
                {p.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-2 gap-3">
            <div className="space-y-1">
              <Label className="text-xs">{t('data.repo_id')}</Label>
              <Input placeholder="e.g. HuggingFaceFW/fineweb-2" value={repoId} onChange={(e) => setRepoId(e.target.value)} />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">{t('data.save_as')}</Label>
              <Input placeholder="my-dataset" value={saveAs} onChange={(e) => setSaveAs(e.target.value)} />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">{t('data.subset')}</Label>
              <Input placeholder={t('data.subset_ph')} value={subset} onChange={(e) => setSubset(e.target.value)} />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">{t('data.split')}</Label>
              <Input placeholder="train" value={split} onChange={(e) => setSplit(e.target.value)} />
            </div>
          </div>

          <div className="flex items-end gap-3">
            <label className="flex items-center gap-2 text-sm">
              <input type="checkbox" checked={limitEnabled} onChange={(e) => setLimitEnabled(e.target.checked)} className="rounded" />
              {t('data.limit_rows')}
            </label>
            <Input
              type="number"
              value={limit}
              onChange={(e) => setLimit(parseInt(e.target.value) || 0)}
              disabled={!limitEnabled}
              className="w-40"
            />
            <div className="flex-1" />
            <Button onClick={handleDownload} disabled={downloadMutation.isPending || !repoId}>
              <Download className="h-4 w-4" />
              {downloadMutation.isPending ? t('common.loading') : t('button.download')}
            </Button>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle className="text-sm">{t('data.local_datasets')}</CardTitle>
        </CardHeader>
        <CardContent>
          {isLoading ? (
            <div className="text-sm text-muted-foreground">{t('common.loading')}</div>
          ) : (datasets?.datasets ?? []).length === 0 ? (
            <div className="text-sm text-muted-foreground text-center py-4">{t('data.empty')}</div>
          ) : (
            <div className="space-y-2">
              {(datasets?.datasets ?? []).map((ds) => {
                const active = config.dataset_path === ds.path
                return (
                  <div
                    key={ds.name}
                    className={`flex items-center justify-between rounded-lg p-3 transition-colors cursor-pointer ${active ? 'bg-primary/10 border border-primary/40' : 'bg-muted/50 hover:bg-muted'}`}
                    onClick={() => { updateConfig({ dataset_path: ds.path, ...(config.stage==='grpo'?{grpo_dataset_path:ds.path}:{}) }); toast.success(t('data.selected')) }}
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <Database className="h-4 w-4 text-muted-foreground shrink-0" />
                      <span className="text-sm font-medium truncate">{ds.name}</span>
                      <Badge variant="outline" className="text-[10px]">{ds.format}</Badge>
                      {active && <Badge variant="success" className="text-[10px]">{t('data.selected_badge')}</Badge>}
                    </div>
                    <div className="flex items-center gap-3 shrink-0">
                      <span className="text-xs text-muted-foreground">{formatBytes(ds.size_bytes)}</span>
                      <Button variant="ghost" size="icon" onClick={(e) => { e.stopPropagation(); setPreviewName(ds.name) }}>
                        <Eye className="h-3.5 w-3.5" />
                      </Button>
                      {confirmDelete === ds.name ? (
                        <div className="flex items-center gap-1" onClick={(e) => e.stopPropagation()}>
                          <Button variant="destructive" size="sm" onClick={() => { deleteMutation.mutate(ds.name); setConfirmDelete(null) }}>
                            {t('common.yes')}
                          </Button>
                          <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(null)}>{t('common.no')}</Button>
                        </div>
                      ) : (
                        <Button variant="ghost" size="icon" onClick={(e) => { e.stopPropagation(); setConfirmDelete(ds.name) }}>
                          <Trash2 className="h-3.5 w-3.5" />
                        </Button>
                      )}
                    </div>
                  </div>
                )
              })}
            </div>
          )}
        </CardContent>
      </Card>

      {preview && previewName && (
        <Card>
          <CardHeader>
            <CardTitle className="text-sm">{t('data.preview')}: {previewName}</CardTitle>
          </CardHeader>
          <CardContent>
            <pre className="max-h-64 overflow-auto rounded-lg bg-muted p-3 text-xs font-mono">
              {JSON.stringify(preview.rows?.slice(0, 5), null, 2)}
            </pre>
          </CardContent>
        </Card>
      )}

      <ChatTemplateCard />
    </div>
  )
}

function ChatTemplateCard() {
  const { config, updateConfig } = useTrainingStore()
  const [template, setTemplate] = useState('')
  const [loaded, setLoaded] = useState(false)
  const [loading, setLoading] = useState(false)

  const modelPath = config.base_model_path ?? ''

  const fetchTemplate = async () => {
    if (!modelPath) { toast.error('Select base model first'); return }
    setLoading(true)
    try {
      const r = await api.getChatTemplate(modelPath)
      if (r.has_template && r.template) {
        setTemplate(r.template)
        setLoaded(true)
        toast.success('Chat template loaded')
      } else {
        toast.info('No chat template in tokenizer_config.json')
      }
    } catch (e) {
      toast.error(`Failed: ${e}`)
    } finally { setLoading(false) }
  }

  const applyTemplate = () => {
    updateConfig({ sft_chat_template: template })
    toast.success('Template saved to config')
  }

  const presets = {
    'ChatML': '{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}',
    'Llama-3': '{% for message in messages %}<|start_header_id|>{{ message.role }}<|end_header_id|>\n\n{{ message.content }}<|eot_id|>{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}',
    'Alpaca': '{% for message in messages %}{% if message.role == "user" %}### Instruction:\n{{ message.content }}\n\n{% elif message.role == "assistant" %}### Response:\n{{ message.content }}\n\n{% endif %}{% endfor %}{% if add_generation_prompt %}### Response:\n{% endif %}',
  }

  return (
    <Card>
      <CardHeader>
        <CardTitle className="text-sm flex items-center gap-2">
          <MessageSquare className="h-4 w-4" />
          SFT Chat Template
        </CardTitle>
        <CardDescription>Jinja2-шаблон для форматирования диалогов при SFT</CardDescription>
      </CardHeader>
      <CardContent className="space-y-3">
        <div className="flex gap-2">
          <Button variant="outline" size="sm" onClick={fetchTemplate} disabled={loading || !modelPath}>
            {loading ? <Loader2Icon /> : <Download className="h-3.5 w-3.5" />}
            Load from model
          </Button>
          {Object.entries(presets).map(([name, tmpl]) => (
            <Button key={name} variant="outline" size="sm" onClick={() => { setTemplate(tmpl); setLoaded(true) }}>
              {name}
            </Button>
          ))}
        </div>
        <textarea
          value={template}
          onChange={(e) => setTemplate(e.target.value)}
          placeholder="{% for message in messages %}...{% endfor %}"
          rows={8}
          className="w-full rounded-md border border-border bg-transparent px-3 py-2 text-xs font-mono resize-y focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        />
        <div className="flex gap-2">
          <Button size="sm" onClick={applyTemplate} disabled={!template}>
            Apply to config
          </Button>
          {loaded && (
            <Badge variant="secondary" className="text-[10px]">
              {template.length} chars
            </Badge>
          )}
        </div>
      </CardContent>
    </Card>
  )
}

function Loader2Icon() {
  return <RefreshCw className="h-3.5 w-3.5 animate-spin" />
}
