import { SeriesBuilder } from '@/features/training/SeriesBuilder'
import { usePolicyCatalog } from '@/features/training/preferences'
import { llmPatch } from '@/features/training/parameterSchema'
import { ParameterSets } from '@/features/training/ParameterSets'
import { PipelineDownload, TrainingWorkflow } from '@/features/training'
import { openTrainingSettings } from '@/components/layout/ConfigPanel'
import { useState, useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Play, Square, RefreshCw, Gauge, CheckCircle2, AlertCircle, Layers, ChevronDown, ChevronRight, FileJson } from 'lucide-react'
import { api } from '@/api/client'
import { useTrainingStore } from '@/stores/trainingStore'
import { useTrainingRun, useStartTraining, useStopTraining } from '@/api/hooks'
import { formatNumber } from '@/lib/utils'
import { toast } from 'sonner'

function MemoryEstimatorCard() {
  const { config } = useTrainingStore()
  const [result, setResult] = useState<Record<string, any> | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const requestVersion = useRef(0)
  useEffect(() => {
    requestVersion.current++
    setResult(null)
    setError(null)
    setLoading(false)
    return () => { requestVersion.current++ }
  }, [config])

  const handleEstimate = async () => {
    const version = ++requestVersion.current
    setLoading(true)
    setError(null)
    try {
      const r = await api.estimateMemoryDetailed(
        config as Record<string, unknown>,
        Number((config.stage === 'grpo' ? config.grpo_train_batch_size : config.batch_size) ?? 1),
        (config.parallel_mode as string) ?? 'default',
        Math.max(1, (config.gpu_ids as number[] | undefined)?.length ?? 1),
      )
      if (version !== requestVersion.current) return
      if (r.error || r.method==='error' || Number(r.total_gb ?? r.vram_gb ?? 0)<=0) {
        setResult(null)
        setError(String(r.error || r.notes || (ru?'Нет оценки':'Estimate unavailable')))
      } else setResult(r)
    } catch (e: unknown) {
      if (version === requestVersion.current) setError(String(e))
    } finally {
      if (version === requestVersion.current) setLoading(false)
    }
  }

  const ru = useTranslation().i18n.language.startsWith('ru')
  const fmt = (v: unknown) => typeof v === 'number' ? v.toFixed(2)+' GiB' : '—'
  const detail = result?.detail ?? {}
  const rl = result?.method === 'estimate_grpo'
  const fields = result ? [
    ['VRAM',fmt(result.total_gb ?? result.vram_gb)],
    [ru?'Параметры':'Parameters', result.params_b ? result.params_b.toFixed(2)+'B' : formatNumber(result.params ?? result.total_params ?? 0)],
    [rl ? (ru?'Постоянная память':'Static memory') : (ru?'Веса':'Weights'),fmt(detail.weights_gb ?? result.weights_gb)],
    rl ? ['KV cache', fmt(detail.kv_cache_gb)] : [ru?'Градиенты':'Gradients',fmt(detail.grads_gb ?? result.grads_gb)],
    rl ? [ru?'Пик':'Peak phase',detail.peak_phase] : [ru?'Оптимизатор':'Optimizer',fmt(detail.optim_state_gb ?? result.optim_gb)],
    [ru?'Активации':'Activations',fmt(detail.train_act_gb ?? result.act_gb ?? result.activations_gb)],
    [ru?'Резерв':'Buffer',fmt(result.buf_gb ?? result.buffer_gb)],
    [rl ? (ru?'Режим':'Mode') : (ru?'Архитектура':'Architecture'),detail.mode ?? detail.architecture ?? result.architecture ?? '—'],
  ] : []

  return <Card>
    <CardHeader className="flex-row items-center justify-between">
      <div>
        <CardTitle className="text-sm flex items-center gap-2">
          <Gauge className="h-4 w-4" />{ru?'Оценка видеопамяти':'VRAM estimate'}
        </CardTitle>
        <CardDescription>{config.stage!=='grpo' && config.use_lora
          ? (ru?'Для сравнения показана оценка полного обучения без экономии от адаптеров.':'Full training estimate, excluding adapter savings.')
          : (ru?'Примерный расход памяти на устройство.':'Estimated memory per device.')}</CardDescription>
      </div>
      <Button variant="outline" size="sm" onClick={handleEstimate} disabled={loading || config.model_type==='blueprint'}>
        <RefreshCw size={14} className={loading?'animate-spin':''}/>{ru?'Рассчитать':'Estimate'}
      </Button>
    </CardHeader>
    <CardContent>
      {config.model_type==='blueprint' && <p className="text-xs text-muted-foreground">
        {ru?'Для произвольного графа оценка пока недоступна.':'Estimates are unavailable for custom graphs.'}
      </p>}
      {error && <div role="alert" className="text-xs text-destructive">{error}</div>}
      {result && <div className="grid grid-cols-2 xl:grid-cols-4 gap-3 text-sm">
        {fields.map(([name,value])=><div key={name} className="rounded-lg bg-muted/50 p-3">
          <div className="text-xs text-muted-foreground">{name}</div>
          <div className="font-mono">{value}</div>
        </div>)}
      </div>}
    </CardContent>
  </Card>
}

function ReadinessRow({ ok, label, value }: { ok: boolean; label: string; value: string }) {
  return (
    <div className="flex items-center gap-3 rounded-lg bg-muted/40 p-3">
      {ok ? (
        <CheckCircle2 className="h-5 w-5 shrink-0 text-success" />
      ) : (
        <AlertCircle className="h-5 w-5 shrink-0 text-warning" />
      )}
      <div className="min-w-0 flex-1">
        <div className="text-xs text-muted-foreground">{label}</div>
        <div className="truncate text-sm font-medium" title={value}>{value}</div>
      </div>
    </div>
  )
}

function ModelPreviewCard() {
  const { t } = useTranslation()
  const { config } = useTrainingStore()
  const isPretrain = (config.stage ?? 'pretrain') === 'pretrain'
  const fromScratch = isPretrain && (config.model_type ?? 'home') !== 'hf'

  const hidden = config.hidden_size ?? 512
  const layers = config.num_layers ?? 8
  const heads = config.n_heads ?? 8
  const headDim = heads ? Math.round(hidden / heads) : 0

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm flex items-center gap-2">
          <Layers className="h-4 w-4" />
          {t('launch.model_preview')}
        </CardTitle>
        <CardDescription>
          {fromScratch ? t('launch.arch_from_scratch') : (config.base_model_path || config.model_path || t('launch.no_base_model'))}
        </CardDescription>
      </CardHeader>
      <CardContent>
        {isPretrain && config.model_type === 'blueprint' ? (
          <div className="rounded-lg bg-muted/50 p-3 text-sm space-y-1">
            <div className="font-mono break-all">{config.model_blueprint || 'Model Builder'}</div>
            {Array.isArray(config.model_blueprint_spec?.blocks) && (
              <div className="text-muted-foreground">{config.model_blueprint_spec.blocks.length} blocks · h={config.model_blueprint_spec.hidden_size as number}</div>
            )}
          </div>
        ) : fromScratch ? (
          <div className="grid grid-cols-4 gap-3 text-sm">
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-xs text-muted-foreground">{t('arch.hidden_size')}</div>
              <div className="font-mono font-semibold">{hidden}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-xs text-muted-foreground">{t('arch.num_layers')}</div>
              <div className="font-mono font-semibold">{layers}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-xs text-muted-foreground">{t('arch.n_heads')}</div>
              <div className="font-mono font-semibold">{heads}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-xs text-muted-foreground">{t('launch.head_dim')}</div>
              <div className="font-mono font-semibold">{headDim}</div>
            </div>
          </div>
        ) : (
          <div className="rounded-lg bg-muted/50 p-3 text-sm">
            <div className="text-xs text-muted-foreground">{t('sidebar.base_model')}</div>
            <div className="font-mono text-sm break-all">
              {config.base_model_path || config.model_path || '—'}
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  )
}

function ConfigDumpCard() {
  const { t } = useTranslation()
  const { config } = useTrainingStore()
  const [open, setOpen] = useState(false)
  return (
    <Card>
      <CardHeader
        className="cursor-pointer flex-row items-center justify-between"
        onClick={() => setOpen((o) => !o)}
      >
        <CardTitle className="text-sm flex items-center gap-2">
          <FileJson className="h-4 w-4" />
          {t('launch.full_config')}
        </CardTitle>
        {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
      </CardHeader>
      {open && (
        <CardContent>
          <pre className="max-h-80 overflow-auto rounded-lg bg-muted p-3 text-xs font-mono">
            {JSON.stringify(config, null, 2)}
          </pre>
        </CardContent>
      )}
    </Card>
  )
}

export function LaunchTab({ onNavigate }: { onNavigate: (tab: string) => void }) {
  const { t } = useTranslation()
  const { config, activeRunId, setActiveRunId } = useTrainingStore()
  const startMutation = useStartTraining()
  const stopMutation = useStopTraining()
  const { data: selectedRun } = useTrainingRun(activeRunId)

  const stage = config.stage ?? 'pretrain'
  const findPolicy = usePolicyCatalog()
  const fromScratch = stage === 'pretrain' && (config.model_type ?? 'home') !== 'hf'

  const modelReady = config.model_type === 'blueprint' && stage === 'pretrain'
    ? !!(config.model_blueprint || config.model_blueprint_spec)
    : fromScratch || !!(config.base_model_path || config.model_path)
  const dataPath = stage === 'grpo' ? (config.grpo_dataset_path || config.dataset_path) : config.dataset_path
  const dataReady = !!dataPath
  const modeReady = !!config.parallel_mode
  const readyCount = [modelReady, dataReady, modeReady].filter(Boolean).length
  const allReady = readyCount === 3

  const modelValue = fromScratch
    ? `${t('launch.arch_from_scratch')} (${config.model_type})`
    : (config.base_model_path || config.model_path || t('launch.not_selected'))

  const handleStart = async () => {
    try {
      const result = await startMutation.mutateAsync(config as Record<string, unknown>)
      setActiveRunId(result.run_id)
      toast.success(t('status.running'))
      onNavigate('monitoring')
    } catch (err) {
      toast.error(err instanceof Error ? err.message : t('error.generic'))
    }
  }

  const handleStop = async () => {
    if (!activeRunId) return
    try {
      await stopMutation.mutateAsync(activeRunId)
      setActiveRunId(null)
      toast.success(t('status.stopped'))
    } catch {
      toast.error(t('error.generic'))
    }
  }

  const isRunning = !!activeRunId && (selectedRun?.process_running ?? !['completed', 'error', 'stopped', 'unknown'].includes(selectedRun?.status ?? 'initializing'))

  return (
    <div className="space-y-6">
      <TrainingWorkflow model={modelReady?modelValue:''} data={dataPath??''} verification="on-start" running={isRunning} onConfigure={openTrainingSettings} onData={()=>openTrainingSettings('data')}
        parameters={`Batch ${stage === 'grpo' ? config.grpo_train_batch_size : config.batch_size} · ${(config.training_mode ?? (stage==='sft'?'epochs':'steps'))==='epochs' ? (config.num_epochs ?? config.epochs)+' '+t('training.epochs') : t('training.max_steps')+' '+config.max_steps}`} onParameters={()=>openTrainingSettings('parameters')}
        parameterSets={<ParameterSets policy={findPolicy(String(config.grpo_algorithm))} kind="llm" config={config} disabled={isRunning || startMutation.isPending}
          apply={values => useTrainingStore.getState().updateConfig(llmPatch(values, stage === 'grpo'))} />}
        actions={<>
            {isRunning ? (
              <Button variant="destructive" onClick={handleStop} disabled={stopMutation.isPending}>
                <Square className="h-4 w-4" />
                {t('button.stop_training')}
              </Button>
            ) : (
              <Button onClick={handleStart} disabled={startMutation.isPending || !allReady}>
                <Play className="h-4 w-4" />
                {t('button.start_training')}
              </Button>
            )}
            <PipelineDownload kind="llm" config={config} disabled={!allReady}/>
            {!isRunning && !allReady && (
              <span className="text-xs text-warning">{t('launch.not_ready_hint')}</span>
            )}
        </>}
      />
      {(stage === 'grpo' || (stage==='pretrain' && config.model_type==='blueprint' && config.model_blueprint_spec)) && <SeriesBuilder kind="llm" config={config} />}

      <Card>
        <CardHeader>
          <CardTitle className="text-lg">{t('launch.config_title')}</CardTitle>
          <CardDescription>
            {t(`stage.${stage}`)} &mdash; {config.model_type ?? 'home'}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4 text-sm">
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-muted-foreground text-xs">{t('training.batch_size')}</div>
              <div className="font-mono font-semibold">{stage === 'grpo' ? config.grpo_train_batch_size : config.batch_size}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-muted-foreground text-xs">{t('training.learning_rate')}</div>
              <div className="font-mono font-semibold">{config.learning_rate}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-muted-foreground text-xs">
                {config.training_mode === 'epochs' ? t('training.epochs') : t('training.max_steps')}
              </div>
              <div className="font-mono font-semibold">
                {config.training_mode === 'epochs' ? (config.num_epochs ?? config.epochs) : config.max_steps}
              </div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-muted-foreground text-xs">{t('precision.mixed')}</div>
              <div className="font-mono font-semibold">{config.mixed_precision}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-muted-foreground text-xs">{t('training.lr_scheduler')}</div>
              <div className="font-mono font-semibold">{config.lr_scheduler}</div>
            </div>
            <div className="rounded-lg bg-muted/50 p-3">
              <div className="text-muted-foreground text-xs">{t('sidebar.tuning_method')}</div>
              <div className="font-mono font-semibold">{config.peft_variant ?? config.tuning_method ?? 'full'}</div>
            </div>
          </div>

        </CardContent>
      </Card>

      <ModelPreviewCard />
      <MemoryEstimatorCard />
      <ConfigDumpCard />
    </div>
  )
}
