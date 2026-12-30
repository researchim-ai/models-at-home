import { PolicyInspector } from '@/features/training/PolicyInspector'
import { SeriesBuilder } from '@/features/training/SeriesBuilder'
import { usePolicyCatalog } from '@/features/training/preferences'
import { PolicyReport } from '@/features/training/PolicyEvaluation'
import { NGUMetrics } from '@/features/training/NGUPanel'
import { TrainingProfiler } from '@/features/training/TrainingProfiler'
import { ParameterSets } from '@/features/training/ParameterSets'
import { PipelineDownload, TrainingActions, TrainingWorkflow } from '@/features/training'
import { openTrainingSettings } from '@/components/layout/ConfigPanel'
import { RunResearchSignals } from '@/components/builder/RunResearchSignals'
import { useState, useRef, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { useVLMRuns, useRunLogs } from '@/api/hooks'
import { api } from '@/api/client'
import type { VLMPreflightReport } from '@/api/types'
import { toast } from 'sonner'

export function VLMLaunchTab({ config, apply }: {
  config: Record<string, unknown>
  apply: (values: import('@/features/training/parameterSchema').Parameters) => void
}) {
  const { t } = useTranslation()
  const [starting, setStarting] = useState(false)
  const { data, refetch } = useVLMRuns()
  const activeRun = data?.runs.find(run => run.process_running ?? !['completed', 'error', 'stopped', 'unknown'].includes(run.status))
  const runId = activeRun?.run_id
  const running = starting || !!activeRun
  const [lastRunId, setLastRunId] = useState<string | null>(null)
  useEffect(() => { if (runId) setLastRunId(runId) }, [runId])
  const observedId = runId ?? lastRunId
  const { data: metricsData } = useQuery({ queryKey: ['vlm', 'metrics', observedId],
    queryFn: () => api.runMetrics(observedId!), enabled: !!observedId, refetchInterval: 2000 })
  const { data: logs } = useRunLogs(observedId)
  const metrics = metricsData?.metrics
  const findPolicy = usePolicyCatalog()
  const [preflight, setPreflight] = useState<VLMPreflightReport | null>(null)
  const [verifiedKey, setVerifiedKey] = useState<string | null>(null)
  const [checking, setChecking] = useState(false)
  const [checkError, setCheckError] = useState<string | null>(null)
  const configKey = JSON.stringify(config)
  const preflightReady = preflight?.ready && verifiedKey === configKey
  const currentKey = useRef(configKey)
  currentKey.current = configKey
  const checkVersion = useRef(0)
  useEffect(() => {
    checkVersion.current++
    setPreflight(null)
    setVerifiedKey(null)
    setCheckError(null)
    setChecking(false)
    return () => { checkVersion.current++ }
  }, [configKey])

  const handleCheck = async () => {
    const version = ++checkVersion.current
    setChecking(true)
    setPreflight(null)
    setCheckError(null)
    try {
      const report = await api.preflightVLM(config)
      if (version === checkVersion.current && configKey === currentKey.current) {
        setPreflight(report)
        setVerifiedKey(configKey)
      }
    } catch (error) {
      if (version === checkVersion.current) setCheckError(error instanceof Error ? error.message : String(error))
    } finally {
      if (version === checkVersion.current) setChecking(false)
    }
  }

  const handleStart = async () => {
    if (!preflightReady || checking || running) return
    if (!config.model_path || !config.dataset_path) {
      toast.error('Выбери модель и dataset_path')
      return
    }
    try {
      setStarting(true)
      const { run_id } = await api.startVLMTraining(config)
      setLastRunId(run_id)
      await refetch()
      toast.success(`Training started: ${run_id}`)
    } catch (e) {
      toast.error(`Failed to start: ${e}`)
    } finally {
      setStarting(false)
    }
  }

  const handleStop = async () => {
    if (!runId) return
    try {
      await api.stopVLMTraining(runId)
      toast.success('Training stopped')
      await refetch()
    } catch (e) {
      toast.error(`Failed to stop: ${e}`)
    }
  }

  return (
    <div className="space-y-6">
      <TrainingWorkflow
        model={String(config.model_path??'')}
        data={String(config.dataset_path??'')}
        verification={checking?'checking':preflightReady?'passed':checkError?'failed':verifiedKey===configKey&&preflight&&!preflight.ready?'failed':'pending'}
        running={running}
        onConfigure={openTrainingSettings}
        onData={()=>openTrainingSettings('data')}
        parameters={`${config.peft_variant??config.tuning_method} · Batch ${config.batch_size} · ${t('training.max_steps')} ${config.max_steps}`}
        onParameters={()=>openTrainingSettings('parameters')}
        parameterSets={<ParameterSets policy={findPolicy(String(config.grpo_algorithm))} kind="vlm" config={config} disabled={running || checking} apply={apply} />}
        actions={<>
          <TrainingActions
          onCheck={handleCheck} onStart={handleStart} onStop={handleStop}
          busy={checking || starting} running={running} ready={!!preflightReady}
          checkDisabled={!config.model_path || !config.dataset_path} stopDisabled={!runId}
        />
          <PipelineDownload kind="vlm" config={config} disabled={!config.dataset_path || !config.model_path}/>
          {runId && <Badge variant="secondary" className="font-mono break-all">{runId}</Badge>}
        </>}
      />
      {(config.stage === 'vlm_grpo' || config.architecture === 'blueprint_vlm') && <SeriesBuilder kind="vlm" config={config} />}
      {(checking || preflight || checkError) && <Card>
        <CardHeader><CardTitle className="text-sm">Проверка VLM-эксперимента</CardTitle>
          <CardDescription>Без загрузки весов модели. Проверяется processor и ограниченная выборка данных.</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          {checking && <p role="status" className="text-sm">Проверяем окружение, изображения и маски loss…</p>}
          {checkError && <p role="alert" className="text-sm text-destructive">{checkError}</p>}
          {preflight && <>
            <Badge variant={preflight.ready ? 'success' : 'destructive'}>{preflight.ready ? 'Проверка пройдена' : 'Нужно исправить ошибки'}</Badge>
            <div className="space-y-2">
              {preflight.checks.map((check, index) => <div key={index} className="text-sm">
                <span className={check.status === 'error' ? 'text-destructive font-medium' : 'font-medium'}>{check.name}</span>
                <p className="text-xs whitespace-pre-wrap text-muted-foreground">{check.detail}</p>
              </div>)}
            </div>
            {preflight.datasets.map(dataset => <p key={dataset.kind} className="text-xs text-muted-foreground">
              {dataset.kind}: строк {dataset.scanned_rows}, проверенных примеров {dataset.valid_rows}, изображений {dataset.images_checked}.
              {!dataset.complete && ' Проверена только часть файла.'}
            </p>)}
            {preflight.sample && <div className="space-y-3">
              <div className="text-sm font-medium">Пример: строка {preflight.sample.line}</div>
              <div className="flex flex-wrap gap-3">
                {preflight.sample.images.map((image, index) => <figure key={index} className="max-w-64 space-y-1">
                  <img src={image.src} alt={`Изображение примера ${index + 1}`} className="max-h-48 rounded border border-border object-contain" />
                  <figcaption className="text-xs text-muted-foreground break-all">{image.width} × {image.height} · {image.reference}</figcaption>
                </figure>)}
              </div>
              <p className="text-xs">Токенов после processor: {preflight.sample.expanded_tokens}; целей loss: {preflight.sample.supervised_tokens}.</p>
              <p className="text-xs text-muted-foreground">Выделенные токены участвуют в loss; остальные замаскированы. Первый токен не является целью next-token loss.</p>
              <div className="flex flex-wrap gap-1 rounded bg-muted/30 p-3 max-h-64 overflow-auto font-mono text-xs">
                {preflight.sample.tokens.map(token => <span key={token.index} title={`Позиция ${token.index}, ID ${token.id}`}
                  className={token.trainable ? 'rounded bg-primary/15 px-1 text-primary' : 'px-1 text-muted-foreground'}>{token.text}</span>)}
              </div>
              {preflight.sample.omitted_tokens > 0 && <p className="text-xs text-muted-foreground">В середине скрыто {preflight.sample.omitted_tokens} токенов; показаны начало и конец.</p>}
            </div>}
          </>}
        </CardContent>
      </Card>}

      {observedId && <Card>
        <CardHeader><CardTitle className="text-sm">VLM Training · {observedId}</CardTitle></CardHeader>
        <CardContent className="space-y-3">
          <div className="flex gap-4 text-sm">
            <span>{metrics?.status ?? 'initializing'}</span>
            <span>Step {metrics?.step ?? 0}</span>
            <span>Loss {metrics?.loss?.toFixed(5) ?? '—'}</span>
          </div>
          {metrics?.error && <pre role="alert" className="max-h-48 overflow-auto whitespace-pre-wrap text-xs text-destructive">{metrics.error}</pre>}
          <RunResearchSignals signals={metrics?.research_signals} />
          {metrics?.adalora_active_rank!=null&&<p className="text-sm">AdaLoRA · r̄ {metrics.adalora_active_rank.toFixed(2)}</p>}
          <PolicyReport metrics={metrics} />
          {observedId && data?.runs.find(r=>r.run_id===observedId)?.stage==='vlm_grpo' && (findPolicy(metrics?.native_algorithm ?? activeRun?.config?.grpo_algorithm)?.mode??'rollout')==='rollout' && <PolicyInspector key={observedId} runId={observedId} live={!!runId}/>}
          <NGUMetrics data={metrics?.ngu} />
          <TrainingProfiler profile={metrics?.training_profile} showLimit={config.stage === 'vlm_grpo' && (findPolicy(metrics?.native_algorithm)?.mode ?? 'rollout') === 'rollout'} />
          {metrics?.training_warning && <p role="status" className="text-xs text-warning">{metrics.training_warning}</p>}
          {metrics?.preference_accuracy != null && <p className="text-xs tabular-nums">
            {metrics.native_algorithm?.toUpperCase()} · Pair accuracy {(100 * metrics.preference_accuracy).toFixed(1)}% · Δ {metrics.preference_gap?.toFixed(4)}
          </p>}
          {config.stage === 'vlm_grpo' && metrics?.reward != null && <p className="text-xs text-muted-foreground">
            Reward: {metrics?.reward ?? '—'} · KL: {metrics?.kl_divergence ?? '—'}
          </p>}
          {metrics?.final_model_dir && <p className="break-all text-xs">Model: {metrics.final_model_dir}</p>}
          <details><summary className="cursor-pointer text-xs">Training logs</summary>
            <pre className="max-h-64 overflow-auto whitespace-pre-wrap text-xs">{logs?.stderr || logs?.stdout || 'Waiting for worker output…'}</pre>
          </details>
        </CardContent>
      </Card>}

      <Card>
        <CardHeader>
          <CardTitle className="text-sm">Config Preview</CardTitle>
        </CardHeader>
        <CardContent>
          <pre className="text-xs font-mono bg-muted/30 rounded-lg p-3 overflow-auto max-h-64">
            {JSON.stringify(config, null, 2)}
          </pre>
        </CardContent>
      </Card>
    </div>
  )
}
