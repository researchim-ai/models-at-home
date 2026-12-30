import { PolicyInspector } from '@/features/training/PolicyInspector'
import { usePolicyCatalog } from '@/features/training/preferences'
import { PolicyReport } from '@/features/training/PolicyEvaluation'
import { NGUMetrics } from '@/features/training/NGUPanel'
import { TrainingProfiler } from '@/features/training/TrainingProfiler'
import { RunResearchSignals } from '@/components/builder/RunResearchSignals'
import { useState, useEffect, useCallback } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Progress } from '@/components/ui/progress'
import { RefreshCw, Cpu, Clock, TrendingDown, Zap, Sparkles, Terminal, ChevronDown, ChevronRight } from 'lucide-react'
import { api } from '@/api/client'
import { useTrainingStore } from '@/stores/trainingStore'
import { useTrainingRun, useRunLogs, useStopTraining } from '@/api/hooks'
import { createMetricsWebSocket } from '@/api/client'
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip, ResponsiveContainer, Legend } from 'recharts'

function GRPOSamplesCard({ runId }: { runId: string }) {
  const [samples, setSamples] = useState<Array<Record<string, unknown>>>([])
  const [loading, setLoading] = useState(false)
  const [expanded, setExpanded] = useState<number | null>(null)

  const load = useCallback(async () => {
    setLoading(true)
    try {
      const r = await api.grpoSamples(runId)
      setSamples(r.samples ?? [])
    } catch { /* ignore */ }
    finally { setLoading(false) }
  }, [runId])

  useEffect(() => {
    load()
    const interval = setInterval(load, 5000)
    return () => clearInterval(interval)
  }, [load])

  if (samples.length === 0 && !loading) return null

  return (
    <Card>
      <CardHeader className="flex-row items-center justify-between">
        <div>
          <CardTitle className="text-sm flex items-center gap-2">
            <Sparkles className="h-4 w-4" />
            GRPO Samples
          </CardTitle>
          <CardDescription>Rollouts с наградами из текущего run</CardDescription>
        </div>
        <Button size="icon" variant="ghost" onClick={load}>
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
        </Button>
      </CardHeader>
      <CardContent>
        <div className="space-y-2 max-h-96 overflow-auto">
          {samples.map((s, i) => {
            const reward = (s.reward ?? s.mean_reward) as number | undefined
            const prompt = s.prompt as string | undefined
            const completion = (s.completion ?? s.response) as string | undefined
            const step = s.step as number | undefined
            return (
              <div
                key={i}
                className="rounded-lg border border-border p-2 text-xs cursor-pointer hover:bg-accent/30"
                onClick={() => setExpanded(expanded === i ? null : i)}
              >
                <div className="flex items-center justify-between mb-1">
                  <Badge variant="outline" className="text-[10px]">step {step ?? '—'}</Badge>
                  {reward !== undefined && (
                    <Badge variant={reward > 0 ? 'success' : 'secondary'} className="text-[10px]">
                      reward: {reward.toFixed(3)}
                    </Badge>
                  )}
                </div>
                {prompt && (
                  <div className="text-muted-foreground truncate">
                    <span className="font-semibold">Q:</span> {prompt}
                  </div>
                )}
                {completion && (
                  <div className={expanded === i ? 'whitespace-pre-wrap' : 'truncate'}>
                    <span className="font-semibold">A:</span> {completion}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </CardContent>
    </Card>
  )
}

function RunLogsCard({ runId }: { runId: string }) {
  const { t } = useTranslation()
  const [open, setOpen] = useState(false)
  const { data } = useRunLogs(runId, open)

  return (
    <Card>
      <CardHeader className="cursor-pointer flex-row items-center justify-between" onClick={() => setOpen((o) => !o)}>
        <CardTitle className="text-sm flex items-center gap-2">
          <Terminal className="h-4 w-4" />
          {t('monitoring.logs')}
        </CardTitle>
        {open ? <ChevronDown className="h-4 w-4" /> : <ChevronRight className="h-4 w-4" />}
      </CardHeader>
      {open && (
        <CardContent className="space-y-3">
          {data?.stderr && (
            <div>
              <div className="mb-1 text-xs font-semibold text-destructive">stderr</div>
              <pre className="max-h-48 overflow-auto rounded-lg bg-muted p-3 text-[11px] font-mono whitespace-pre-wrap">
                {data.stderr || '—'}
              </pre>
            </div>
          )}
          <div>
            <div className="mb-1 text-xs font-semibold text-muted-foreground">stdout</div>
            <pre className="max-h-64 overflow-auto rounded-lg bg-muted p-3 text-[11px] font-mono whitespace-pre-wrap">
              {data?.stdout || t('common.loading')}
            </pre>
          </div>
        </CardContent>
      )}
    </Card>
  )
}

export function MonitoringTab() {
  const { t,i18n } = useTranslation()
  const { activeRunId, metricsHistory, currentMetrics, pushMetrics, hydrateMetrics } = useTrainingStore()
  const { data: runData, refetch } = useTrainingRun(activeRunId)
  const stop = useStopTraining()

  useEffect(() => {
    if (!activeRunId) return

    let websocket: WebSocket | null = null
    let cancelled = false
    let reconnect: ReturnType<typeof setTimeout>
    const connect = () => {
      api.runMetrics(activeRunId).then(result => {
        if (!cancelled) hydrateMetrics(activeRunId, result.history ?? [], result.metrics ?? null)
      }).catch(() => { /* Live WebSocket can still provide the current snapshot. */ })
      createMetricsWebSocket(activeRunId, pushMetrics).then((ws) => {
        if (cancelled) { ws.close(); return }
        websocket = ws
        ws.onclose = () => { if (!cancelled) reconnect = setTimeout(connect, 2000) }
      }).catch(() => { if (!cancelled) reconnect = setTimeout(connect, 2000) })
    }
    connect()
    return () => {
      cancelled = true
      clearTimeout(reconnect)
      websocket?.close()
    }
  }, [activeRunId])

  const chartData = metricsHistory.map((m) => ({
    step: m.step,
    loss: m.loss,
    val_loss: m.val_loss,
    lr: m.learning_rate,
    grad_norm: m.grad_norm,
    reward: m.reward,
    kl: m.kl_divergence,
  }))

  const mode = usePolicyCatalog()(currentMetrics?.native_algorithm ?? runData?.config?.grpo_algorithm)?.mode ?? 'rollout'
  const isKD = runData?.stage==='distillation'
  const isGrpo = (runData?.stage ?? '').endsWith('grpo') && mode === 'rollout'
  const totalSteps = runData?.total_steps ?? 0
  const step = currentMetrics?.step ?? 0
  const progress = totalSteps > 0 ? Math.min(100, (step / totalSteps) * 100) : 0

  // ETA estimate from the last N metric timestamps
  let eta = ''
  if (metricsHistory.length >= 2 && totalSteps > step) {
    const timed = metricsHistory.filter(point => point.timestamp > 0)
    const first = timed[0]
    const last = timed[timed.length - 1]
    const dSteps = first && last ? last.step - first.step : 0
    const dTime = first && last ? last.timestamp - first.timestamp : 0
    if (dSteps > 0 && dTime > 0) {
      const perStep = dTime / dSteps
      const remaining = (totalSteps - last.step) * perStep
      const mins = Math.floor(remaining / 60)
      const hrs = Math.floor(mins / 60)
      eta = hrs > 0 ? `${hrs}ч ${mins % 60}м` : `${mins}м`
    }
  }

  const hasReward = chartData.some((d) => typeof d.reward === 'number')
  const hasVal = chartData.some((d) => typeof d.val_loss === 'number')

  if (!activeRunId) {
    return (
      <div className="flex h-64 items-center justify-center text-sm text-muted-foreground">
        {t('monitoring.select_run')}
      </div>
    )
  }

  return (
    <div className="space-y-6">
      {/* Status + progress */}
      <Card>
        <CardContent className="p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Badge variant={runData?.status === 'running' ? 'success' : 'secondary'}>
                {t(`status.${runData?.status ?? 'initializing'}`)}
              </Badge>
              <span className="font-mono text-sm">{runData?.run_id ?? activeRunId}</span>
              {isKD && runData?.process_running && <Button variant="destructive" size="sm" disabled={stop.isPending}
                onClick={()=>stop.mutate(activeRunId,{onSuccess:()=>void refetch()})}>{t('button.stop_training')}</Button>}
              {isKD && stop.error && <p role="alert">{String(stop.error)}</p>}
            </div>
            <div className="text-sm text-muted-foreground">
              {t('status.step')} {step}{totalSteps > 0 ? `/${totalSteps}` : ''}
              {eta && <span className="ml-3">ETA {eta}</span>}
            </div>
          </div>
          {totalSteps > 0 && <Progress value={progress} />}
        </CardContent>
      </Card>

      <RunResearchSignals signals={currentMetrics?.research_signals} />
      {/* Stats cards */}
      {currentMetrics && (
        <div className="grid grid-cols-4 gap-4">
          <Card>
            <CardContent className="p-4">
              <div className="flex items-center gap-2 text-muted-foreground text-xs">
                {isGrpo ? <Sparkles className="h-3.5 w-3.5" /> : <TrendingDown className="h-3.5 w-3.5" />}
                {isGrpo ? t('metrics.reward') : t('metrics.train_loss')}
              </div>
              <div className="mt-1 text-2xl font-bold font-mono">
                {isGrpo
                  ? (currentMetrics.reward?.toFixed(3) ?? '—')
                  : (currentMetrics.loss?.toFixed(4) ?? '—')}
              </div>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4">
              <div className="flex items-center gap-2 text-muted-foreground text-xs">
                <Zap className="h-3.5 w-3.5" />
                {isGrpo ? t('metrics.kl') : t('training.learning_rate')}
              </div>
              <div className="mt-1 text-2xl font-bold font-mono">
                {isGrpo
                  ? (currentMetrics.kl_divergence?.toFixed(4) ?? '—')
                  : (currentMetrics.learning_rate?.toExponential(2) ?? '—')}
              </div>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4">
              <div className="flex items-center gap-2 text-muted-foreground text-xs">
                <Clock className="h-3.5 w-3.5" />
                {t('status.step')}
              </div>
              <div className="mt-1 text-2xl font-bold font-mono">{currentMetrics.step}</div>
            </CardContent>
          </Card>
          <Card>
            <CardContent className="p-4">
              <div className="flex items-center gap-2 text-muted-foreground text-xs">
                <Cpu className="h-3.5 w-3.5" />
                {t('metrics.gpu_load')}
              </div>
              <div className="mt-1 text-2xl font-bold font-mono">
                {currentMetrics.gpu_stats?.[0]?.utilization ?? '—'}%
              </div>
            </CardContent>
          </Card>
        </div>
      )}

      {currentMetrics?.preference_accuracy != null && <p className="text-sm tabular-nums">
        {currentMetrics.native_algorithm?.toUpperCase()} · Pair accuracy {(100 * currentMetrics.preference_accuracy).toFixed(1)}% · Δ {currentMetrics.preference_gap?.toFixed(4)}
      </p>}
      {currentMetrics?.token_agreement != null && <p className="text-sm tabular-nums">
        KL {currentMetrics.kl_divergence?.toFixed(4)} · {i18n.language.startsWith('ru')?'Совпадение top-1':'Top-1 agreement'} {(currentMetrics.token_agreement*100).toFixed(1)}%
      </p>}
      {currentMetrics?.probe_before != null && <p className="text-sm tabular-nums">
        {i18n.language.startsWith('ru')?'KL на первых промптах обучения (до → после)':'KL on initial training prompts (before → after)'} · {currentMetrics.probe_before.toFixed(4)} → {currentMetrics.probe_after?.toFixed(4)??'…'}
      </p>}
      {currentMetrics?.adalora_active_rank!=null&&<p className="text-sm">AdaLoRA · {i18n.language.startsWith('ru')?'Средний активный ранг':'Mean active rank'} {currentMetrics.adalora_active_rank.toFixed(2)}</p>}
      <PolicyReport metrics={currentMetrics} />
          {isGrpo && <PolicyInspector key={activeRunId} runId={activeRunId} live/>}
      <NGUMetrics data={currentMetrics?.ngu} />
      <TrainingProfiler profile={currentMetrics?.training_profile} showLimit={mode === 'rollout'} />
      {/* Loss / reward chart */}
      <Card>
        <CardHeader className="pb-2">
          <CardTitle className="text-sm">{isGrpo ? t('metrics.reward') : t('metrics.train_loss')}</CardTitle>
        </CardHeader>
        <CardContent>
          {chartData.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                <XAxis dataKey="step" tick={{ fontSize: 11 }} stroke="var(--color-muted-foreground)" />
                <YAxis tick={{ fontSize: 11 }} stroke="var(--color-muted-foreground)" />
                <RTooltip
                  contentStyle={{
                    backgroundColor: 'var(--color-popover)',
                    border: '1px solid var(--color-border)',
                    borderRadius: '8px',
                    fontSize: '12px',
                  }}
                />
                <Legend />
                {isGrpo ? (
                  <Line type="monotone" dataKey="reward" name="reward" stroke="var(--color-chart-training)" strokeWidth={2} dot={false} />
                ) : (
                  <>
                    <Line type="monotone" dataKey="loss" name="train" stroke="var(--color-chart-training)" strokeWidth={2} dot={false} />
                    {hasVal && <Line type="monotone" dataKey="val_loss" name="val" strokeDasharray="6 4" stroke="var(--color-chart-validation)" strokeWidth={1.5} dot={false} />}
                  </>
                )}
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="flex h-[300px] items-center justify-center text-muted-foreground text-sm">
              {t('common.loading')}
            </div>
          )}
        </CardContent>
      </Card>

      {/* LR + Grad norm (or KL for GRPO) chart */}
      {chartData.length > 0 && (
        <div className="grid grid-cols-2 gap-4">
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-sm">{(isGrpo && hasReward) || isKD ? t('metrics.kl') : t('training.learning_rate')}</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis dataKey="step" tick={{ fontSize: 10 }} stroke="var(--color-muted-foreground)" />
                  <YAxis tick={{ fontSize: 10 }} stroke="var(--color-muted-foreground)" />
                  <Line type="monotone" dataKey={(isGrpo && hasReward) || isKD ? 'kl' : 'lr'} stroke="var(--color-muted-foreground)" strokeWidth={1.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
          <Card>
            <CardHeader className="pb-2">
              <CardTitle className="text-sm">{t('metrics.grad_norm')}</CardTitle>
            </CardHeader>
            <CardContent>
              <ResponsiveContainer width="100%" height={200}>
                <LineChart data={chartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                  <XAxis dataKey="step" tick={{ fontSize: 10 }} stroke="var(--color-muted-foreground)" />
                  <YAxis tick={{ fontSize: 10 }} stroke="var(--color-muted-foreground)" />
                  <Line type="monotone" dataKey="grad_norm" stroke="var(--color-chart-validation)" strokeWidth={1.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            </CardContent>
          </Card>
        </div>
      )}

      {/* GPU stats */}
      {currentMetrics?.gpu_stats && currentMetrics.gpu_stats.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm flex items-center gap-2">
              <Cpu className="h-4 w-4" />
              {t('monitoring.gpu_stats')}
            </CardTitle>
          </CardHeader>
          <CardContent className="grid grid-cols-2 gap-3">
            {currentMetrics.gpu_stats.map((gpu) => (
              <div key={gpu.id} className="rounded-lg bg-muted/50 p-3 space-y-1.5">
                <div className="flex justify-between text-xs">
                  <span>GPU {gpu.id}</span>
                  <span>{gpu.memory_used_gb.toFixed(1)} / {gpu.memory_total_gb.toFixed(1)} GB</span>
                </div>
                <Progress value={gpu.memory_percent} />
                {gpu.utilization !== null && (
                  <div className="flex justify-between text-[11px] text-muted-foreground">
                    <span>{t('monitoring.util')}</span>
                    <span>{gpu.utilization}%</span>
                  </div>
                )}
              </div>
            ))}
          </CardContent>
        </Card>
      )}

      {(isGrpo || mode === 'online') && <GRPOSamplesCard runId={activeRunId} />}
      <RunLogsCard runId={activeRunId} />
    </div>
  )
}
