import { PolicyInspector } from '@/features/training/PolicyInspector'
import { OptimizerComparison } from '@/features/training/OptimizerComparison'
import { AdapterComparison } from '@/features/training/AdapterComparison'
import { PolicyComparison } from '@/features/training/PolicyComparison'
import { usePolicyCatalog } from '@/features/training/preferences'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Card, CardContent } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Badge } from '@/components/ui/badge'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Play, Trash2, Eye, MessageSquare, ChevronDown, ChevronRight } from 'lucide-react'
import { useTrainingStore } from '@/stores/trainingStore'
import { useTrainingRuns, useDeleteRun, useContinueTraining } from '@/api/hooks'
import type { TrainingRun } from '@/api/types'
import { toast } from 'sonner'

function HistoryRunCard({ run, onNavigate }: { run: TrainingRun; onNavigate: (tab: string) => void }) {
  const { t, i18n } = useTranslation()
  const russian = i18n.language.startsWith('ru')
  const deleteMutation = useDeleteRun()
  const continueMutation = useContinueTraining()
  const { setActiveRunId, setSelectedChatModel } = useTrainingStore()
  const [expanded, setExpanded] = useState(false)
  const [confirmDelete, setConfirmDelete] = useState(false)

  const statusColor = (s: string) => {
    switch (s) {
      case 'running': return 'success'
      case 'completed': return 'default'
      case 'error': return 'destructive'
      default: return 'secondary'
    }
  }

  const checkpoints = run.checkpoints ?? []
  const finalModelPath = run.final_model_path
  const nativeGrpo = run.stage === 'grpo' && run.config?.llm_grpo_worker_version === 1
  const findPolicy = usePolicyCatalog()
  const generated = nativeGrpo && ['rollout', 'online'].includes(findPolicy(run.config?.grpo_algorithm)?.mode ?? 'rollout')
  const [resumeSteps,setResumeSteps] = useState(Math.max(run.total_steps ?? 0,run.current_step ?? 0)+100)
  const [resumePrompts,setResumePrompts] = useState(run.config?.grpo_max_prompts ?? 1000)
  const canResume = run.config?.peft_variant!=='adalora' && !run.process_running && checkpoints.length > 0 && !['running', 'training', 'starting', 'initializing', 'building_model', 'resumed'].includes(run.status) && (nativeGrpo || (run.status !== 'completed' && run.stage !== 'grpo'))

  const handleMonitor = () => {
    setActiveRunId(run.run_id)
    onNavigate('monitoring')
  }
  const handleChat = () => {
    if (!finalModelPath) return
    setSelectedChatModel(finalModelPath)
    onNavigate('chat')
    toast.success(t('history.chat_selected'))
  }
  const handleResume = async () => {
    try {
      const r = await continueMutation.mutateAsync(nativeGrpo ? {runId:run.run_id,max_steps:resumeSteps,max_prompts:generated && resumePrompts !== run.config?.grpo_max_prompts ? resumePrompts : undefined} : run.run_id)
      setActiveRunId(r.run_id)
      onNavigate('monitoring')
      toast.success(t('status.running'))
    } catch (error) {
      toast.error(error instanceof Error ? error.message : t('error.generic'))
    }
  }

  return (
    <Card className="hover:border-primary/30 transition-colors">
      <CardContent className="p-4">
        <div className="flex items-center justify-between">
          <button className="flex items-center gap-3 min-w-0" onClick={() => setExpanded((e) => !e)}>
            {expanded ? <ChevronDown className="h-4 w-4 shrink-0" /> : <ChevronRight className="h-4 w-4 shrink-0" />}
            <Badge variant={statusColor(run.status) as any}>{t(`status.${run.status}`)}</Badge>
            <span className="font-mono text-sm truncate">{run.experiment_name || run.run_id.slice(0, 8)}</span>
            <span className="text-xs text-muted-foreground">{run.adapter&&run.adapter.name+' · '}{run.stage === 'distillation' ? (russian?'Дистилляция':'Distillation') : run.stage === 'grpo' && run.config?.grpo_algorithm ? run.config.grpo_algorithm.replaceAll('_', ' ').toUpperCase() : t(`stage.${run.stage}`)}</span>
          </button>
          <span className="text-xs text-muted-foreground shrink-0">
            {t('status.step')} {run.current_step}/{run.total_steps}
          </span>
        </div>

        {expanded && (
          <div className="mt-4 space-y-4">
            <div className="grid grid-cols-4 gap-3 text-sm">
              <div className="rounded-lg bg-muted/50 p-3">
                <div className="text-xs text-muted-foreground">{t('status.step')}</div>
                <div className="font-mono font-semibold">{run.current_step}/{run.total_steps}</div>
              </div>
              <div className="rounded-lg bg-muted/50 p-3">
                <div className="text-xs text-muted-foreground">{t('sidebar.base_model')}</div>
                <div className="font-mono text-xs truncate">{run.model_type || '—'}</div>
              </div>
              <div className="rounded-lg bg-muted/50 p-3">
                <div className="text-xs text-muted-foreground">{t('history.checkpoints')}</div>
                <div className="font-mono font-semibold">{checkpoints.length}</div>
              </div>
              <div className="rounded-lg bg-muted/50 p-3">
                <div className="text-xs text-muted-foreground">{t('sidebar.tuning_method')}</div>
                <div className="font-mono text-xs">{run.config?.tuning_method ?? 'full'}</div>
              </div>
            </div>

            {checkpoints.length > 0 && (
              <div className="flex flex-wrap gap-1.5">
                {checkpoints.map((c) => (
                  <Badge key={c} variant="outline" className="text-[10px] font-mono">{c}</Badge>
                ))}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <Button variant="outline" size="sm" onClick={handleMonitor}>
                <Eye className="h-3.5 w-3.5" />
                {t('metrics.title')}
              </Button>
              <Button variant="outline" size="sm" onClick={handleChat} disabled={!finalModelPath || run.status === 'running'}>
                <MessageSquare className="h-3.5 w-3.5" />
                {t('tabs.chat')}
              </Button>
              {nativeGrpo && <Label className="space-y-1 text-xs">{russian ? 'Шагов всего' : 'Target total steps'}<Input aria-label="GRPO resume target steps" type="number" min={(run.current_step ?? 0)+1}
                className="w-32" value={resumeSteps} onChange={event=>setResumeSteps(Number(event.target.value))} /></Label>}
              {generated && <Label className="space-y-1 text-xs">{russian ? 'Бюджет промптов' : 'Total prompt budget'}<Input aria-label="GRPO resume prompt budget" title="Total generation budget, including prompts already processed" type="number" min={1}
                className="w-32" value={resumePrompts} onChange={event=>setResumePrompts(Number(event.target.value))} /></Label>}
              <Button variant="outline" size="sm" onClick={handleResume} disabled={!canResume || continueMutation.isPending || (nativeGrpo && (resumeSteps <= (run.current_step ?? 0) || (generated && resumePrompts < 1)))}>
                <Play className="h-3.5 w-3.5" />
                {t('history.continue')}
              </Button>
              {confirmDelete ? (
                <div className="flex items-center gap-2">
                  <span className="text-xs text-muted-foreground">{t('history.confirm_delete')}</span>
                  <Button variant="destructive" size="sm" onClick={() => deleteMutation.mutate(run.run_id)}>
                    {t('common.yes')}
                  </Button>
                  <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(false)}>
                    {t('common.no')}
                  </Button>
                </div>
              ) : (
                <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(true)}>
                  <Trash2 className="h-3.5 w-3.5" />
                  {t('common.delete')}
                </Button>
              )}
            </div>
          </div>
        )}
      {generated && findPolicy(run.config?.grpo_algorithm)?.mode!=='online' && <PolicyInspector runId={run.run_id} live={!!run.process_running}/>}
      </CardContent>
    </Card>
  )
}

export function HistoryTab({ onNavigate }: { onNavigate: (tab: string) => void }) {
  const { t } = useTranslation()
  const { data, isLoading } = useTrainingRuns()
  const runs = data?.runs ?? []

  return (
    <div className="space-y-3">
      <PolicyComparison runs={runs}/>
      <OptimizerComparison runs={runs}/>
      <AdapterComparison runs={runs} stage="sft"/>
      {isLoading && <div className="text-muted-foreground text-sm">{t('common.loading')}</div>}
      {runs.length === 0 && !isLoading && (
        <div className="text-muted-foreground text-sm py-8 text-center">
          {t('history.empty')}
        </div>
      )}
      {runs.map((run: TrainingRun) => (
        <HistoryRunCard key={run.run_id} run={run} onNavigate={onNavigate} />
      ))}
    </div>
  )
}
