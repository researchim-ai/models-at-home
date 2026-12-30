import { usePolicyCatalog } from '@/features/training/preferences'
import { PolicyInspector } from '@/features/training/PolicyInspector'
import { OptimizerComparison } from '@/features/training/OptimizerComparison'
import { AdapterComparison } from '@/features/training/AdapterComparison'
import { PolicyComparison } from '@/features/training/PolicyComparison'
import { useTranslation } from 'react-i18next'
import { Card, CardContent } from '@/components/ui/card'
import { Badge } from '@/components/ui/badge'
import { useVLMRuns } from '@/api/hooks'
import type { TrainingRun } from '@/api/types'

export function VLMHistoryTab() {
  const { t } = useTranslation()
  const findPolicy = usePolicyCatalog()
  const { data, isLoading } = useVLMRuns()
  const runs = data?.runs ?? []

  const statusColor = (s: string): 'success' | 'default' | 'destructive' | 'secondary' => {
    switch (s) {
      case 'running': return 'success'
      case 'completed': return 'default'
      case 'error': return 'destructive'
      default: return 'secondary'
    }
  }

  return (
    <div className="space-y-3">
      <PolicyComparison runs={runs}/>
      <OptimizerComparison runs={runs}/>
      <AdapterComparison runs={runs} stage="vlm_sft"/>
      {isLoading && <div className="text-muted-foreground text-sm">{t('common.loading')}</div>}
      {runs.length === 0 && !isLoading && (
        <div className="text-muted-foreground text-sm py-8 text-center">No VLM runs yet</div>
      )}
      {runs.map((run: TrainingRun) => (
        <Card key={run.run_id}>
          <CardContent className="p-4 flex items-center justify-between">
            <div className="flex items-center gap-3">
              <Badge variant={statusColor(run.status)}>{run.status}</Badge>
              <span className="font-mono text-sm">{run.experiment_name || run.run_id.slice(0, 12)}</span>
              <span className="text-xs text-muted-foreground">{run.adapter&&run.adapter.name+' · '}{run.stage === 'vlm_grpo' && run.config?.grpo_algorithm ? run.config.grpo_algorithm.replaceAll('_', ' ').toUpperCase() : run.stage}</span>
            </div>
            <span className="text-xs text-muted-foreground">
              {run.current_step}/{run.total_steps}
            </span>
          </CardContent>
          {run.stage==='vlm_grpo' && (findPolicy(run.config?.grpo_algorithm)?.mode??'rollout')==='rollout' && <PolicyInspector runId={run.run_id} live={!!run.process_running}/>}
        </Card>
      ))}
    </div>
  )
}
