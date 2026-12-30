import { useQuery } from '@tanstack/react-query'
import { RefreshCw, Sparkles } from 'lucide-react'
import { api } from '@/api/client'
import { useCopy } from '@/components/lab/Common'
import { Button } from '@/components/ui/button'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'

const score = (value:unknown) => typeof value==='number' && Number.isFinite(value) ? value : null
const text = (value:unknown) => typeof value==='string' || typeof value==='number' ? String(value) : ''

export function GRPOSamplesCard({runId,finished}:{runId:string; finished:boolean}) {
  const c = useCopy()
  const {data,error,refetch,isFetching} = useQuery({
    queryKey:['training','samples',runId,finished],
    queryFn:()=>api.grpoSamples(runId),
    refetchInterval:finished ? false : 5000,
  })
  const rows = data?.samples?.filter(row=>row && typeof row==='object') ?? []
  if (!rows.length && !error) return null
  return <Card>
    <CardHeader className="flex-row items-center justify-between">
      <div>
        <CardTitle className="text-sm flex items-center gap-2">
          <Sparkles size={16}/>{c('Ответы и награды','Responses and rewards')}
        </CardTitle>
        <CardDescription>{c('Откройте задачу, чтобы сравнить ответы модели с эталоном.','Open a task to compare responses with the reference.')}</CardDescription>
      </div>
      <Button size="icon" variant="ghost" aria-label={c('Обновить ответы','Refresh responses')} disabled={isFetching} onClick={()=>void refetch()}>
        <RefreshCw size={15} className={isFetching?'animate-spin':''}/>
      </Button>
    </CardHeader>
    <CardContent>
      {error && <p role="alert">{error.message}</p>}
      <div className="space-y-2 max-h-96 overflow-auto text-sm">
        {rows.map((row,index)=>{
          const answers = Array.isArray(row.completions) ? row.completions : [row.completion ?? row.response]
          const rewards = (Array.isArray(row.rewards) ? row.rewards : [row.reward ?? row.mean_reward]).map(score)
          const scores = rewards.filter((v):v is number=>v!==null)
          const mean = scores.length ? scores.reduce((sum,v)=>sum+v,0)/scores.length : null
          const prompt = text(row.prompt)
          const reference = text(row.reference_answer)
          const step = score(row.step)
          const display = step!==null && row.engine==='homellm_text_native_v1' ? step+1 : step
          return <details key={[step,prompt.slice(0,80),index].join('-')} className="rounded-lg border border-border p-3 break-words">
            <summary className="cursor-pointer">
              <strong>{c('Шаг','Step')} {display ?? '—'}</strong>
              {mean!==null && <span className="ml-3 text-muted-foreground">{c('Средняя награда','Mean reward')} {mean.toFixed(3)}</span>}
              <p className="mt-1 whitespace-pre-wrap">{prompt}</p>
            </summary>
            {reference && <p className="mt-2"><strong>{c('Эталон','Reference')}</strong> {reference}</p>}
            {answers.map((answer,i)=><div key={i} className="mt-2 flex items-start gap-3 rounded-lg bg-muted p-2">
              <span className="min-w-0 flex-1 whitespace-pre-wrap">{text(answer) || '—'}</span>
              <span className="font-mono text-xs">{c('Награда','Reward')} {rewards[i]?.toFixed(3) ?? '—'}</span>
            </div>)}
          </details>
        })}
      </div>
    </CardContent>
  </Card>
}
