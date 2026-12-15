import {useState} from 'react'
import {useTranslation} from 'react-i18next'
import {useQuery,useMutation} from '@tanstack/react-query'
import {api} from '@/api/client'
import {Button} from '@/components/ui/button'
import {Card,CardContent} from '@/components/ui/card'
import {useTrainingStore} from '@/stores/trainingStore'

export function SelectionResults({id,launch}:{id:string;launch:()=>void}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const [offset,setOffset]=useState(0)
  const [round,setRound]=useState(0)
  const {setStage,updateConfig}=useTrainingStore()
  const query=useQuery({queryKey:['selection',id,offset,round],queryFn:()=>api.selectionJob(id,offset,round),
    refetchInterval:q=>['running','initializing'].includes(q.state.data?.status??'')?1200:false})
  const stop=useMutation({mutationFn:()=>api.stopSelection(id),onSuccess:()=>query.refetch()})
  const data=query.data
  if(query.error)return <p role="alert">{String(query.error)}</p>
  if(!data)return <p role="status">{l('Загрузка…','Loading…')}</p>
  const active=['initializing','running'].includes(data.status)
  const current=data.history?.find(h=>h.round===(round||data.round))
  const row=data.rows[0]
  const reasons:Record<string,string>={
    empty:l('Пустой ответ','Empty'),duplicate:l('Повтор','Duplicate'),below_threshold:l('Ниже порога','Below threshold'),
    lower_score:l('Есть лучший ответ','Lower score'),tie:l('Равные баллы','Tie'),invalid_solution:l('Ошибка ответа или формата','Invalid answer or format'),
  }
  function toSft(){
    if(!data?.dataset)return
    setStage('sft')
    updateConfig({dataset_path:data.dataset,sft_data_format:'chat',sft_chat_template:'',
      ...(data.model?{base_model_path:data.model,model_path:data.model,tuning_method:'lora' as const}:{})})
    launch()
  }
  return <Card><CardContent className="space-y-4 pt-5">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">{data.method==='star'?'STaR':data.method==='best_of_n'?'Best-of-N':'Rejection Sampling'}</h3>
      {active&&<Button variant="destructive" disabled={stop.isPending} onClick={()=>stop.mutate()}>{l('Остановить','Stop')}</Button>}
      {data.dataset&&<Button onClick={toSft}>{l('Передать в SFT','Use in SFT')}</Button>}
    </div>
    {active&&<div role="status" className="space-y-1">
      <p>{data.phase==='fit'?l('Обучение LoRA','Training LoRA'):l('Отбор','Selecting')} · {data.round??1}/{data.rounds??1} · {data.step??0}/{data.total??'…'}</p>
      <progress className="w-full accent-primary" max={data.total||1} value={data.step||0}/>
    </div>}
    {(data.error||stop.error)&&<p role="alert" className="text-destructive">{data.error||String(stop.error)}</p>}
    {data.status==='stopped'&&l('Остановлено','Stopped')}
    {data.status==='completed'&&<>
      {data.method==='star'&&<div className="flex flex-wrap gap-2">{data.history?.map(h=>
        <Button key={h.round} variant={h===current?'default':'outline'} size="sm" onClick={()=>setRound(h.round)}>
          {l('Раунд','Round')} {h.round} · {h.covered-h.hinted}/{data.total} {l('без подсказки','unassisted')}
        </Button>)}</div>}
      {current&&<div className="grid gap-3 sm:grid-cols-4 text-xs tabular-nums">
        {[[l('Кандидатов','Candidates'),current.candidates],[l('Отобрано','Selected'),current.accepted],
          [l('Вопросов с ответом','Prompts covered'),current.covered+'/'+data.total],
          [l('С подсказкой','With hint'),current.hinted]].map(([label,value])=>
          <div className="rounded-md bg-muted p-3" key={label}>{label}<div className="mt-1 text-lg font-semibold">{value}</div></div>)}
      </div>}
      <div className="text-xs text-muted-foreground break-all">
        {data.dataset?<p>SFT · {data.dataset}</p>:<p>{l('Ничего не прошло отбор. Проверьте формат ответов и критерий.','No examples passed. Inspect the responses and scoring rules.')}</p>}
        {current?.adapter&&<p>LoRA · loss {current.loss?.toFixed(4)} · {current.adapter}</p>}
        <p>{l('Журнал','Trace')} · {data.trace}</p>
      </div>
      {row&&<>
        <div className="flex items-center justify-between">
          <Button size="sm" variant="outline" disabled={!offset} onClick={()=>setOffset(offset-1)}>{l('Назад','Previous')}</Button>
          <span>{offset+1} / {data.total}</span>
          <Button size="sm" variant="outline" disabled={offset+1>=(data.total??0)} onClick={()=>setOffset(offset+1)}>{l('Далее','Next')}</Button>
        </div>
        <div className="whitespace-pre-wrap break-words text-sm"><strong>{row.prompt}</strong>
          <p className="mt-2 text-muted-foreground">{l('Эталон','Reference')} · {row.reference}</p></div>
        {row.candidates.map((item,i)=><details key={i} open={!item.reason} className="rounded-lg border p-3 text-sm">
          <summary className="cursor-pointer tabular-nums">#{i+1} · {item.total.toFixed(3)} · {item.reason?reasons[item.reason]:l('Принят','Accepted')} {item.hinted&&l('· с подсказкой','· hinted')}</summary>
          <p className="my-2 whitespace-pre-wrap break-words">{item.answer}</p>
          <p className="text-xs text-muted-foreground">{item.parts.map(p=>p.id+' '+p.contribution.toFixed(3)).join(' · ')}</p>
        </details>)}
      </>}
    </>}
  </CardContent></Card>
}
