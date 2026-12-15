import {useState,type Dispatch,type SetStateAction} from 'react'
import {useTranslation} from 'react-i18next'
import {useQuery} from '@tanstack/react-query'
import {api} from '@/api/client'
import type {SelectionConfig} from '@/api/endpoints/selection'
import {Button} from '@/components/ui/button'
import {Card,CardContent} from '@/components/ui/card'
import {Input} from '@/components/ui/input'
import {Select} from '@/components/ui/select'
import {ModelDownload} from '@/components/models/ModelDownload'
import {useTrainingStore} from '@/stores/trainingStore'
import {RewardLab} from '@/features/rewards/RewardLab'
import {PipelineDownload} from '@/features/training/PipelineDownload'
import {SelectionResults} from './SelectionResults'

type Draft=Partial<SelectionConfig>
const exact={terms:[{id:'exact_match',weight:1}]}

export function SelectionTab({draft,setDraft,launch}:{
  draft:Draft;setDraft:Dispatch<SetStateAction<Draft>>;launch:()=>void
}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const config=useTrainingStore(s=>s.config)
  const [editor,setEditor]=useState(false)
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [checked,setChecked]=useState<{key:string;rows:number;base_gib?:number;free_gib?:number}>()
  const [job,setJob]=useState('')
  const methods=useQuery({queryKey:['selection','methods'],queryFn:api.selectionMethods})
  const rewards=useQuery({queryKey:['training','rewards','llm'],queryFn:()=>api.trainingRewards('llm')})
  const jobs=useQuery({queryKey:['selection','jobs'],queryFn:api.selectionJobs})
  const c:SelectionConfig={method:'best_of_n',source:'file',dataset:config.dataset_path||'',
    model:config.base_model_path||config.model_path||'',threshold:1,recipe:exact,
    limit:100,n:4,temperature:.7,max_tokens:128,seed:42,device:'cuda',gpu:config.gpu_ids?.[0]??0,
    rounds:2,learning_rate:.0001,...draft}
  const star=c.method==='star',generate=c.source==='generate'
  const method=methods.data?.find(m=>m.id===c.method)
  const guide=method?.[ru?'ru':'en']
  const payload={...c,model:generate?c.model:'',recipe:star?exact:c.recipe}
  const key=JSON.stringify(payload)
  const ready=!!method&&!busy&&checked?.key===key
  function patch(change:Draft){
    setError('')
    setChecked(undefined)
    setDraft(old=>({...old,...change}))
  }
  async function submit(start:boolean){
    setBusy(true)
    setError('')
    try{
      if(start){
        const result=await api.startSelection(payload)
        setJob(result.id)
        void jobs.refetch()
      }else{
        setChecked(undefined)
        setChecked({key,...await api.checkSelection(payload)})
      }
    }catch(e){setError(String(e))}
    finally{setBusy(false)}
  }
  function number(field:keyof SelectionConfig,label:string,min:number,max:number,step:number|'any'=1){
    return <label className="space-y-1 text-xs">{label}
      <Input type="number" step={step} min={min} max={max} value={String(c[field])}
        onChange={e=>patch({[field]:Number(e.target.value)})}/>
    </label>
  }
  const id=job||jobs.data?.[0]||''
  const ids=[...new Set([id,...(jobs.data??[])])].filter(Boolean)
  return <div className="space-y-4">
    <fieldset className="min-w-0 space-y-4" disabled={busy}>
      <Card><CardContent className="space-y-3 pt-5">
        <div className="flex flex-wrap gap-2">{methods.data?.map(m=>
          <Button key={m.id} variant={m.id===c.method?'default':'outline'} aria-pressed={m.id===c.method}
            onClick={()=>patch({method:m.id,source:m.id==='star'?'generate':c.source})}>{m.label}</Button>)}</div>
        {methods.error&&<p role="alert">{String(methods.error)}</p>}
        {guide&&<>
          <p className="text-sm">{guide.use}</p>
          <code className="block rounded-md bg-muted p-3 text-xs">{guide.formula}</code>
          <p className="text-xs text-muted-foreground">{guide.experiment} {guide.diagnostic} <a className="underline" target="_blank" rel="noreferrer" href={'https://arxiv.org/abs/'+method?.paper}>arXiv ↗</a></p>
        </>}
      </CardContent></Card>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card><CardContent className="space-y-3 pt-5">
          <h3 className="font-semibold">{l('1. Источник ответов','1. Answer source')}</h3>
          <Select aria-label={l('Источник','Source')} value={c.source} disabled={star} onChange={e=>patch({source:e.target.value as SelectionConfig['source']})}
            options={[{value:'file',label:l('Готовые кандидаты','Saved candidates')},{value:'generate',label:l('Генерация локальной LLM','Generate with a local LLM')}]}/>
          <label className="block text-xs">{l('Файл JSONL','JSONL file')}<Input value={c.dataset} onChange={e=>patch({dataset:e.target.value})}/></label>
          <code className="block break-words text-xs text-muted-foreground">{generate?'{"prompt":"2 + 2 = ?","reference":"4"}':'{"prompt":"2 + 2 = ?","reference":"4","candidates":["3","4"]}'}</code>
          {generate&&<>
            <label className="block text-xs">{l('Чат-модель','Chat model')}<Input value={c.model} placeholder="org/model · /path/to/model" onChange={e=>patch({model:e.target.value})}/></label>
            {/^[\w.-]+\/[\w.-]+$/.test(c.model)&&<ModelDownload repoId={c.model} onReady={model=>patch({model})}/>}
            <div className="grid grid-cols-2 gap-3">
              <label className="text-xs">{l('Устройство','Device')}<Select value={c.device} options={[{value:'cuda',label:'CUDA'},{value:'cpu',label:'CPU'}]} onChange={e=>patch({device:e.target.value as SelectionConfig['device']})}/></label>
              {c.device==='cuda'&&number('gpu','GPU ID',0,255)}
              {number('n',l('Ответов на вопрос','Candidates per prompt'),1,32)}
              {number('max_tokens',l('Токенов ответа','Response tokens'),4,2048)}
              {number('temperature',l('Температура','Temperature'),.01,2,.01)}
              {number('seed','Seed',0,2147483647)}
            </div>
          </>}
        </CardContent></Card>
        <Card><CardContent className="space-y-3 pt-5">
          <h3 className="font-semibold">{l('2. Отбор и бюджет','2. Selection and budget')}</h3>
          {number('limit',l('Лимит вопросов','Prompt limit'),1,100000)}
          {star?<>
            {number('rounds',l('Раундов STaR','STaR rounds'),1,8)}
            {number('learning_rate',l('Скорость обучения LoRA','LoRA learning rate'),.00000001,.01,'any')}
            <p className="text-sm">{l('Нужны объяснение и точное совпадение после FINAL:. Каждый раунд обучает LoRA за одну эпоху.','Requires an explanation and exact match after FINAL:. Each round trains LoRA for one epoch.')}</p>
          </>:<>
            {number('threshold',l('Минимальная награда','Minimum reward'),-1e9,1e9,'any')}
            <div className="rounded-md bg-muted p-3 text-sm">{c.recipe.terms.map(t=><div key={t.id} className="flex justify-between"><span>{t.id} {t.param}</span><b>× {t.weight}</b></div>)}{c.recipe.neural&&' + Neural RM'}</div>
            <Button variant="outline" onClick={()=>setEditor(true)}>Reward Lab</Button>
            {editor&&<RewardLab localOnly kind="llm" choices={rewards.data??[]} primary="exact_match" recipe={c.recipe} close={()=>setEditor(false)}
              apply={recipe=>{patch({recipe});setEditor(false)}}/>}
          </>}
          {checked?.key===key&&<p className="text-sm" role="status">{checked.rows} {l('вопросов','prompts')}
            {generate&&' · '+l('до ','up to ')+checked.rows*c.n*(star?2*c.rounds:1)+l(' генераций',' samples')}
            {checked.base_gib!=null&&<span className="block text-xs text-muted-foreground">
              {l('Веса','Weights')} · {checked.base_gib} GiB / {checked.free_gib} GiB {l('свободно. Кеш, активации и LoRA требуют дополнительной памяти.','free. Cache, activations and LoRA require extra memory.')}
            </span>}</p>}
        </CardContent></Card>
      </div>
    </fieldset>
    {error&&<p role="alert" className="text-destructive break-words">{error}</p>}
    <div className="flex flex-wrap gap-2">
      <Button variant="outline" disabled={busy||!method||!c.dataset||(generate&&!c.model)} onClick={()=>submit(false)}>{busy?l('Подождите…','Working…'):l('Проверить данные','Check data')}</Button>
      <Button disabled={!ready} onClick={()=>submit(true)}>{l('Запустить отбор','Start selection')}</Button>
      <PipelineDownload kind="selection" config={payload} disabled={!ready}/>
    </div>
    {jobs.error&&<p role="alert">{String(jobs.error)}</p>}
    {id&&<>
      <label className="block text-xs">{l('История отбора','Selection history')}<Select value={id} onChange={e=>setJob(e.target.value)} options={ids.map(value=>({value,label:value}))}/></label>
      <SelectionResults key={id} id={id} launch={launch}/>
    </>}
  </div>
}
