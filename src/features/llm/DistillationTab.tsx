import {useState, type Dispatch, type SetStateAction} from 'react'
import {useTranslation} from 'react-i18next'
import {useQuery} from '@tanstack/react-query'
import {api} from '@/api/client'
import {useTrainingRun} from '@/api/hooks'
import {useTrainingStore} from '@/stores/trainingStore'
import {PipelineDownload} from '@/features/training/PipelineDownload'
import {ModelDownload} from '@/components/models/ModelDownload'
import {Card,CardContent} from '@/components/ui/card'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'
import {Select} from '@/components/ui/select'

const defaults = {
  student:'',teacher:'',dataset:'',method:'logit_kd',device:'cuda',gpu:0,tuning:'lora',
  max_steps:50,learning_rate:.0001,temperature:1,mix:.2,max_new_tokens:32,context:512,seed:42,
}
export type Draft = Partial<typeof defaults>

export function DistillationTab({draft,setDraft,monitor}:{
  draft:Draft; setDraft:Dispatch<SetStateAction<Draft>>; monitor:()=>void
}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const {config,activeRunId,setActiveRunId}=useTrainingStore()
  const {data:run}=useTrainingRun(activeRunId)
  const methods=useQuery({queryKey:['distillation','methods'],queryFn:api.distillationMethods})
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  const [checked,setChecked]=useState<{key:string;rows:number;device:string;vocab:number;base_gib:number;free_gib:number}>()
  const c={...defaults,student:config.base_model_path||config.model_path||'',dataset:config.dataset_path||'',
    gpu:config.gpu_ids?.[0]??0,...draft}
  const method=methods.data?.find(m=>m.id===c.method)
  const guide=method?.[ru?'ru':'en']
  const key=JSON.stringify(c)
  const valid=!!(method && c.student && c.teacher && c.student!==c.teacher && c.dataset)
  const running=!!activeRunId && (run?.process_running??!run)
  const patch=(value:Draft)=>{
    setChecked(undefined)
    setError('')
    setDraft(old=>({...old,...value}))
  }
  async function submit(start:boolean){
    setBusy(true)
    setError('')
    try{
      if(start){
        const result=await api.startDistillation(c)
        setActiveRunId(result.run_id)
        monitor()
      }else{
        setChecked(undefined)
        setChecked({key,...await api.checkDistillation(c)})
      }
    }catch(e){setError(String(e))}
    finally{setBusy(false)}
  }
  function number(field:keyof typeof defaults,label:string,min:number,max:number,step=1){
    return <label className="space-y-1 text-xs">{label}
      <Input type="number" min={min} max={max} step={step} value={c[field]} onChange={e=>patch({[field]:Number(e.target.value)})}/>
    </label>
  }
  return <div className="space-y-4">
    <Card><CardContent className="space-y-3 pt-5">
      <div className="flex flex-wrap gap-2">{methods.data?.map(m=>
        <Button key={m.id} disabled={busy} aria-pressed={m.id===c.method} variant={m.id===c.method?'default':'outline'}
          onClick={()=>patch({method:m.id})}>{m.label}</Button>)}</div>
      {methods.error && <p role="alert">{String(methods.error)}</p>}
      {guide && <div className="space-y-2 text-sm">
        <p>{guide.use}</p>
        <code className="block rounded-md bg-muted p-3 break-words">{guide.formula}</code>
        <p className="text-muted-foreground">{guide.experiment} {guide.diagnostic} <a className="underline" target="_blank" rel="noreferrer" href={'https://arxiv.org/abs/'+method?.paper}>arXiv ↗</a></p>
      </div>}
    </CardContent></Card>
    <fieldset disabled={busy} className="min-w-0 space-y-4">
      <Card><CardContent className="space-y-3 pt-5">
        <h3 className="font-semibold">{l('1. Пара моделей','1. Model pair')}</h3>
        <Button size="sm" variant="outline" onClick={()=>patch({
          teacher:'Qwen/Qwen2.5-3B-Instruct',student:'Qwen/Qwen2.5-1.5B-Instruct',tuning:'lora'
        })}>{l('Выбрать пару','Use pair')} · Qwen2.5 Instruct 3B → 1.5B · LoRA</Button>
        <div className="grid gap-4 lg:grid-cols-2">{(['teacher','student'] as const).map(field=>
          <div className="min-w-0 space-y-2" key={field}>
            <label className="text-sm">{field==='teacher'?l('Учитель · заморожен','Teacher · frozen'):l('Ученик · обучается','Student · trainable')}
              <Input value={c[field]} placeholder="org/model · /path/to/model" onChange={e=>patch({[field]:e.target.value})}/>
            </label>
            {/^[\w.-]+\/[\w.-]+$/.test(c[field]) && <ModelDownload repoId={c[field]} onReady={path=>patch({[field]:path})}/>}
          </div>)}</div>
        <p className="text-xs text-muted-foreground">{l('Обе модели должны помещаться на одном устройстве. Нужны одинаковые токенизаторы и веса safetensors без квантизации.','Both models must fit on one device. Use identical tokenizers and unquantized safetensors weights.')}</p>
      </CardContent></Card>
      <Card><CardContent className="space-y-3 pt-5">
        <h3 className="font-semibold">{l('2. Данные и обучение','2. Data and training')}</h3>
        <label className="text-sm">{l('Файл JSONL','JSONL file')}<Input value={c.dataset} placeholder="/data/train.jsonl" onChange={e=>patch({dataset:e.target.value})}/></label>
        <code className="block text-xs text-muted-foreground">{c.method==='logit_kd'?'{"prompt":"2 + 2 =","response":" 4"}':'{"prompt":"2 + 2 ="}'}</code>
        <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
          <label className="space-y-1 text-xs">{l('Веса ученика','Student weights')}<Select value={c.tuning} options={[{label:'LoRA · r=8',value:'lora'},{label:'Full',value:'full'}]} onChange={e=>patch({tuning:e.target.value})}/></label>
          <label className="space-y-1 text-xs">{l('Устройство','Device')}<Select value={c.device} options={[{label:'CUDA',value:'cuda'},{label:'CPU',value:'cpu'}]} onChange={e=>patch({device:e.target.value})}/></label>
          {c.device==='cuda'&&number('gpu','GPU ID',0,255)}
          {number('max_steps',l('Шаги','Steps'),1,100000)}
          {number('learning_rate',l('Скорость обучения','Learning rate'),.00000001,.01,.00000001)}
          {number('context',l('Контекст','Context'),2,8192)}
          {number('seed','Seed',0,2147483647)}
          {c.method==='logit_kd'?number('temperature',l('Температура','Temperature'),.25,10,.05):number('max_new_tokens',l('Токенов ответа','Response tokens'),1,512)}
          {c.method==='minillm'&&number('mix',l('Доля учителя','Teacher fraction'),0,.9,.05)}
        </div>
      </CardContent></Card>
    </fieldset>
    {checked?.key===key && <p role="status" className="text-sm">{checked.device} · {checked.rows} {l('примеров','examples')} · {checked.vocab} {l('токенов в словаре','vocabulary entries')}. {l('Оценка базовой памяти','Base memory estimate')} {checked.base_gib} GiB / {checked.free_gib} GiB {l('свободно. Активации, кеш и адаптеры добавят расход.','available. Activations, cache and adapters require additional memory.')}</p>}
    {error && <p role="alert" className="text-destructive break-words">{error}</p>}
    <div className="flex flex-wrap gap-2">
      <Button variant="outline" disabled={!valid||busy} onClick={()=>submit(false)}>{busy?l('Подождите…','Working…'):l('Проверить настройки','Check settings')}</Button>
      <Button disabled={busy||running||!valid||checked?.key!==key} onClick={()=>submit(true)}>{l('Запустить дистилляцию','Start distillation')}</Button>
      <PipelineDownload kind="distillation" config={c} disabled={busy||checked?.key!==key}/>
    </div>
  </div>
}
