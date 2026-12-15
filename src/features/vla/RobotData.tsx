import { useEffect, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { Bot, Database, Download, FolderOpen, Play, RefreshCw } from 'lucide-react'
import { api } from '@/api/client'
import type { RobotDemo } from '@/api/endpoints/vla'
import type { EnvironmentConfig, EnvironmentProbe } from '@/api/environment-types'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Card, CardContent } from '@/components/ui/card'

const tasks = [
  ['FetchReach-v4','Reach','Переместить захват к цели','Move the gripper to the target.'],
  ['FetchPush-v4','Push','Подтолкнуть блок к цели','Push the block to the target.'],
  ['FetchPickAndPlace-v4','Pick & Place','Поднять и перенести блок','Pick up the block and move it to the target.'],
  ['FetchSlide-v4','Slide','Отправить шайбу к цели','Slide the puck to the target.'],
]
const instructions: Record<string,string> = {
  'lerobot/pusht':'Push the T-shaped block onto the target.',
  'lerobot/aloha_sim_transfer_cube_human':'Transfer the cube between the two grippers.',
  'lerobot/aloha_sim_insertion_human':'Insert the peg into the socket.',
}
type Source = {id:string; title:string; instruction:string; dim:number; state:number; type:string; successes?:number; random?:boolean; episodes:number}
type Props = {job?:string; onJob?:(id:string)=>void; architecture:string; horizon:number; apply:(demo:RobotDemo)=>void; manual:()=>void}

function Frames({id}:{id:string}) {
  const preview=useQuery({queryKey:['robot-frame',id],queryFn:async()=>{
    if(id.startsWith('worlddata_')) return (await api.previewWorldDataset(id)).frames
    const blob=await api.environmentPreview(id)
    return new Promise<string[]>((resolve,reject)=>{
      const reader=new FileReader()
      reader.onload=()=>resolve([String(reader.result)])
      reader.onerror=()=>reject(reader.error)
      reader.readAsDataURL(blob)
    })
  }})
  if(preview.isError) return <p>Не удалось прочитать кадры.</p>
  return <div className="grid grid-cols-4 gap-2">{preview.data?.map((frame,i)=>
    <img key={i} className="rounded-lg border w-full aspect-square object-cover" alt={'Кадр '+(i+1)} src={frame}/>)}</div>
}

function Prepare({source,architecture,horizon,apply}:Props & {source:Source}) {
  const [instruction,setInstruction]=useState(source.instruction)
  const [only,setOnly]=useState(source.successes!==undefined)
  const [length,setLength]=useState(horizon)
  const [busy,setBusy]=useState(false)
  const [result,setResult]=useState<RobotDemo>()
  const [error,setError]=useState('')
  const standalone=['pi0','act','smolvla','openvla'].includes(architecture)
  const reason=standalone && source.type!=='continuous' ? 'Эта политика требует непрерывных действий.'
    : architecture==='openvla' && (source.dim!==7 || source.state!==0 || length!==1) ? 'OpenVLA требует одно 7D-действие без вектора состояния.'
    : ['smolvla','pi0'].includes(architecture) && (!source.state || source.state>32 || source.dim>32) ? 'Для этой политики нужны состояние и действие размерностью от 1 до 32.'
    : ''
  async function prepare(){
    setBusy(true);setError('');setResult(undefined)
    try { setResult(await api.buildRobotDemo({source:source.id,horizon:length,instruction,successful_only:only})) }
    catch(e){setError(String(e))}
    finally{setBusy(false)}
  }
  return <Card><CardContent className="p-5 space-y-4 text-sm">
    <div><h3 className="font-semibold">{source.title}</h3>
      <p className="text-xs text-muted-foreground mt-1">{source.episodes} эп. · состояние {source.state}D · {source.type==='continuous'?source.dim+'D действий':source.dim+' классов'} · {architecture}</p></div>
    <Frames id={source.id}/>
    {source.successes===0 && <p className="text-warning">Нет успешных эпизодов. Для обучения соберите другой набор или измените параметры среды.</p>}
    {source.random && <p className="text-warning">Случайные действия не показывают, как решить задачу. Используйте их для проверки пайплайна.</p>}
    <fieldset disabled={busy} onChange={()=>{setResult(undefined);setError('')}} className="space-y-3">
      {source.successes!==undefined && <label className="flex items-center gap-2"><input type="checkbox" checked={only} onChange={e=>setOnly(e.target.checked)}/>Только успешные эпизоды ({source.successes} из {source.episodes})</label>}
      <label className="block">Инструкция<Input value={instruction} onChange={e=>setInstruction(e.target.value)}/></label>
      {source.id.startsWith('environment_') && <p className="text-xs text-muted-foreground">Для Offline RL выберите одно действие на кадр. В JSONL попадут награда, следующее наблюдение и признак завершения.</p>}
      <label className="block">Действий на один кадр<Input type="number" min={1} max={256} value={length||''} onChange={e=>setLength(Number(e.target.value))}/></label>
    </fieldset>
    <p className="text-xs text-muted-foreground">Полные последовательности внутри эпизода. Короткие эпизоды пропускаются. Для SmolVLA и π0 длина должна совпадать с checkpoint.</p>
    {reason && <p role="alert" className="text-warning">{reason} Выберите другую политику или источник.</p>}
    {error && <p role="alert" className="text-destructive break-words">{error}</p>}
    {result ? <div className="space-y-3">
      <p>Обучение · {result.train} строк　Проверка · {result.validation}　Пропущено эпизодов · {result.skipped}</p>
      <Button className="w-full" onClick={()=>apply(result)}>Использовать в VLA</Button>
    </div> : <Button className="w-full" disabled={!!reason||busy||(only&&source.successes===0)||!instruction.trim()||!Number.isInteger(length)||length<1||length>256} onClick={prepare}>{busy?'Подготовка…':'Собрать демонстрации'}</Button>}
  </CardContent></Card>
}

export function RobotData(props:Props){
  const [mode,setMode]=useState('fetch')
  const [task,setTask]=useState(tasks[0])
  const [url,setUrl]=useState('http://127.0.0.1:8080')
  const [instruction,setInstruction]=useState('')
  const [policy,setPolicy]=useState<EnvironmentConfig['policy']>('expert')
  const [episodes,setEpisodes]=useState(6)
  const [steps,setSteps]=useState(50)
  const [seed,setSeed]=useState(42)
  const [dataset,setDataset]=useState('pusht')
  const [selected,setSelected]=useState(props.job??'')
  const [job,setJob]=useState(props.job??'')
  const [poll,setPoll]=useState(!!props.job)
  const [pending,setPending]=useState(false)
  const [error,setError]=useState('')
  const [probe,setProbe]=useState<{key:string;value:EnvironmentProbe}>()
  const catalog=useQuery({queryKey:['vla','catalog'],queryFn:api.worldDatasetCatalog})
  const local=useQuery({queryKey:['vla','local'],queryFn:api.worldDatasetLibrary,refetchInterval:poll?2500:false})
  const runs=useQuery({queryKey:['vla','collections'],queryFn:api.environmentJobs,refetchInterval:poll?1500:false})
  const imports=useQuery({queryKey:['vla','imports'],queryFn:api.worldDatasetJobs,refetchInterval:poll?1500:false})
  const connections=useQuery({queryKey:['vla','connections'],queryFn:api.environmentConnections})
  const hf=mode==='hub'
  const remote=mode==='http'
  const spec=catalog.data?.datasets?.find(d=>d.id===dataset)
  const config:EnvironmentConfig={name:remote?'HTTP · '+instruction.slice(0,60):task[0],adapter:remote?'http':'gymnasium',
    env_id:remote?'external':task[0],base_url:remote?url:'',episodes,max_steps:steps,seed,image_size:128,
    validation_fraction:.2,policy,instruction:remote?instruction:task[3]}
  const key=JSON.stringify(config)
  const checked=probe?.key===key?probe.value:undefined
  const sources:Source[]=[]
  for(const row of runs.data?.runs??[]){
    const r=row.result
    if(!r||row.running||r.stopped||!r.transitions)continue
    sources.push({id:row.run_id,title:row.config.name,instruction:row.config.instruction,dim:r.action_space.n??r.action_space.low!.length,
      state:r.state_dim,type:r.action_space.type,episodes:r.episodes,successes:r.successes,random:r.policy==='random'})
  }
  for(const d of local.data?.datasets??[])sources.push({id:d.id,title:d.name,instruction:instructions[d.repo_id]??'',dim:d.config.action_dim,
    state:d.config.state_dim,type:d.config.action_type,episodes:d.episodes})
  const source=sources.find(s=>s.id===selected)??(!selected?sources[0]:undefined)
  const run=runs.data?.runs?.find(r=>r.run_id===job)
  const download=imports.data?.jobs?.find(r=>r.run_id===job)
  const working=run?.running||download?.process_running
  const available=sources.some(s=>s.id===job)
  useEffect(()=>{
    if(!poll || working) return
    if(run || download?.error || download?.status==='stopped' || available)setPoll(false)
  },[poll,working,run,download,available])
  const bad=[episodes,steps,seed].some(n=>!Number.isInteger(n))||episodes<2||episodes>50||seed<0||seed>4294967295||
    (hf?(!spec||episodes>spec.episodes):steps<1||steps>2000||steps*episodes>10000||!config.instruction.trim()||(remote&&!url.trim()))
  async function handle(action:()=>Promise<void>){
    setError('');setPending(true)
    try{await action()}catch(e){setError(String(e))}finally{setPending(false)}
  }
  function start(){
    return handle(async()=>{
      const result=hf?await api.prepareWorldDataset({dataset_id:dataset,episodes,start_episode:0,max_frames:256,image_size:128,validation_fraction:.2,seed})
        :await api.collectEnvironment(config)
      setJob(result.run_id);props.onJob?.(result.run_id);setPoll(true);setSelected(result.run_id)
      await Promise.all([runs.refetch(),imports.refetch()])
    })
  }
  return <div className="space-y-4">
    <div className="flex flex-wrap gap-2 items-center">
      {([['fetch','MuJoCo · Fetch',Bot],['hub','LeRobot',Download],['http','HTTP',Play],['local','Мои данные',Database]] as const).map(([id,title,Icon])=>
        <Button key={id} size="sm" variant={mode===id?'default':'outline'} aria-pressed={mode===id} onClick={()=>{setMode(id);setError('')}}><Icon size={15}/>{title}</Button>)}
      <Button size="sm" variant="ghost" onClick={props.manual}><FolderOpen size={15}/>Свой JSONL</Button>
    </div>
    {(error||catalog.isError||runs.isError||imports.isError||local.isError)&&<p role="alert" className="text-sm text-destructive break-words">{error||'Не удалось загрузить каталог или историю. Проверьте backend.'}</p>}
    <div className="grid gap-4 items-start [grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr))]">
      {mode!=='local'||working ? <div className="space-y-4">
      {mode!=='local'&&<Card><CardContent className="space-y-4 p-5 text-sm">
        <h3 className="font-semibold">{hf?'Демонстрации из Hugging Face':remote?'Внешний симулятор':'Сбор траекторий · Gymnasium Robotics'}</h3>
        <fieldset disabled={pending} className="space-y-3">
        {hf?<><Select aria-label="LeRobot dataset" value={dataset} onChange={e=>setDataset(e.target.value)}
          options={(catalog.data?.datasets??[]).map(d=>({label:d.name,value:d.id}))}/>
          {spec&&<><p>{spec.description}</p><p className="text-xs text-muted-foreground">{spec.repo_id} · {spec.episodes} эп. · {spec.fps} FPS · {spec.action_dim}D · {spec.license}</p></>}
          <p className="text-xs text-muted-foreground">Первые 256 кадров каждого эпизода. Одна камера, 128 × 128. Файлы из кеша используются повторно.</p></>
        :remote?<>{!!connections.data?.connections?.some(c=>c.adapter==='http')&&<Select aria-label="Сохранённые подключения" value="" placeholder="Сохранённые подключения"
          options={connections.data.connections.filter(c=>c.adapter==='http').map(c=>({value:c.base_url,label:c.name}))} onChange={e=>setUrl(e.target.value)}/>}
          <label className="block">URL симулятора<Input value={url} onChange={e=>setUrl(e.target.value)}/></label>
          <label className="block">Задание<Input value={instruction} onChange={e=>setInstruction(e.target.value)}/></label>
          <p className="text-xs text-muted-foreground">Протокол Studio · POST /reset, /step и /close. Для демонстраций нужен expert_action. Подключайте только симуляторы.</p></>
        :<div className="grid grid-cols-2 gap-2">{tasks.map(t=><button key={t[0]} type="button" aria-pressed={task===t} onClick={()=>setTask(t)}
          className="rounded-lg border border-border text-left p-3 hover:bg-muted aria-pressed:border-primary aria-pressed:bg-primary/5">
          <strong>{t[1]}</strong><span className="block text-xs text-muted-foreground mt-1">{t[2]}</span></button>)}</div>}
        {!hf&&<Select aria-label="Источник действий" value={policy} onChange={e=>setPolicy(e.target.value as EnvironmentConfig['policy'])}
          options={[{value:'expert',label:remote?'Демонстрации · expert_action':'Сценарный контроллер'},{value:'random',label:'Случайные действия · диагностика'}]}/>}
        <div className="grid grid-cols-3 gap-2">
          <label>Эпизоды<Input type="number" min={2} max={50} value={episodes||''} onChange={e=>setEpisodes(+e.target.value)}/></label>
          {!hf&&<label>Шаги<Input type="number" min={1} max={2000} value={steps||''} onChange={e=>setSteps(+e.target.value)}/></label>}
          <label>Seed<Input type="number" min={0} value={seed} onChange={e=>setSeed(+e.target.value)}/></label>
        </div></fieldset>
        <p className="text-xs text-muted-foreground">20% эпизодов для проверки. {hf?'':'До 10 000 переходов. Сценарий не гарантирует успех.'}</p>
        {checked&&<p role="status" className="text-xs break-words">{checked.ready?'Среда готова · состояние '+checked.state_dim+'D · '+checked.frame_size?.join(' × '):checked.error}</p>}
        <div className="flex gap-2 flex-wrap">
          {!hf&&<Button variant="outline" disabled={pending||bad||!!working} onClick={()=>handle(async()=>setProbe({key,value:await api.probeEnvironment(config)}))}>Проверить среду</Button>}
          <Button disabled={pending||bad||!!working||(!hf&&!checked?.ready)} onClick={start}>{pending?'Подождите…':hf?'Скачать и подготовить':'Собрать траектории'}</Button>
        </div>
      </CardContent></Card>}

      {job&&<div className="text-sm rounded-lg border p-3 space-y-2 break-words" role="status">
        {run?.metrics.error||download?.error||[run?.metrics.status??download?.status??'Подготовка…',(run?.metrics.episodes??download?.completed_episodes??0)+' эп.'].join(' · ')}
        {working&&<Button size="sm" variant="outline" onClick={()=>handle(async()=>{if(run)await api.stopEnvironment(job);else await api.stopWorldDataset(job)})}>Остановить</Button>}
      </div>}
      </div> : null}
      <div className="space-y-3">
        <div className="flex gap-2 items-center"><h3 className="font-semibold text-sm grow">Библиотека · {sources.length}</h3>
          <Button variant="ghost" size="icon" aria-label="Обновить библиотеку" onClick={()=>{void runs.refetch();void local.refetch()}}><RefreshCw size={15}/></Button></div>
        {sources.length>0?<Select aria-label="Готовые демонстрации" value={source?.id??''} placeholder="Выберите источник"
          onChange={e=>setSelected(e.target.value)} options={sources.map(s=>({value:s.id,label:s.title+' · '+s.episodes+' эп. · '+s.id.slice(-6)}))}/>:null}
        {source?<Prepare key={[source.id,props.architecture,props.horizon].join('/')} {...props} source={source}/>:<div className="rounded-xl border border-dashed p-6 text-sm text-muted-foreground">
          {working?'Идёт подготовка эпизодов…':'Соберите траектории в симуляторе или загрузите демонстрации LeRobot. Здесь появятся кадры и настройки для обучения.'}</div>}
      </div>
    </div>
  </div>
}
