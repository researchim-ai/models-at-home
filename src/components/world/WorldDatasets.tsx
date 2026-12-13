import {useEffect,useRef,useState} from 'react'
import {useQuery} from '@tanstack/react-query'
import {useTranslation} from 'react-i18next'
import {Database,Download,Eye,Play,Square,Loader2,ExternalLink} from 'lucide-react'
import {api} from '@/api/client'
import type {WorldDatasetConfig} from '@/api/world-dataset-types'
import {Card,CardHeader,CardTitle,CardContent} from '@/components/ui/card'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'
import {Label} from '@/components/ui/label'
import {Select} from '@/components/ui/select'

export function WorldDatasets({onUse,onDemo,demoReady}:{onUse:(c:WorldDatasetConfig)=>void;onDemo:()=>void;demoReady:boolean}){
  const {i18n}=useTranslation();const ru=i18n.language.startsWith('ru');const t=(r:string,e:string)=>ru?r:e
  const catalog=useQuery({queryKey:['world','datasets','catalog'],queryFn:api.worldDatasetCatalog})
  const local=useQuery({queryKey:['world','datasets','local'],queryFn:api.worldDatasetLibrary})
  const jobs=useQuery({queryKey:['world','datasets','jobs'],queryFn:api.worldDatasetJobs,refetchInterval:1500})
  const [selected,setSelected]=useState('pusht'),[observed,setObserved]=useState<string|null>(null)
  const [options,setOptions]=useState({episodes:5,start_episode:0,max_frames:128,image_size:64,validation_fraction:.2,seed:42})
  const [busy,setBusy]=useState(false),[error,setError]=useState(''),[previewId,setPreviewId]=useState<string|null>(null)
  const preset=catalog.data?.datasets?.find(d=>d.id===selected)
  const active=jobs.data?.jobs?.find(j=>j.process_running)
  const job=jobs.data?.jobs?.find(j=>j.run_id===(observed??active?.run_id))
  const done=job?.status==='completed'&&job.dataset
  const alive=useRef(true);useEffect(()=>{alive.current=true;return()=>{alive.current=false}},[])
  useEffect(()=>{if(done)void local.refetch()},[job?.run_id,job?.status])
  const previewPanel=useRef<HTMLDivElement>(null)
  const preview=useQuery({queryKey:['world','datasets','preview',previewId],queryFn:()=>api.previewWorldDataset(previewId!),enabled:!!previewId})
  useEffect(()=>{if(preview.data&&previewId)previewPanel.current?.scrollIntoView?.({behavior:'smooth',block:'start'})},[previewId,preview.data])
  const maxEpisodes=preset?Math.min(50,preset.episodes-options.start_episode):50
  const valid=!!preset&&options.episodes>=2&&options.episodes<=maxEpisodes&&options.start_episode>=0&&options.max_frames>=5&&options.max_frames<=2048&&options.validation_fraction>0&&options.validation_fraction<1
  async function prepare(){
    if(!valid||busy||active)return
    setBusy(true);setError('')
    try{const result=await api.prepareWorldDataset({dataset_id:selected,...options});if(alive.current){setObserved(result.run_id);await jobs.refetch()}}
    catch(e){if(alive.current)setError(String(e))}finally{if(alive.current)setBusy(false)}
  }
  async function stop(){if(!active)return;setBusy(true);try{await api.stopWorldDataset(active.run_id);await jobs.refetch()}catch(e){setError(String(e))}finally{if(alive.current)setBusy(false)}}
  const number=(field:'episodes'|'start_episode'|'max_frames'|'seed',label:string,min:number,max:number)=><Label className="block space-y-1 text-xs" key={field}>{label}<Input aria-label={label} type="number" min={min} max={max} value={options[field]} onChange={e=>setOptions(v=>({...v,[field]:Math.trunc(Number(e.target.value))}))}/></Label>
  const status=(value:string)=>({initializing:t('Подготовка запуска','Initializing'),downloading:t('Скачивание исходных файлов','Downloading source files'),converting:t('Извлечение кадров и сборка эпизодов','Decoding frames and building episodes'),completed:t('Датасет готов','Dataset ready'),error:t('Ошибка подготовки','Preparation failed'),stopped:t('Подготовка остановлена','Preparation stopped')})[value]??value
  return <div className="space-y-6">
    <div className="flex flex-wrap items-start justify-between gap-3"><div className="space-y-2"><h2 className="text-lg font-semibold flex items-center gap-2"><Database className="h-5 w-5"/>{t('Датасеты для World Models','World-model datasets')}</h2><p className="max-w-3xl text-sm text-muted-foreground">{t('Выберите набор, скачайте несколько эпизодов и посмотрите кадры и действия. Студия подготовит train/validation и передаст настройки в обучение.','Choose a dataset, download a few episodes and inspect frames and actions. Studio prepares train/validation files and transfers their settings to training.')}</p></div><Button variant="outline" disabled={!demoReady} onClick={onDemo}>{t('Попробовать на синтетическом примере','Try a synthetic example')}</Button></div>
    <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_360px]">
      <Card><CardHeader><CardTitle>{t('Каталог датасетов','Dataset catalog')}</CardTitle></CardHeader><CardContent className="space-y-3">
        {catalog.isLoading&&<p className="text-sm">{t('Загружаю каталог…','Loading catalog…')}</p>}
        {catalog.isError&&<p role="alert" className="text-sm text-destructive">{t('Каталог недоступен. Проверьте backend.','Catalog unavailable. Check the backend.')}</p>}
        {(catalog.data?.datasets??[]).map(d=><button key={d.id} type="button" aria-pressed={d.id===selected} onClick={()=>{setSelected(d.id);setOptions(v=>({...v,start_episode:0,episodes:Math.min(v.episodes,d.episodes)}))}} className={`w-full text-left rounded-lg border p-4 space-y-2 transition-colors hover:bg-muted/40 ${d.id===selected?'border-primary bg-primary/5':'border-border'}`}>
          <div className="flex justify-between gap-3"><span className="font-semibold text-sm">{d.name}</span><span className="text-xs text-muted-foreground">{d.domain}</span></div>
          <p className="text-xs leading-relaxed text-muted-foreground">{ru?d.description:d.description_en??d.description}</p>
          <p className="text-xs">{d.episodes} {t('эпизодов','episodes')} · {d.fps} FPS · {d.resolution.join('×')} · action {d.action_dim}D · state {d.state_dim}D</p>
          <p className="text-[11px] text-muted-foreground break-all">{d.repo_id} · {d.license} · LeRobot v2.1</p>
        </button>)}
      </CardContent></Card>
      <Card><CardHeader><CardTitle>{t('Скачать и подготовить','Download and prepare')}</CardTitle></CardHeader><CardContent className="space-y-4">
        <p className="text-sm font-medium">{preset?.name??'—'}</p>
        {preset&&<a href={preset.source} target="_blank" rel="noreferrer" className="text-xs text-primary inline-flex gap-1 items-center" onClick={e=>{if(window.electronAPI){e.preventDefault();void window.electronAPI.shell.openExternal(preset.source)}}}><ExternalLink className="h-3 w-3"/>{t('Источник и лицензия','Source and license')}</a>}
        <div className="grid grid-cols-2 gap-3">{number('episodes',t('Число эпизодов','Episode count'),2,Math.max(2,maxEpisodes))}{number('start_episode',t('Первый эпизод','First episode'),0,Math.max(0,(preset?.episodes??2)-2))}{number('max_frames',t('Макс. кадров на эпизод','Max frames per episode'),5,2048)}{number('seed',t('Seed разделения','Split seed'),0,2**32-1)}</div>
        <div className="grid grid-cols-2 gap-3"><Label className="space-y-1 text-xs">{t('Размер кадров','Frame size')}<Select aria-label="Dataset frame size" value={String(options.image_size)} options={[32,64,128].map(n=>({value:String(n),label:`${n} × ${n}`}))} onChange={e=>setOptions(v=>({...v,image_size:Number(e.target.value)}))}/></Label><Label className="space-y-1 text-xs">Validation<Select aria-label="Dataset validation fraction" value={String(options.validation_fraction)} options={[.1,.2,.3].map(n=>({value:String(n),label:`${n*100}%`}))} onChange={e=>setOptions(v=>({...v,validation_fraction:Number(e.target.value)}))}/></Label></div>
        <p className="text-xs text-muted-foreground">{t('Скачаются только выбранные эпизоды и камера. Лимит кадров ограничивает извлечение PNG; исходное видео каждого эпизода скачивается целиком.','Only selected episodes and one camera are downloaded. The frame limit bounds PNG extraction; each selected episode video is downloaded in full.')}</p>
        <p className="text-xs text-muted-foreground">{t('Разделение по целым эпизодам. Последнее действие без следующего наблюдения отбрасывается. Размерности действий и состояний сохраняются.','Splits use whole episodes. The last action without a successor observation is dropped. Action and state dimensions are preserved.')}</p>
        <Button className="w-full" disabled={!valid||busy||!!active} onClick={prepare}>{busy?<Loader2 className="h-4 w-4 animate-spin"/>:<Download className="h-4 w-4"/>}{t('Скачать и подготовить','Download and prepare')}</Button>
        {error&&<p role="alert" className="text-xs text-destructive whitespace-pre-wrap">{error}</p>}
        {job&&<div className="rounded border border-border p-3 space-y-2 text-xs"><p role="status" className="font-medium">{status(job.status)}</p><p>{catalog.data?.datasets?.find(d=>d.id===job.dataset_id)?.name??job.dataset?.name}</p><progress className="w-full accent-primary" aria-label={t('Подготовка эпизодов','Episode preparation')} max={job.total_episodes||1} value={job.completed_episodes??0}/><p>{job.completed_episodes??0}/{job.total_episodes??0} {t('эпизодов','episodes')} · {job.frames??0} {t('кадров','frames')}</p><p className="break-all text-muted-foreground">{job.current_file}</p>{job.error&&<p role="alert" className="text-destructive whitespace-pre-wrap">{job.error}</p>}{active&&<Button size="sm" variant="outline" onClick={stop} disabled={busy}><Square className="h-3 w-3"/>{t('Остановить подготовку','Stop preparation')}</Button>}{done&&<Button size="sm" onClick={()=>onUse(done.config)}><Play className="h-3 w-3"/>{t('Использовать для обучения','Use for training')}</Button>}</div>}
        <p className="text-[11px] text-muted-foreground">{t('Готовит данные для Native Latent GRU / RSSM. Это не импорт в trainer DIAMOND или Cosmos.','Prepares data for Native Latent GRU / RSSM, not a DIAMOND or Cosmos training adapter.')}</p>
      </CardContent></Card>
    </div>
    <Card><CardHeader><CardTitle>{t('Локальные датасеты','Local datasets')}</CardTitle></CardHeader><CardContent className="space-y-3">
      {local.isError&&<p role="alert" className="text-sm text-destructive">{t('Не удалось прочитать библиотеку.','Could not read the library.')}</p>}
      {!local.isLoading&&!local.data?.datasets?.length&&<p className="text-sm text-muted-foreground">{t('Здесь появятся подготовленные эпизоды с train/validation и настройками модели. Собственный JSONL можно указать в разделе обучения; его схема описана во вкладке «Формат эпизодов».','Prepared episodes, train/validation splits and model settings will appear here. Custom JSONL paths can be entered in Training; see Episode format for the schema.')}</p>}
      {(local.data?.datasets??[]).map(d=><div key={d.id} className="flex flex-wrap gap-3 items-center justify-between rounded-lg bg-muted/40 p-4"><div className="space-y-1 min-w-0"><p className="text-sm font-medium">{d.name} <span className="text-xs font-normal text-muted-foreground">{d.train_episodes} train / {d.validation_episodes} validation · {d.frames} {t('кадров','frames')}</span></p><p className="text-xs text-muted-foreground break-all">{d.config.dataset_path}</p><p className="text-xs">action {d.config.action_dim}D · state {d.config.state_dim}D · {d.config.image_size}×{d.config.image_size} · {d.fps} FPS</p></div><div className="flex flex-wrap gap-2"><Button size="sm" variant="outline" onClick={()=>setPreviewId(d.id)}><Eye className="h-3 w-3"/>{t('Предпросмотр','Preview')}</Button><Button size="sm" onClick={()=>onUse(d.config)}><Play className="h-3 w-3"/>{t('Использовать для обучения','Use for training')}</Button></div></div>)}
    </CardContent></Card>
    {previewId&&<Card ref={previewPanel}><CardHeader><CardTitle>{t('Кадры и переходы','Frames and transitions')}</CardTitle></CardHeader><CardContent className="space-y-3">{preview.isLoading&&<p>{t('Загружаю предпросмотр…','Loading preview…')}</p>}{preview.isError&&<p role="alert" className="text-destructive">{t('Предпросмотр недоступен. Проверьте файлы кадров.','Preview unavailable. Check the frame files.')}</p>}{preview.data&&<><p className="text-xs text-muted-foreground break-all">{preview.data.episode_id} · {preview.data.transitions} {t('переходов','transitions')}</p><div className="grid grid-cols-2 sm:grid-cols-4 gap-3">{preview.data.frames.map((src,i)=><figure key={i} className="space-y-2"><img className="w-full rounded bg-muted aspect-square object-contain" src={src} alt={`${t('Кадр','Frame')} ${i}`}/><figcaption className="text-xs text-muted-foreground">t={i}{i<preview.data!.actions.length&&<pre className="whitespace-pre-wrap break-all">a={JSON.stringify(preview.data!.actions[i])}</pre>}</figcaption></figure>)}</div><details className="text-xs"><summary>{t('Состояния, награды и завершения','States, rewards and terminals')}</summary><pre className="bg-muted rounded p-3 overflow-auto">{JSON.stringify({states:preview.data.states,rewards:preview.data.rewards,dones:preview.data.dones},null,2)}</pre></details></>}</CardContent></Card>}
  </div>
}
