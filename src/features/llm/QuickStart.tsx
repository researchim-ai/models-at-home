import { useState, type Dispatch, type SetStateAction } from 'react'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { BookOpenCheck, FileText, FolderOpen, MessageSquare, Play, RefreshCw, SlidersHorizontal, Sparkles } from 'lucide-react'
import { api } from '@/api/client'
import { ApiError } from '@/api/transport'
import type { QuickPlan, QuickRecipe, QuickRequest } from '@/api/endpoints/training'
import { useDatasets, useGpuInfo, useModels, useTrainedModels, useTrainingRun } from '@/api/hooks'
import { useCopy } from '@/components/lab/Common'
import { Button } from '@/components/ui/button'
import { PipelineDownload } from '@/features/training/PipelineDownload'
import { formatDuration, formatNumber } from '@/lib/utils'
import { useTrainingStore } from '@/stores/trainingStore'
import { isDiffusionModel } from './modelKind'
import './quick-start.css'

export interface QuickDraft {
  recipe: QuickRecipe
  paths: Partial<Record<QuickRecipe, string>>
  model?: string
  steps: number
  gpu: number | null
}

export function useReasons():Record<string,string> {
  const c = useCopy()
  return {
    model:c('Выберите папку модели с config.json.','Select a model folder containing config.json.'),
    architecture:c('Нужна текстовая модель без квантизации с поддержкой LoRA. Для других моделей откройте «Исследование».','Choose an unquantized text model with supported LoRA layers. Try Research for other models.'),
    weights:c('Проверьте, все ли файлы model*.safetensors скачаны.','Check that all model*.safetensors files have downloaded.'),
    tokenizer:c('В папке модели нет токенизатора. Скачайте его вместе с весами.','The tokenizer is missing. Download it alongside the weights.'),
    context:c('Выберите модель с контекстом от 256 токенов.','Choose a model supporting at least 256 tokens.'),
    gpu:c('Нужна доступная видеокарта NVIDIA. Проверьте драйвер и выбор устройства.','An NVIDIA GPU is required. Check the driver and device selection.'),
    memory:c('Мало свободной видеопамяти. Закройте другие задачи или выберите модель поменьше.','Free some GPU memory or choose a smaller model.'),
    disk:c('Освободите место в рабочей папке для адаптера и контрольной точки.','Free space in the workspace for the adapter and checkpoint.'),
    dataset:c('Укажите путь к существующему файлу .jsonl.','Select an existing .jsonl file.'),
    json:c('Некорректный JSON. В каждой строке должен быть один объект.','Invalid JSON. Use one object per line.'),
    chat:c('В messages нужны текстовые сообщения. Завершите диалог парой user и assistant.','Use text messages in messages. End with a user and assistant pair.'),
    instruct:c('Заполните текстовые поля instruction и output.','Provide text in instruction and output.'),
    grpo:c('Укажите prompt и эталонный answer в каждой строке.','Include a prompt and a reference answer in each row.'),
    empty:c('Файл пуст. Попробуйте учебный пример.','Empty file. Try the sample data.'),
    text_only:c('Для этого режима нужны текстовые примеры без изображений и инструментов.','Use text examples without images or tools.'),
    large_row:c('Строка больше 1 МиБ. Разделите её на несколько примеров.','A row exceeds 1 MiB. Split it into shorter examples.'),
    changed:c('План изменился. Проверьте параметры ещё раз перед запуском.','The plan has changed. Check settings again before starting.'),
  }
}

export function Source({model=false, items, path, change, label}:{
  model?:boolean; items:{path:string; name:string}[]; path:string; change:(path:string)=>void; label:string
}) {
  const c = useCopy()
  const [manual,setManual] = useState(false)
  const [error,setError] = useState('')
  const known = items.some(item=>item.path===path)
  const dialog = window.electronAPI?.dialog
  async function pick() {
    setError('')
    try {
      const result = await (model ? dialog!.pickDirectory() : dialog!.pickFile([{name:'JSONL', extensions:['jsonl']}]))
      if (!result.canceled && result.filePaths[0]) change(result.filePaths[0])
    } catch (e) { setError(String(e)) }
  }
  return <div>
    <div className="qs-row">
      <select aria-label={label} value={path} title={path} onChange={e=>{setManual(false);change(e.target.value)}}>
        <option value="">{c('Выберите из библиотеки','Select from library')}</option>
        {!known && path && <option value={path}>{path.split(/[\\/]/).pop()}</option>}
        {items.map(item=><option key={item.path} title={item.path} value={item.path}>{item.name}</option>)}
      </select>
      {dialog && <Button variant="outline" aria-label={c('Выбрать на диске','Browse disk')} onClick={pick}><FolderOpen size={16}/></Button>}
      <Button variant="outline" aria-expanded={manual} onClick={()=>setManual(!manual)}>{c('Путь','Path')}</Button>
    </div>
    {manual && <input autoFocus aria-label={label+' '+c('путь','path')} className="mt-2" placeholder={model?'/models/Qwen':'/datasets/train.jsonl'}
      value={path} onChange={e=>change(e.target.value)}/>}
    {error && <p role="alert">{error}</p>}
  </div>
}

function Summary({plan}:{plan:QuickPlan}) {
  const c = useCopy()
  const {config, gpu, memory:[low,high]} = plan
  const width = (value:number) => Math.min(100,100*value/Math.max(.01,gpu.free))+'%'
  return <>
    <div className="qs-meter">
      <div className="qs-row justify-between"><strong>{gpu.name}</strong><span>GPU {gpu.id}</span></div>
      <p>{c('Потребуется','Estimated')} <b>{low}–{high} GiB</b> · {c('свободно','free')} {gpu.free} GiB</p>
      <div aria-hidden="true" className="qs-track"><div style={{width:width(high)}}/><b style={{width:width(low)}}/></div>
      <small>{config.tuning_method==='qlora'
        ? c('Выбрана QLoRA 4 бит. Для LoRA нужно до ','Selected 4-bit QLoRA. LoRA needs up to ')+plan.lora_memory[1]+' GiB.'
        : c('Оценка пика VRAM. Другие процессы могут занять память.','Peak VRAM estimate. Other processes can consume memory.')}</small>
    </div>
    <dl>
      <div><dt>{c('Адаптер','Adapter')}</dt><dd>{config.tuning_method==='qlora'?'QLoRA':'LoRA'} · r8 · {config.mixed_precision}</dd></div>
      <div><dt>{c('Параметры','Parameters')}</dt><dd>{formatNumber(plan.params)}</dd></div>
      <div><dt>{c('Резерв на диске','Disk budget')}</dt><dd>{plan.disk} GiB{plan.disk_free!==null && ' / '+plan.disk_free.toFixed(1)+' GiB'}</dd></div>
      <div><dt>{c('Время обучения','Training time')}</dt><dd>{plan.seconds?'≈ '+formatDuration(plan.seconds):c('Нет замеров','No measurements')}</dd></div>
    </dl>
    <small>{plan.seconds?c('По похожему запуску без учёта загрузки модели.','Based on a similar run, excluding model loading.'):
      c('После первого прогона от трёх шагов появится оценка для этих настроек.','Run at least three steps to estimate time for this setup.')}</small>
  </>
}
export function QuickStart({draft, setDraft, navigate, research}:{
  draft:QuickDraft; setDraft:Dispatch<SetStateAction<QuickDraft>>; navigate:(tab:string)=>void; research:()=>void
}) {
  const c = useCopy()
  const reasons = useReasons()
  const cache = useQueryClient()
  const store = useTrainingStore()
  const {data:run} = useTrainingRun(store.activeRunId)
  const running = !!store.activeRunId && (run?.process_running ?? !['completed','error','stopped','unknown'].includes(run?.status ?? 'initializing'))
  const local = useModels()
  const trained = useTrainedModels()
  const files = useDatasets()
  const devices = useGpuInfo()
  const models = [...(local.data?.models ?? []), ...(trained.data?.models ?? [])]
    .filter((m,i,items)=>m.type!=='lora' && !isDiffusionModel(m) && !m.path.toLowerCase().endsWith('.gguf') && items.findIndex(x=>x.path===m.path)===i)
  const datasets = files.data?.datasets.filter(f=>f.path.toLowerCase().endsWith('.jsonl')) ?? []
  const {recipe, steps, gpu} = draft
  const model = draft.model ?? (store.config.base_model_path || store.config.model_path || '')
  const dataset = draft.paths[recipe] ?? ''
  const body:QuickRequest = {recipe, steps, gpu, model_path:model.trim(), dataset_path:dataset.trim()}
  const ready = !!body.model_path && !!body.dataset_path
  const check = useQuery({
    queryKey:['quick-plan',body], enabled:ready, refetchOnWindowFocus:false, retry:false, staleTime:0,
    queryFn:async ({signal})=>{
      // Avoid scanning shards after every keystroke when typing an absolute path.
      await new Promise(resolve=>setTimeout(resolve,250))
      return api.quickPlan(body,signal)
    },
  })
  const review = ready && !check.error && !check.isFetching ? check.data : undefined
  const plan = review && 'config' in review ? review : undefined
  const start = useMutation({
    mutationFn:api.quickStart,
    onSuccess:({run_id})=>{
      store.setActiveRunId(run_id)
      void cache.invalidateQueries({queryKey:['training','runs']})
      navigate('monitoring')
    },
  })
  const demo = useMutation({
    mutationFn:api.quickExample,
    onSuccess:({path},key)=>{
      setDraft(prev=>({...prev,paths:{...prev.paths,[key]:path}}))
      void cache.invalidateQueries({queryKey:['datasets','local']})
    },
  })
  const update = (patch:Partial<QuickDraft>)=>{
    start.reset()
    demo.reset()
    setDraft(prev=>({...prev,...patch}))
  }
  const problem = start.error ?? demo.error ?? check.error
  const issue = problem instanceof ApiError && problem.status===409 ? problem.message : review?.issue
  const line = review && 'line' in review ? review.line : undefined
  const blocked = !plan || !!issue || start.isPending || demo.isPending || running
  function apply(config:QuickPlan['config']) {
    store.resetConfig()
    store.setStage(config.stage)
    store.updateConfig(config)
    research()
  }
  const choices = [
    {key:'chat', icon:MessageSquare, title:c('Диалоги','Chat'),hint:c('Научить модель отвечать на примерах переписки.','Teach the model how to reply using conversations.')},
    {key:'instruct', icon:FileText, title:c('Инструкции','Instructions'),hint:c('Показать задачу и образец готового ответа.','Pair each instruction with a worked answer.')},
    {key:'grpo', icon:BookOpenCheck, title:c('Задачи с ответом','Exact answers'),hint:c('Сравнить четыре ответа с эталоном и поощрить точные.','Score four attempts against a known answer.')},
  ] as const
  return <div className="quick-start">
    <fieldset disabled={start.isPending || demo.isPending} className="min-w-0">
      <legend className="sr-only">{c('Как будем обучать модель?','How would you like to train?')}</legend>
      <div className="qs-recipes">
        {choices.map(({key, icon:Icon, title, hint})=><button type="button" key={key} aria-pressed={recipe===key} onClick={()=>update({recipe:key})}>
          <div className="qs-row"><Icon size={17}/><strong>{title}</strong><b>{key==='grpo'?'GRPO':'SFT'}</b></div>
          <p>{hint}</p>
        </button>)}
      </div>
      <div className="qs-grid">
        <section>
          <div className="qs-row justify-between">
            <h2>{c('Модель','Model')}</h2>
            <Button variant="ghost" size="sm" onClick={()=>navigate('models')}>{c('Библиотека моделей','Model library')}</Button>
          </div>
          <Source model label={c('Локальная модель','Local model')} items={models} path={model} change={model=>update({model})}/>
          <small>{c('Папка с полной текстовой моделью Hugging Face и весами safetensors.','A full Hugging Face text model folder with safetensors weights.')}</small>
          <hr/>
          <div className="qs-row justify-between">
            <h2>{c('Данные','Data')}</h2>
            <Button variant="outline" size="sm" onClick={()=>{start.reset();demo.mutate(recipe)}}><Sparkles size={14}/>
              {c('Создать 64 примера','Create 64 examples')}</Button>
          </div>
          <Source label={c('Файл данных','Dataset')} items={datasets} path={dataset} change={path=>update({paths:{...draft.paths,[recipe]:path}})}/>
          <small>JSONL · {recipe==='chat'?'messages (user, assistant)':recipe==='grpo'?'prompt + answer':'instruction + output'}</small>
          {(local.isError || trained.isError || files.isError) && <small role="alert">{c('Часть библиотеки недоступна. Можно указать путь вручную.','Part of the library is unavailable. Enter a path manually.')}</small>}
          {plan && <div className="qs-preview">
            <strong>{c('Первая запись','First record')}</strong>
            <p>{plan.data.prompt}</p>
            <p><b>{c('Ответ','Answer')}</b> {plan.data.answer}</p>
            <small>{c('Проверено записей в начале файла','Records checked at the start of the file')} · {plan.data.count}</small>
          </div>}
          {recipe==='grpo' && <small>{c('Следите за разбросом наград. Если все четыре оценки одинаковы, группа не даёт сигнала для обучения.','Watch reward spread. Four identical scores give this group no learning signal.')}</small>}
          <hr/>
          <div className="qs-row justify-between">
            <h2>{c('Число шагов','Training steps')}</h2>
            <div className="quick-modes">
              {[5,20,100].map(steps=><button type="button" key={steps} aria-pressed={steps===draft.steps} onClick={()=>update({steps})}>{steps}</button>)}
            </div>
          </div>
        </section>
        <section className="qs-plan">
          <div className="qs-row justify-between">
            <h2>{c('План запуска','Run plan')}</h2>
            <Button size="sm" variant="ghost" disabled={!ready || check.isFetching} onClick={()=>{start.reset();void check.refetch()}}>
              <RefreshCw size={14} className={check.isFetching?'animate-spin':''}/>{c('Проверить','Recheck')}</Button>
          </div>
          <select aria-label="GPU" value={gpu??''} onChange={e=>update({gpu:e.target.value===''?null:Number(e.target.value)})}>
            <option value="">{c('Авто · максимум свободной VRAM','Auto · most free VRAM')}</option>
            {devices.data?.gpus.map(g=><option key={g.id} value={g.id}>GPU {g.id} · {(g.memory_total_gb-g.memory_used_gb).toFixed(1)} GiB {c('свободно','free')}</option>)}
          </select>
          <div aria-live="polite">
            {!ready && <p className="qs-empty">{c('Выберите модель и данные. Студия подберёт LoRA или QLoRA и оценит память на одной видеокарте NVIDIA.','Choose a model and data to select LoRA or QLoRA and estimate memory on one NVIDIA GPU.')}</p>}
            {check.isFetching && <p>{c('Проверяем файлы и память…','Checking files and memory…')}</p>}
            {plan && <Summary plan={plan}/>}
            {(issue || problem) && <p role="alert">{line && c('Строка ','Line ')+line+' · '}{issue ? reasons[issue] ?? issue : problem?.message}</p>}
          </div>
          {running ? <Button variant="outline" onClick={()=>navigate('monitoring')}>{c('К активному запуску','View active run')}</Button> :
            <Button className="w-full" disabled={blocked} onClick={()=>plan && start.mutate({...body,id:plan.id})}><Play size={15}/>
              {start.isPending?c('Запускаем…','Starting…'):c('Начать обучение','Start training')+' · '+steps+c(' шагов',' steps')}</Button>}
          {plan && <details>
            <summary>{c('Параметры и ноутбук','Settings and notebook')}</summary>
            <p>{recipe==='grpo'?'GRPO · Exact Match · G = 4':'SFT · '+c('только ответы','answers only')} · {plan.config.seq_len} {c('токенов','tokens')} · LR {plan.config.learning_rate}</p>
            <small>{c('Адаптер','Adapter')} ≈ {plan.adapter_mib} MiB. {c('С учётом таблиц токенов до','Including token embeddings up to')} {plan.adapter_max_mib} MiB.</small>
            <PipelineDownload kind="llm" config={plan.config} disabled={!!issue}/>
            <Button variant="outline" disabled={!!start.error} onClick={()=>apply(plan.config)}><SlidersHorizontal size={15}/>{c('Открыть в исследовании','Open in Research')}</Button>
            <small>{c('Заменит текущие ручные настройки этим планом.','Replaces current manual settings with this plan.')}</small>
          </details>}
        </section>
      </div>
    </fieldset>
  </div>
}
