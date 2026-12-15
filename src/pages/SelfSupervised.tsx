import { useNavigate } from 'react-router-dom'
import { EvaluationPanel } from '@/features/jepa/EvaluationPanel'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useQuery } from '@tanstack/react-query'
import { Scan, FolderOpen, Download, ArrowUpRight } from 'lucide-react'
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { api } from '@/api/client'
import type { Recipe, Report } from '@/api/endpoints/jepa'
import { ConfigPanel, openTrainingSettings } from '@/components/layout/ConfigPanel'
import { PageHeader } from '@/components/layout/PageHeader'
import { TrainingActions, TrainingWorkflow } from '@/features/training'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Card } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { saveBlob } from '@/components/lab/Common'
import { RequestError } from '@/components/RequestError'

const defaults: Recipe = { method: 'ijepa', source: 'demo', dataset_path: '', steps: 100,
  batch_size: 8, lr: .0003, device: 'cpu', gpu: 0, seed: 42, blocks: 8, ema: .996, alpha: .5, regularization: .02 }
const live = (status?: string) => status === 'starting' || status === 'running'

export default function SelfSupervised() {
  const navigate = useNavigate()
  const ru = useTranslation().i18n.language.startsWith('ru')
  const l = (a: string, b: string) => ru ? a : b
  const [c, set] = useState(defaults)
  const [encoder, setEncoder] = useState('')
  const [tab, setTab] = useState('launch')
  const [selected, select] = useState('')
  const [busy, setBusy] = useState('')
  const [error, fail] = useState('')
  const [report, checked] = useState<Report>()
  const catalog = useQuery({ queryKey: ['jepa', 'catalog'], queryFn: api.jepaCatalog })
  const jobs = useQuery({ queryKey: ['jepa', 'jobs'], queryFn: api.jepaJobs, refetchInterval: 2500 })
  const runs = jobs.data ?? []
  const active = runs.find(r => live(r.status))
  const run = active ?? runs.find(r => r.id === selected) ?? runs[0]
  const job = useQuery({ queryKey: ['jepa', 'metrics', run?.id, run?.status], enabled: !!run,
    queryFn: () => api.jepaDetails(run.id), refetchInterval: live(run?.status) ? 1200 : false })
  const data = job.data
  const methods = catalog.data ?? {}
  const method = methods[c.method]
  const video = method?.frames > 1
  const masked = ['masked', 'dense'].includes(method?.family)
  const restore = (config: Recipe) => {
    const keys = Object.keys(defaults) as (keyof Recipe)[]
    update(Object.fromEntries(keys.map(k => [k, config[k]])))
    setTab('launch')
  }
  const ready = c.source === 'demo' || !!c.dataset_path.trim()
  const update = (patch: Partial<Recipe>) => { set(prev => ({ ...prev, ...patch })); fail(''); checked(undefined) }

  async function action(kind: string, fn: () => Promise<unknown>) {
    setBusy(kind)
    fail('')
    try { await fn() } catch (e) { fail(String(e)) } finally { setBusy('') }
  }
  async function start() {
    const { id } = await api.jepaStart(c)
    select(id)
    checked(undefined)
    await jobs.refetch()
  }
  async function download() {
    const notebook = await api.jepaNotebook(c, ru ? 'ru' : 'en')
    await saveBlob(new Blob([JSON.stringify(notebook, null, 2)], { type: 'application/x-ipynb+json' }), c.method + '.ipynb')
  }
  const number = (key: Exclude<keyof Recipe, 'method'|'dataset_path'|'source'|'device'>, label: string,
    min: number, max: number, step = 1) => <label className="block space-y-1">
    <span>{label}</span>
    <Input data-training-field={key === 'steps' ? 'parameters' : undefined}
      type="number" value={c[key]} min={min} max={max} step={step}
      onChange={e => update({ [key]: Number(e.target.value) })}/>
  </label>
  const demo = l('Движущиеся фигуры', 'Moving shapes')
  const metric = data?.history?.at(-1)
  return <div className="studio-page flex h-full min-h-0 flex-col overflow-auto p-4 md:p-6 gap-5">
    <PageHeader icon={Scan} title="Self-Supervised" description={l(
      'Обучите энкодер на изображениях или кадрах без разметки. Получите 64 признака для каждого примера.',
      'Train an encoder on unlabeled images or frame sequences. Extract 64 features per sample.')}
      actions={tab !== 'evaluate' && <Button variant="outline" disabled={!method || !ready || !!busy} onClick={() => action('export', download)}>
        <Download className="h-4 w-4"/>{l('Скачать ноутбук', 'Download notebook')}</Button>}/>
    {catalog.isError ? <RequestError title="JEPA" error={catalog.error} onRetry={() => void catalog.refetch()}/> :
      <div className={tab === 'evaluate' ? 'min-w-0' : 'diffusion-grid'}>
        {tab !== 'evaluate' && <ConfigPanel className="lg:sticky lg:top-0 lg:self-start lg:max-h-[calc(100vh-120px)] lg:overflow-y-auto">
          <fieldset disabled={!!busy} className="space-y-4 text-xs">
            <label className="block space-y-1"><span>{l('Метод', 'Method')}</span>
              <Select data-training-field="model" value={c.method} onChange={e => update({ method: e.target.value })}
                options={Object.entries(methods).map(([value,m]) => ({value, label:m.name}))}/>
            </label>
            <label className="block space-y-1"><span>{l('Данные', 'Data')}</span>
              <Select data-training-field="data" value={c.source} onChange={e => update({source:e.target.value as Recipe['source']})}
                options={[{value:'demo',label:demo + ' · 128'}, {value:'folder',label:l('Своя папка','Local folder')}]}/>
            </label>
            {c.source === 'folder' && <div className="space-y-2">
              <div className="flex gap-1">
                <Input aria-label={l('Путь к папке','Folder path')} value={c.dataset_path} placeholder="datasets/images"
                  onChange={e => update({dataset_path:e.target.value})}/>
                {window.electronAPI?.dialog && <Button variant="outline" size="icon" aria-label={l('Выбрать папку','Browse')}
                  onClick={() => action('browse', async () => {
                    const result = await window.electronAPI!.dialog.pickDirectory()
                    if (!result.canceled && result.filePaths[0]) update({dataset_path:result.filePaths[0]})
                  })}><FolderOpen className="h-4 w-4"/></Button>}
              </div>
              <p className="text-muted-foreground leading-relaxed">PNG · JPG · WebP. {video
                ? l('Одна папка на ролик. Кадры 0001.png, 0002.png и далее группируются по четыре. Остаток пропускается.',
                    'One folder per clip. Frames 0001.png, 0002.png and so on are grouped into fours. Partial groups are skipped.')
                : l('Включая подпапки. Минимум один полный батч.', 'Includes subfolders. Provide at least one full batch.')}</p>
            </div>}
            <div className="grid grid-cols-2 gap-3">
              {number('steps',l('Шаги','Steps'),1,100000)}
              {number('batch_size',l('Батч','Batch size'),2,64)}
              {number('lr','Learning rate',.000001,.1,.000001)}
              {number('seed','Seed',0,4294967295)}
              {masked ? <>
                {number('blocks',l('Скрыть из 16','Hide out of 16'),1,15)}
                {number('ema','EMA',.001,.9999,.0001)}
                {method?.family === 'dense' && number('alpha',l('Вес видимых α','Visible weight α'),.01,5,.01)}
              </> : number('regularization',l('Регуляризация λ','Regularization λ'),.001,.999,.001)}
            </div>
            <label className="block space-y-1"><span>{l('Устройство','Device')}</span>
              <Select value={c.device} options={[{value:'cpu',label:'CPU'},{value:'cuda',label:'CUDA'}]}
                onChange={e => update({device:e.target.value as Recipe['device']})}/>
            </label>
            {c.device === 'cuda' && number('gpu','GPU ID',0,127)}
          </fieldset>
        </ConfigPanel>}
        <main className="min-w-0 space-y-4">
          <Tabs value={tab} onValueChange={setTab}>
          <TabsList className="flex-wrap">
            <TabsTrigger value="launch">{l('Запуск','Launch')}</TabsTrigger>
            <TabsTrigger value="methods">{l('Методы','Methods')}</TabsTrigger>
            <TabsTrigger value="data">{l('Данные','Data')}</TabsTrigger>
            <TabsTrigger value="history">{l('История','History')}</TabsTrigger>
            <TabsTrigger value="evaluate">{l('Оценка','Evaluation')}</TabsTrigger>
          </TabsList>
          <TabsContent value="evaluate">
            <EvaluationPanel runs={runs} methods={methods} initial={encoder}/>
          </TabsContent>
          <TabsContent value="methods" className="grid gap-3 xl:grid-cols-2">
            {Object.entries(methods).map(([id,m]) => <Card key={id} className="p-4 flex flex-col gap-3">
              <div className="flex justify-between items-center"><strong>{m.name}</strong>
                <span className="text-xs text-muted-foreground">{m.frames > 1 ? l('Видео','Video') : l('Фото','Image')}</span></div>
              <p className="text-sm leading-relaxed grow">{ru ? m.ru : m.en}</p>
              <div className="flex justify-between items-center">
                <a className="text-xs underline" href={m.paper} target="_blank" rel="noreferrer">arXiv · {m.paper.split('/').pop()}</a>
                <Button size="sm" disabled={!!busy} variant="outline" onClick={() => {update({method:id}); setTab('launch')}}>{l('Выбрать','Select')}</Button>
              </div>
            </Card>)}
          </TabsContent>
          <TabsContent value="data"><Card className="p-5 space-y-3 text-sm">
            <h2 className="font-semibold">{video ? l('Последовательности кадров','Frame sequences') : l('Изображения','Images')}</h2>
            <p>{l('Используйте PNG, JPEG или WebP до 24 Мп. Изображения обрезаются по центру до квадрата и приводятся к 64 × 64 RGB. Метки классов не нужны.',
              'Use PNG, JPEG or WebP up to 24 MP. Images are center-cropped to a square and resized to 64 × 64 RGB. No class labels are required.')}</p>
            <pre className="bg-muted p-3 rounded-md text-xs">{video ? 'clips/scene-01/0001.jpg … 0004.jpg\nclips/scene-02/0001.jpg … 0004.jpg' : 'images/cat.jpg\nimages/street.png\nimages/other/frame.webp'}</pre>
            {video && <p>{l('Для каждого ролика создайте свою папку и пронумеруйте файлы с ведущими нулями. Кадры сортируются по имени и делятся на непересекающиеся группы по четыре. MP4 нужно предварительно разбить на кадры.',
              'Use one directory per clip with zero-padded filenames. Frames are sorted by name and split into non-overlapping groups of four. Extract frames from MP4 files first.')}</p>}
            <p>{l('Для текущего батча потребуется минимум','Minimum for this batch')} · {c.batch_size * (method?.frames ?? 1)} {l('файлов','files')}</p>
            <Button disabled={!!busy} onClick={() => {update({source:'folder'}); setTab('launch'); openTrainingSettings('data')}}>{l('Подключить папку','Use folder')}</Button>
          </Card></TabsContent>
          <TabsContent value="history" className="space-y-2">
            {!runs.length && <p className="text-sm">{l('Запусков пока нет','No runs yet')}</p>}
            {runs.map(r => <Card key={r.id} className="p-4 flex gap-3 items-center flex-wrap">
              <div className="grow space-y-1">
                <strong className="text-sm">{methods[r.config.method]?.name} · {r.status}</strong>
                <p className="text-xs text-muted-foreground">{r.id.slice(0,8)} · {r.step ?? 0}/{r.config.steps} · Loss {r.last?.loss.toFixed(5) ?? '—'}</p>
              </div>
              <Button variant="outline" size="sm" disabled={!!active || !!busy} onClick={() => {select(r.id); restore(r.config)}}>{l('Открыть','Open')}</Button>
            </Card>)}
          </TabsContent>
          <TabsContent value="launch" className="space-y-4">
          <TrainingWorkflow model={method?.name ?? ''} data={c.source === 'demo' ? demo : c.dataset_path}
            parameters={c.steps + l(' шагов',' steps') + ' · Batch ' + c.batch_size + ' · ' + c.device.toUpperCase()}
            verification={busy === 'check' ? 'checking' : report ? 'passed' : error ? 'failed' : 'pending'}
            running={!!active} onConfigure={() => openTrainingSettings('model')} onData={() => openTrainingSettings('data')}
            onParameters={() => openTrainingSettings('parameters')}
            actions={<TrainingActions busy={!!busy} running={!!active} ready={!!report} checkDisabled={!method || !ready}
              onCheck={() => action('check', async () => {checked(undefined); checked(await api.jepaCheck(c))})}
              onStart={() => action('start', start)}
              onStop={active ? () => action('stop', async () => {await api.jepaStop(active.id); await jobs.refetch()}) : undefined}/>}/>
          {error && <p role="alert" className="text-sm break-words text-destructive">{error}</p>}
          {report && <Card className="flow-root p-4 space-y-1 text-sm">
            <figure className="float-right ml-3">
              <img src={report.preview} alt={l('Примеры из батча','Batch preview')} className="rounded border" width={video ? 144 : 36}/>
            </figure>
            <strong>{report.device} · {report.parameters.toLocaleString()} {l('параметров энкодера','encoder parameters')}</strong>
            <p>{report.samples} {l('примеров','samples')} · Loss {report.loss.toFixed(4)} · {report.seconds.toFixed(3)} s
              {report.peak_mib != null && ' · Peak ' + report.peak_mib.toFixed(1) + ' MiB'}</p>
            <p className="text-xs text-muted-foreground">{l('Проверен один батч с обновлением весов. Обучение начнётся с нуля.',
              'One batch tested including an update. Training starts from scratch.')}</p>
          </Card>}
          {method && <Card className="p-5 space-y-3">
            <div className="flex flex-wrap justify-between gap-2"><h2 className="font-semibold">{method.name}</h2>
              <a className="inline-flex items-center gap-1 text-xs underline" href={method.paper} target="_blank" rel="noreferrer">
                {l('Статья','Paper')} · {method.paper.split('/').pop()} <ArrowUpRight size={14}/></a></div>
            <p className="text-xs text-muted-foreground">{l('Учебная реализация','Compact adaptation')} · ViT × 2 · {method.frames} × 64 × 64 RGB · 8 × 8 patches</p>
            <p className="text-sm leading-relaxed">{ru ? method.ru : method.en}</p>
            <code className="block rounded-md bg-muted p-3 break-words text-xs">{method.formula}</code>
          </Card>}
          {jobs.isError && <RequestError title="JEPA" error={jobs.error} onRetry={() => void jobs.refetch()}/>}
          {run && <Card className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="font-semibold">{l('Запуски','Runs')}</h2>
              <Select disabled={!!active} aria-label="Run" className="max-w-sm" value={run.id} onChange={e => select(e.target.value)}
                options={runs.map(r => ({value:r.id,label:[methods[r.config.method]?.name,r.id.slice(0,8),r.status].join(' · ')}))}/>
            </div>
            {job.isError && <RequestError title="JEPA" error={job.error} onRetry={() => void job.refetch()}/>}
            {(data?.error || run.error) && <p role="alert" className="text-destructive text-sm">{data?.error || run.error}</p>}
            <p className="text-xs tabular-nums">{metric?.step ?? 0} / {run.config.steps} · {run.config.device.toUpperCase()} · Batch {run.config.batch_size}
              {data?.seconds != null && ' · ' + data.seconds.toFixed(2) + ' s'}
              {data?.peak_mib != null && ' · Peak ' + data.peak_mib.toFixed(1) + ' MiB'}</p>
            {metric && <div className="grid gap-4 xl:grid-cols-2">
              {(['loss','spread'] as const).map(key => <div key={key} className="min-w-0">
                <p className="mb-2 text-sm">{key === 'loss' ? 'Loss' : l('Разброс признаков','Feature spread')} · {metric[key].toFixed(5)}</p>
                <ResponsiveContainer width="100%" height={154}><LineChart data={data?.history}>
                  <XAxis dataKey="step" fontSize={10}/><YAxis width={48} fontSize={10} domain={['auto','auto']} tickFormatter={v => Number(v).toPrecision(2)}/>
                  <Tooltip/><Line dataKey={key} stroke={key === 'loss' ? '#e34850' : '#228b82'} dot={metric.step === 1} strokeWidth={2} isAnimationActive={false}/>
                </LineChart></ResponsiveContainer>
              </div>)}
            </div>}
            <p className="text-xs text-muted-foreground">{l('Разброс — среднее стандартное отклонение признаков по батчу. Если оно стремится к нулю, энкодер может выдавать одинаковые признаки для разных примеров.',
              'Spread averages feature standard deviations across the batch. Near-zero values can mean different inputs yield identical features.')}</p>
            {data?.output && <div className="space-y-2">
              <p className="break-all text-xs font-mono">{data.output}/encoder.safetensors</p>
              {methods[run.config.method]?.frames === 1 && <Button size="sm" className="mr-2" disabled={!!busy}
                onClick={() => action('builder', async () => {
                  const vision = (await api.jepaComponents()).find(item => item.id === run.id)
                  if (!vision) throw new Error(l('Энкодер недоступен','Encoder unavailable'))
                  navigate('/builder', {state:{vision}})
                })}>{l('Открыть в Builder','Open in Builder')}</Button>}
              <Button size="sm" className="mr-2" onClick={() => {setEncoder(run.id); setTab('evaluate')}}>{l('Оценить энкодер','Evaluate encoder')}</Button>
              <Button size="sm" disabled={!!busy} onClick={() => action('encoder', async () => {
                await saveBlob(await api.jepaEncoder(run.id), run.config.method + '-' + run.id.slice(0,8) + '.zip')
              })}><Download size={14}/>{l('Энкодер и пример кода','Encoder and example code')} · ZIP</Button>
            </div>}
            <Button size="sm" variant="outline" disabled={!!busy} onClick={() => restore(run.config)}>{l('Взять настройки запуска','Reuse settings')}</Button>
          </Card>}
          </TabsContent>
          </Tabs>
        </main>
      </div>}
  </div>
}
