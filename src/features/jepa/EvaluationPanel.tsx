import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { ArrowUpRight, FolderOpen, Play, Square } from 'lucide-react'
import { api } from '@/api/client'
import type { Run, Method } from '@/api/endpoints/jepa'
import type { EvaluationConfig } from '@/api/endpoints/jepaEvaluation'
import { ModelDownload } from '@/components/models/ModelDownload'
import { RequestError } from '@/components/RequestError'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Card } from '@/components/ui/card'
import { EmbeddingReport } from './EmbeddingReport'

interface Props {
  runs: Run[]
  methods: Record<string, Method>
  initial: string
}

export function EvaluationPanel({ runs, methods, initial }: Props) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const l = (a: string, b: string) => ru ? a : b
  const pretrained = useQuery({queryKey:['jepa','encoders'],queryFn:api.jepaEncoders})
  const history = useQuery({queryKey:['jepa','evaluations'],queryFn:api.jepaEvaluations,
    refetchInterval: q => q.state.data?.some(r => !['completed','error','stopped'].includes(r.status)) ? 1200 : 8000})
  const [config, setConfig] = useState<EvaluationConfig>({encoder:initial,previews:true,source:'demo',dataset_path:'',
    batch_size:2, k:5, device:'cpu',gpu:0})
  const [ready, setReady] = useState('')
  const [selected, select] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, fail] = useState('')
  const completed = runs.filter(r => r.status === 'completed')
  const meta = pretrained.data ?? {}
  const spec = meta[config.encoder]
  const local = completed.find(r => r.id === config.encoder)
  const frames = spec?.frames ?? methods[local?.config.method ?? '']?.frames ?? 1
  const evaluations = history.data ?? []
  const active = evaluations.find(r => !['completed','error','stopped'].includes(r.status))
  const job = active ?? evaluations.find(r => r.id === selected) ?? evaluations[0]
  const comparable = job?.protocol ? evaluations.filter(r => r.protocol === job.protocol) : []
  const report = useQuery({queryKey:['jepa','report',job?.id], enabled:job?.status === 'completed',
    queryFn:() => api.jepaReport(job.id),staleTime:Infinity})
  const valid = (local || (spec && ready === config.encoder)) &&
    (config.source === 'demo' || config.dataset_path.trim().length > 0)
  const update = (patch: Partial<EvaluationConfig>) => {
    setConfig(prev => ({...prev,...patch}))
    fail('')
  }
  async function submit() {
    setBusy(true)
    fail('')
    try {
      if (active) await api.jepaStopEvaluation(active.id)
      else select((await api.jepaEvaluate(config)).id)
      await history.refetch()
    } catch (e) { fail(String(e)) } finally { setBusy(false) }
  }
  const status: Record<string,string> = {
    starting:l('Проверка данных','Checking data'), loading:l('Загрузка энкодера','Loading encoder'),
    encoding:l('Извлечение признаков','Extracting features'), probing:l('Обучение классификатора','Fitting probe'),
    completed:l('Готово','Completed'), error:l('Ошибка','Error'), stopped:l('Остановлено','Stopped'),
  }
  const label = (id: string) => meta[id]?.name ?? (methods[completed.find(r => r.id === id)?.config.method ?? '']?.name ?? 'Studio') + ' · ' + id.slice(0,8)
  const folder = config.source === 'folder'
  return <div className="diffusion-grid">
    <Card className="p-4 space-y-4 self-start">
      <h2 className="font-semibold">{l('Оценка энкодера','Encoder evaluation')}</h2>
      <p className="text-xs leading-relaxed text-muted-foreground">{l(
        'Веса энкодера заморожены. На одной выборке сравниваем линейную классификацию и поиск ближайших соседей.',
        'Encoder weights stay frozen. Compare a linear classifier and nearest neighbors on one split.')}</p>
      {pretrained.isError && <RequestError title="Meta" error={pretrained.error} onRetry={() => void pretrained.refetch()}/>}
      <fieldset disabled={busy || !!active} className="space-y-3 text-xs">
        <label className="block space-y-1"><span>{l('Энкодер','Encoder')}</span>
          <Select value={config.encoder} onChange={e => {setReady('');update({encoder:e.target.value})}}
            options={[{value:'',label:l('Выберите энкодер','Choose an encoder')},
              ...completed.map(r => ({value:r.id,label:label(r.id)})),
              ...Object.entries(meta).map(([value,m]) => ({value,label:'Meta · ' + m.name}))]}/>
        </label>
        {spec && <>
          <a className="inline-flex items-center gap-1 underline" target="_blank" rel="noreferrer" href={'https://huggingface.co/' + spec.repo}>
            {spec.repo} <ArrowUpRight size={13}/>
          </a>
          <p>{spec.license} · {spec.gb} GB · {frames} {l('кадр(ов)','frame(s)')}</p>
          <ModelDownload key={spec.revision} repoId={spec.repo} revision={spec.revision} auto
            onReady={() => setReady(config.encoder)}/>
        </>}
        <label className="block space-y-1"><span>{l('Размеченные данные','Labeled data')}</span>
          <Select value={config.source} onChange={e => update({source:e.target.value as EvaluationConfig['source'],previews:e.target.value === 'demo'})}
            options={[{value:'demo',label:l('Цвет фигур · демо','Shape colors · demo')},{value:'folder',label:l('Своя папка','Local folder')}]}/>
        </label>
        {folder && <div className="flex gap-1">
          <Input aria-label="Dataset path" placeholder="datasets/probe" value={config.dataset_path} onChange={e => update({dataset_path:e.target.value})}/>
          {window.electronAPI?.dialog && <Button variant="outline" size="icon" aria-label="Browse" onClick={async () => {
            try {
              const result = await window.electronAPI!.dialog.pickDirectory()
              if (!result.canceled && result.filePaths[0]) update({dataset_path:result.filePaths[0]})
            } catch (e) { fail(String(e)) }
          }}><FolderOpen size={16}/></Button>}
        </div>}
        <label className="flex items-start gap-2 leading-relaxed">
          <input type="checkbox" className="mt-0.5 accent-primary" checked={config.previews}
            onChange={e => update({previews:e.target.checked})}/>
          {l('Сохранить миниатюры локально для просмотра на карте','Save thumbnails locally for the map')}
        </label>
        <div className="grid grid-cols-2 gap-3">
          <label>k<Input type="number" min={1} max={100} value={config.k} onChange={e => update({k:Number(e.target.value)})}/></label>
          <label>{l('Батч','Batch size')}<Input type="number" min={1} max={32} value={config.batch_size} onChange={e => update({batch_size:Number(e.target.value)})}/></label>
          <label>{l('Устройство','Device')}<Select value={config.device} onChange={e => update({device:e.target.value as EvaluationConfig['device']})}
            options={[{value:'cpu',label:'CPU'},{value:'cuda',label:'CUDA'}]}/></label>
          {config.device === 'cuda' && <label>GPU ID<Input type="number" min={0} max={127} value={config.gpu} onChange={e => update({gpu:Number(e.target.value)})}/></label>}
        </div>
      </fieldset>
      <Button className="w-full" variant={active ? 'destructive':'default'} disabled={busy || (!active && !valid)} onClick={submit}>
        {active ? <Square size={14}/> : <Play size={14}/>}{active ? l('Остановить','Stop') : l('Оценить','Evaluate')}
      </Button>
      {error && <p role="alert" className="text-sm break-words text-destructive">{error}</p>}
    </Card>
    <div className="min-w-0 space-y-4">
      <Card className="p-4 space-y-2 text-sm leading-relaxed">
        <strong>{folder ? l('Структура набора','Dataset layout') : l('Проверка на синтетических данных','Synthetic sanity check')}</strong>
        {folder ? <>
          <pre className="text-xs bg-muted p-3 rounded overflow-auto">{frames > 1 ?
            'train/cat/clip01/0001.jpg …\ntest/cat/clip02/0001.jpg …\ntrain/dog/clip03/0001.jpg …\ntest/dog/clip04/0001.jpg …' :
            'train/cat/01.jpg  train/dog/02.jpg\ntest/cat/03.jpg   test/dog/04.jpg'}</pre>
          <p>{l('Одинаковые 2–100 классов в train и test, до 2000 примеров суммарно. Исключите пересечения с предобучением и между выборками.',
            'Use the same 2–100 classes in train and test, up to 2000 samples total. Exclude overlap with pretraining and across splits.')}</p>
          {frames > 1 && <p>{l('Одна папка на ролик. Равномерно выбираем кадров из каждого ролика','One directory per clip. Frames sampled uniformly per clip')} · {frames}</p>}
        </> : <p>{l('Задача — распознать преобладающий цвет. В обучающей части 24 примера, в тестовой 12. Для оценки на своей задаче подключите размеченную папку.',
          'Predict the dominant color with 24 train and 12 test samples. Use labeled folders to measure performance on your own task.')}</p>}
      </Card>
      {history.isError && <RequestError title="JEPA" error={history.error} onRetry={() => void history.refetch()}/>}
      {job && <div className="space-y-2">
        <Select aria-label="Evaluation history" disabled={!!active} value={job.id} onChange={e => select(e.target.value)}
          options={evaluations.map(row => ({value:row.id,label:[label(row.encoder),row.source,row.id.slice(0,8),status[row.status]].join(' · ')}))}/>
        {active && <div role="status" className="text-sm">{status[active.status]} · {active.done ?? 0} / {active.total ?? '…'}
          <progress className="w-full accent-primary" value={active.done} max={active.total}/></div>}
        {job.error && <p role="alert" className="text-sm text-destructive break-words">{job.error}</p>}
        {report.isError && <RequestError title="Report" error={report.error} onRetry={() => void report.refetch()}/>}
        {comparable.length > 1 && <Card className="p-4 overflow-auto">
          <h3 className="font-semibold">{l('Сравнение на одной выборке','Same-split comparison')}</h3>
          <p className="my-2 text-xs text-muted-foreground">{l(
            'Одинаковые примеры, разбиение, число кадров и k. В таблице показана точность на test.',
            'Same samples, split, frame count and k. Values are test accuracy.')}</p>
          <table className="w-full text-left text-xs tabular-nums">
            <thead><tr><th className="p-2">{l('Энкодер','Encoder')}</th><th>Linear</th><th>k-NN</th><th/></tr></thead>
            <tbody>{comparable.map(r => <tr key={r.id} className={r.id === job.id ? 'bg-muted' : 'border-t'}>
              <td className="p-2">{label(r.encoder)} · {r.id.slice(0,8)}</td>
              <td>{((r.linear ?? 0)*100).toFixed(1)}%</td><td>{((r.knn ?? 0)*100).toFixed(1)}%</td>
              <td className="text-right"><Button variant="ghost" size="sm" onClick={() => select(r.id)}>{l('Открыть','Open')}</Button></td>
            </tr>)}</tbody>
          </table>
        </Card>}
        {report.data && <EmbeddingReport key={job.id} id={job.id} report={report.data}/>}
      </div>}
    </div>
  </div>
}
