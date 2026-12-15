import { useState } from 'react'
import { useMutation } from '@tanstack/react-query'
import { Activity, Download } from 'lucide-react'
import { api } from '@/api/client'
import { Button } from '@/components/ui/button'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { saveBlob, useCopy } from '@/components/lab/Common'
import { version } from '../../package.json'

const size = (n:number) => n >= 2**30 ? (n/2**30).toFixed(1)+' GiB' : (n/2**20).toFixed(1)+' MiB'

export function SystemCheck() {
  const l = useCopy()
  const check = useMutation({mutationFn:api.diagnostics})
  const data = check.data
  const labels:Record<string,string> = {
    models:l('Модели','Models'), datasets:l('Датасеты','Datasets'), outputs:l('Результаты','Outputs'),
    experiments:l('Эксперименты','Experiments'), environments:l('Среды','Environments'), trash:l('Корзина','Trash'),
  }
  return <Card data-testid="system-check">
    <CardHeader><CardTitle className="flex items-center gap-2 text-sm"><Activity className="size-4"/>
      {l('Диагностика и хранилище','Diagnostics and storage')}</CardTitle></CardHeader>
    <CardContent className="space-y-3 text-sm">
      <p className="text-muted-foreground">{l('Проверим импорты и один шаг обучения на синтетических данных. Если доступна CUDA, тест займёт немного видеопамяти.',
        'Check imports and run one training step on synthetic data. The test uses some GPU memory when CUDA is available.')}</p>
      <div className="flex flex-wrap gap-2">
        <Button size="sm" disabled={check.isPending} onClick={()=>check.mutate()}>
          {check.isPending?l('Проверяем…','Checking…'):l('Проверить систему','Run diagnostics')}</Button>
        {data && <Button size="sm" variant="outline" onClick={()=>saveBlob(new Blob([JSON.stringify({version,...data},null,2)],{type:'application/json'}),'studio-diagnostics.json')}>
          <Download className="size-4"/>{l('Скачать отчёт','Download report')}</Button>}
      </div>
      {check.isError && <p role="alert">{l('Не удалось связаться с сервером. Проверьте запуск backend и повторите проверку.','Check the backend and try again.')}</p>}
      {data && <>
        <p role="status" className={data.probe.ok?'font-medium':'text-destructive'}>
          {data.probe.ok ? l('Шаг обучения выполнен','Training step passed')+' · '+data.probe.device?.toUpperCase()
            : (data.probe.error==='numpy_abi'?'NumPy / scikit-learn ABI · ':'')+l('Проверка не прошла. Проверьте журнал и восстановите окружение.','Check failed. Inspect logs and repair the environment.')}
          {' · '}{data.system} · Python {data.python}{data.probe.cuda && ' · CUDA '+data.probe.cuda}
        </p>
        <details><summary className="cursor-pointer">{l('Версии библиотек','Package versions')}</summary>
          <dl className="mt-2 grid grid-cols-2 gap-1 text-xs">{Object.entries(data.packages).map(([name,value])=>
            <div className="flex flex-wrap justify-between gap-1 border-b p-1" key={name}><dt>{name}</dt><dd className="font-mono">{value??'—'}</dd></div>)}</dl>
        </details>
        <div className="border-t pt-3">
          <strong>{l('Свободно на диске','Free disk space')} · {size(data.storage.free)} / {size(data.storage.total)}</strong>
          <div className="my-2 h-2 overflow-hidden rounded bg-muted"><div className="h-full bg-primary" style={{width:(100-100*data.storage.free/Math.max(1,data.storage.total))+'%'}}/></div>
          <p className="text-xs text-muted-foreground">{l('Занято в рабочей папке. Внешние кэши не учитываются.','Workspace usage excludes external caches.')}</p>
          {data.storage.partial && <p role="status">{l('Обход ограничен. Показаны частичные данные.','Scan limited. Sizes are partial.')}</p>}
          <dl className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3">{Object.entries(data.storage.groups).map(([key,row])=>
            <div className="rounded border p-2" key={key}><dt className="text-xs text-muted-foreground">{labels[key]??key}</dt>
              <dd className="tabular-nums">{size(row.bytes)} · {row.files} {l('файл(ов)','files')}</dd></div>)}</dl>
        </div>
      </>}
    </CardContent>
  </Card>
}

export function ReleaseInfo() {
  const l = useCopy()
  const [message,setMessage] = useState('')
  const [busy,setBusy] = useState(false)
  const [tag,setTag] = useState('')
  async function check() {
    setBusy(true)
    setTag('')
    setMessage('')
    try {
      const newer = await window.electronAPI!.app.updates()
      if (newer) setTag(newer)
      else setMessage(l('Более новых выпусков не найдено.','No newer release found.'))
    } catch { setMessage(l('Не удалось проверить выпуски на GitHub.','Could not check GitHub releases.')) }
    finally { setBusy(false) }
  }
  return <>
    <p>Models at Home Studio v{version}</p>
    <p className="text-xs">Studio · MIT · HomeLLM · Apache-2.0</p>
    {window.electronAPI?.app?.updates && <Button variant="outline" size="sm" disabled={busy} onClick={check}>
      {busy?l('Проверяем…','Checking…'):l('Проверить обновления на GitHub','Check GitHub for updates')}</Button>}
    <p role="status">{message}</p>
    {tag && <Button size="sm" onClick={()=>window.electronAPI?.shell.openExternal('https://github.com/researchim-ai/models-at-home/releases/tag/'+encodeURIComponent(tag))}>
      {l('Открыть выпуск','View release')} {tag}</Button>}
  </>
}
