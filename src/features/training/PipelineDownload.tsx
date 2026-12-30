import {useState} from 'react'
import {useTranslation} from 'react-i18next'
import {Download, Loader2} from 'lucide-react'
import {api} from '@/api/client'
import type {ExportKind} from '@/api/endpoints/pipelines'
import {Button} from '@/components/ui/button'

export function PipelineDownload({kind,config,disabled,generated=false}:{
  kind:ExportKind
  config:object
  disabled:boolean
  generated?:boolean
}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const [runAll,setRunAll]=useState(false)
  const [embed,setIncludeData]=useState(false)
  const includeData=embed && !generated
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function download(){
    setBusy(true)
    setError('')
    try {
      const notebook=runAll || includeData
        ? await api.pipelineNotebook(kind,config,{run_all:runAll,include_data:includeData})
        : await api.pipelineNotebook(kind,config)
      if(notebook.nbformat!==4 || !notebook.cells?.length) throw new Error(ru?'Некорректный ноутбук':'Invalid notebook')
      const url=URL.createObjectURL(new Blob([JSON.stringify(notebook,null,1)],{type:'application/x-ipynb+json'}))
      const link=document.createElement('a')
      link.href=url
      link.download='studio-'+kind+'-'+(notebook.metadata.studio?.objective || notebook.metadata.studio?.stage || 'training')+(runAll?'-run':'')+'.ipynb'
      document.body.appendChild(link)
      try { link.click() } finally { link.remove(); window.setTimeout(()=>URL.revokeObjectURL(url),1000) }
    } catch (e) {
      setError(e instanceof Error?e.message:String(e))
    } finally { setBusy(false) }
  }
  const Icon=busy?Loader2:Download
  return <>
    <Button type="button" variant="outline" onClick={download} disabled={disabled||busy}>
      <Icon aria-hidden="true" className={'size-4 '+(busy?'animate-spin':'')}/>
      {ru?'Скачать .ipynb':'Download .ipynb'}
    </Button>
    <details className="basis-full min-w-0 text-sm">
      <summary className="cursor-pointer text-muted-foreground">
        {ru?'Экспорт':'Export'} · {runAll ? (ru?'Запуск при Run All':'Train on Run All') : (ru?'Сначала проверка':'Check only')}
        {includeData && (ru?' · С данными':' · Includes data')}
      </summary>
      <fieldset disabled={busy} className="mt-2 grid gap-3 rounded-lg border border-border bg-muted/40 p-3">
        <p className="text-xs text-muted-foreground">{ru
          ?'В одном файле будут настройки, код обучения, версии Python и пакетов. Первая ячейка умеет установить зависимости через pip. Внешние веса и чекпойнты остаются на диске.'
          :'One file contains settings, training code and pinned package versions. The first cell can install packages via pip. External weights and checkpoints stay on disk.'}</p>
        <label className="flex items-start gap-2">
          <input type="checkbox" className="mt-1 shrink-0" checked={runAll} onChange={e=>setRunAll(e.target.checked)}/>
          <span>{ru?'Выполнить весь эксперимент при Run All':'Run the experiment on Run All'}
            <span className="block text-xs text-muted-foreground">{ru
              ?'После проверки версий и входов начнётся вычисление. По умолчанию запуск нужно включить в последней ячейке.'
              :'Checks versions and inputs before starting. By default, enable training in the final cell.'}</span>
          </span>
        </label>
        {generated ? <p>{ru?'Примеры будут созданы внутри ноутбука.':'Examples are generated in the notebook.'}</p> : <label className="flex items-start gap-2">
          <input type="checkbox" className="mt-1 shrink-0" checked={includeData} onChange={e=>setIncludeData(e.target.checked)}/>
          <span>{ru?'Вложить данные и изображения':'Embed data and images'}
            <span className="block text-xs text-muted-foreground">{ru
              ?'До 16 МиБ из datasets/ или examples/. JSONL, TXT, CSV и изображения по относительным путям. Все получатели смогут прочитать эти данные.'
              :'Up to 16 MiB from datasets/ or examples/. JSONL, TXT, CSV and relative image files. Anyone with the notebook can read these data.'}</span>
          </span>
        </label>}
      </fieldset>
    </details>
    {error&&<p role="alert" className="basis-full break-all text-xs text-destructive">{error}</p>}
  </>
}
