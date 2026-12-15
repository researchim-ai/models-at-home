import {useState} from 'react'
import {useTranslation} from 'react-i18next'
import {Download, Loader2} from 'lucide-react'
import {api} from '@/api/client'
import type {PipelineKind} from '@/api/endpoints/pipelines'
import {Button} from '@/components/ui/button'

export function PipelineDownload({kind,config,disabled}:{
  kind:PipelineKind | 'diffusion' | 'distillation' | 'selection'
  config:object
  disabled:boolean
}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState('')
  async function download(){
    setBusy(true)
    setError('')
    try {
      const notebook=await api.pipelineNotebook(kind,config)
      if(notebook.nbformat!==4 || !notebook.cells?.length) throw new Error(ru?'Некорректный ноутбук':'Invalid notebook')
      const url=URL.createObjectURL(new Blob([JSON.stringify(notebook,null,1)],{type:'application/x-ipynb+json'}))
      const link=document.createElement('a')
      link.href=url
      link.download='studio-'+kind+'-'+(notebook.metadata.studio?.objective || notebook.metadata.studio?.stage || 'training')+'.ipynb'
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
    <p className="basis-full text-xs text-muted-foreground">{ru
      ?'Ноутбук содержит код, настройки и локальные пути. Данные и веса остаются на диске.'
      :'Includes code, settings and local paths. Data and weights stay on disk.'}</p>
    {error&&<p role="alert" className="basis-full break-all text-xs text-destructive">{error}</p>}
  </>
}
