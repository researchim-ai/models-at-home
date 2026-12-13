import {useEffect,useRef,useState} from 'react'
import {useTranslation} from 'react-i18next'
import {Download,Square,CheckCircle2} from 'lucide-react'
import type {SetupStatus} from '../../../electron/setup'
import {useDockerStore} from '@/stores/dockerStore'
import {Button} from '@/components/ui/button'

export function CosmosEnvironment({onReady}:{onReady:()=>void}){
  const {i18n}=useTranslation();const ru=(i18n.language??'en').startsWith('ru');const t=(r:string,e:string)=>ru?r:e
  const setup=window.electronAPI?.cosmosSetup
  const mode=useDockerStore(s=>s.backendMode)
  const [state,setState]=useState<SetupStatus|null>(null),[pending,setPending]=useState(false),[error,setError]=useState('')
  const alive=useRef(true);const ready=useRef(onReady);ready.current=onReady
  useEffect(()=>{alive.current=true;if(!setup)return()=>{alive.current=false};const unsubscribe=setup.onProgress(setState);void setup.status().then(s=>{if(alive.current)setState(s)}).catch(e=>{if(alive.current)setError(String(e))});return()=>{alive.current=false;unsubscribe()}},[setup])
  const phases:Record<string,string>={idle:state?.python?t('Окружение установлено','Environment installed'):t('Окружение ещё не установлено','Environment not installed'),
    'downloading-uv':t('Скачивание и проверка установщика','Downloading and verifying installer'),'installing-python':t('Установка Python 3.12','Installing Python 3.12'),
    'creating-environment':t('Создание отдельного окружения','Creating a separate environment'),'installing-torch':t('Установка PyTorch CUDA 12.8','Installing PyTorch CUDA 12.8'),
    'installing-dependencies':t('Установка Diffusers и Cosmos Guardrail','Installing Diffusers and Cosmos Guardrail'),verifying:t('Проверка Cosmos forward, CUDA и BF16','Checking Cosmos forward, CUDA and BF16'),
    ready:t('Окружение проверено','Environment verified'),failed:t('Установка не завершена','Installation failed'),cancelled:t('Установка отменена','Installation cancelled')}
  async function install(){if(!setup)return;setPending(true);setError('');try{const result=await setup.install();if(!alive.current)return;if(!result.success)setError(result.error||'Setup failed');else ready.current()}catch(e){if(alive.current)setError(String(e))}finally{if(alive.current)setPending(false)}}
  return <section className="rounded-lg border border-border p-3 space-y-3 text-xs" aria-label={t('Окружение Cosmos','Cosmos environment')}>
    <h3 className="font-semibold">{t('Отдельное окружение Cosmos','Separate Cosmos environment')}</h3>
    <p className="text-muted-foreground">{t('Python 3.12, PyTorch CUDA 12.8, Diffusers и Guardrail устанавливаются отдельно от Python API. Нужно от 25 GiB свободного места и совместимая NVIDIA GPU с BF16. Скачанные модели не удаляются.','Python 3.12, PyTorch CUDA 12.8, Diffusers and Guardrail are installed separately from the API Python. Requires at least 25 GiB free space and a compatible BF16 NVIDIA GPU. Downloaded models are preserved.')}</p>
    {!setup?<p>{t('Автоустановка доступна в окне Electron. После обновления перезапустите студию. Для ручной установки используйте requirements-world-foundation.txt в отдельном Python и MAH_WORLD_PYTHON.','Automatic installation is available in Electron. Restart Studio after updating. For manual setup, use requirements-world-foundation.txt in a separate Python and MAH_WORLD_PYTHON.')}</p>:<>
      <div className="flex flex-wrap gap-2"><Button size="sm" disabled={pending||!!state?.running||mode==='docker'} onClick={()=>void install()}><Download className="h-3 w-3"/>{pending||state?.running?t('Установка…','Installing…'):state?.python?t('Восстановить окружение Cosmos','Repair Cosmos environment'):t('Установить окружение Cosmos','Install Cosmos environment')}</Button><Button size="sm" variant="outline" disabled={!state?.running} onClick={()=>void setup.cancel().catch(e=>setError(String(e)))}><Square className="h-3 w-3"/>{t('Отменить','Cancel')}</Button></div>
      <p role="status" className="flex items-center gap-1">{state?.phase==='ready'&&<CheckCircle2 className="h-3 w-3"/>}{phases[state?.phase??'idle']??state?.phase}</p>
      {state?.root&&<p className="break-all text-muted-foreground">{t('Расположение: ','Location: ')}{state.root}</p>}
      {state?.python&&<p className="break-all">Python: {state.python}</p>}
      {mode==='docker'&&<p>{t('Эта установка работает в Native-режиме. В Docker зависимости Cosmos устанавливаются внутри образа.','This installer uses Native mode. Docker needs Cosmos dependencies installed inside its image.')}</p>}
    </>}
    {(error||state?.error)&&<p role="alert" className="text-destructive whitespace-pre-wrap">{error||state?.error}</p>}
    {!!state?.logs.length&&<details open={state.running}><summary>{t('Журнал установки','Installation log')}</summary><pre className="max-h-48 mt-2 overflow-auto whitespace-pre-wrap bg-muted rounded p-2">{state.logs.slice(-40).join('\n')}</pre></details>}
    <p className="text-muted-foreground">{t('Установка проверяет маленький forward официальной архитектуры без скачивания дополнительных весов. Доступ Hugging Face к обязательному Guardrail проверяется отдельно перед генерацией.','Setup checks a tiny forward of the official architecture without downloading additional weights. Hugging Face access to the required Guardrail is checked separately before generation.')}</p>
    <a className="text-primary underline" href="https://huggingface.co/nvidia/Cosmos-1.0-Guardrail" target="_blank" rel="noreferrer" onClick={e=>{if(window.electronAPI){e.preventDefault();void window.electronAPI.shell.openExternal('https://huggingface.co/nvidia/Cosmos-1.0-Guardrail')}}}>{t('Страница доступа Cosmos Guardrail','Cosmos Guardrail access page')}</a>
  </section>
}
