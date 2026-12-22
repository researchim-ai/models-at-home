import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Download, Square, Container, CheckCircle2 } from 'lucide-react'
import { Button } from '@/components/ui/button'
import type { SetupProfile, SetupStatus } from '../../electron/setup'
import { useDockerStore } from '@/stores/dockerStore'

export function EnvironmentSetup() {
  const {i18n}=useTranslation()
  const ru=i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const [state,setState]=useState<SetupStatus|null>(null)
  const [platform,setPlatform]=useState<NodeJS.Platform>()
  const [profile,setProfile]=useState<SetupProfile>('cpu')
  const [pending,setPending]=useState(false)
  const [error,setError]=useState('')
  const [docker,setDocker]=useState<boolean|null>(null)
  const [dockerPending,setDockerPending]=useState(false)
  const [dockerLogs,setDockerLogs]=useState<string[]>([])
  const [dockerGpu,setDockerGpu]=useState(false)
  const configuredProfile=useDockerStore(s=>s.config?.nativeProfile)
  useEffect(()=>{
    if (platform === 'darwin') setProfile('cpu')
    else if (configuredProfile) setProfile(configuredProfile)
  },[configuredProfile, platform])
  const checkBackend=useDockerStore(s=>s.checkBackend)
  const setup=window.electronAPI?.setup
  useEffect(()=>{
    if(!setup)return
    void window.electronAPI?.app?.platform().then(setPlatform).catch(()=>{})
    const unsub=setup.onProgress(setState)
    void setup.status().then(setState).catch(e=>setError(String(e)))
    void window.electronAPI?.docker.available().then(setDocker).catch(()=>setDocker(false))
    const dockerUnsub=window.electronAPI!.docker.onBuildProgress(line=>setDockerLogs(previous=>[...previous.slice(-150),line]))
    return ()=>{unsub();dockerUnsub()}
  },[setup])
  if(!setup)return null
  const busy=pending || !!state?.running || dockerPending
  const phases:Record<string,string>={
    idle:l('Готов к установке','Ready to install'),
    'downloading-uv':l('Загрузка и проверка установщика','Downloading and verifying installer'),
    'installing-python':l('Загрузка Python 3.12','Downloading Python 3.12'),
    'creating-environment':l('Создание изолированного окружения','Creating an isolated environment'),
    'installing-torch':l('Установка PyTorch','Installing PyTorch'),
    'installing-dependencies':l('Установка зависимостей студии','Installing Studio dependencies'),
    verifying:l('Проверка импортов и обучающего шага','Checking imports and a training step'),
    ready:l('Окружение готово','Environment ready'),failed:l('Установка не завершена','Installation failed'),cancelled:l('Установка отменена','Installation cancelled'),
  }
  const install=async()=>{
    setPending(true);setError('')
    try {const result=await setup.install(profile);if(!result.success)setError(result.error||'Setup failed');else {await useDockerStore.getState().loadConfig();await checkBackend()}}
    catch(e){setError(String(e))}finally{setPending(false)}
  }
  const startDocker=async()=>{
    setDockerPending(true);setError('');setDockerLogs([])
    try {
      await window.electronAPI!.config.set({dockerGpu})
      if(!(await window.electronAPI!.docker.imageExists())) { const built=await window.electronAPI!.docker.build();if(!built.success)throw new Error(built.error||'Docker build failed') }
      const result=await window.electronAPI!.docker.start();if(!result.success)setError(result.error||'Docker failed');await useDockerStore.getState().loadConfig();await checkBackend()}
    catch(e){setError(String(e))}finally{setDockerPending(false)}
  }
  return <section className="w-full rounded-xl border border-border bg-card p-5 text-left space-y-4" aria-label={l('Установка окружения','Environment setup')}>
    <div><h2 className="font-semibold text-base">{l('Установить окружение студии','Install the Studio environment')}</h2><p className="text-sm text-muted-foreground mt-2">{l('Студия скачает Python 3.12 и создаст одно окружение для всех разделов с PyTorch, библиотеками обучения и ноутбуками. Системный Python и PATH не меняются.','Studio downloads Python 3.12 and creates one environment for all sections with PyTorch, training libraries, and notebooks. System Python and PATH are unchanged.')}</p></div>
    <label className="block text-sm">{l('Профиль PyTorch','PyTorch profile')}<select className="block w-full mt-2 bg-background border border-border rounded-md p-2" disabled={busy} value={profile} onChange={e=>{const chosen=e.target.value as SetupProfile;setProfile(chosen);void window.electronAPI!.config.set({nativeProfile:chosen}).catch(e=>setError(String(e)))}}><option value="cpu">{platform==='darwin'?'CPU / Apple Silicon MPS':'CPU'}</option>{platform!=='darwin'&&<option value="cuda128">NVIDIA CUDA 12.8 · Linux / Windows x64</option>}</select></label>
    <p className="text-xs text-muted-foreground">{l('Для установки нужен интернет и минимум 8 ГиБ на диске для CPU или 15 ГиБ для CUDA. Модели займут дополнительное место. CUDA-профиль требует совместимого NVIDIA-драйвера. Все встроенные разделы используют одно окружение студии; CUDA-ускорители доступны на совместимой NVIDIA GPU.','Allow at least 8 GiB for CPU or 15 GiB for CUDA, plus space for models. Internet access is required. The CUDA profile needs a compatible NVIDIA driver. All built-in sections share one Studio environment; CUDA accelerators require a compatible NVIDIA GPU.')}</p>
    <div className="flex gap-2 flex-wrap"><Button disabled={busy} onClick={()=>void install()}><Download size={15}/>{pending||state?.running?l('Устанавливается…','Installing…'):l('Установить / восстановить и запустить','Install / repair and start')}</Button><Button variant="outline" disabled={!state?.running} onClick={()=>void setup.cancel().catch(e=>setError(String(e)))}><Square size={14}/>{l('Отменить','Cancel')}</Button></div>
    <div className="text-xs text-muted-foreground break-all"><p>{l('Расположение: ','Location: ')}{state?.root??'…'}</p>{state?.python&&<p className="mt-1">Python: {state.python}</p>}<p role="status" className="mt-2 flex gap-2 items-center">{state?.phase==='ready'&&<CheckCircle2 size={13}/>}{phases[state?.phase??'idle']??state?.phase}</p></div>
    {(error||state?.error)&&<p role="alert" className="text-sm text-destructive whitespace-pre-wrap break-words">{error||state?.error}</p>}
    {!!state?.logs.length&&<details open={state.running}><summary className="text-xs cursor-pointer">{l('Журнал установки','Installation log')}</summary><pre className="mt-2 max-h-52 overflow-auto rounded-md bg-muted p-3 text-xs whitespace-pre-wrap break-words">{state.logs.slice(-60).join('\n')}</pre></details>}
    <div className="border-t border-border pt-4"><h3 className="font-medium text-sm flex gap-2 items-center"><Container size={15}/>Docker</h3><p className="text-xs text-muted-foreground mt-2">{l('Если Docker Engine/Desktop установлен и запущен, студия соберёт образ и запустит контейнер. Установка самого Docker требует действий в ОС.','With Docker Engine/Desktop installed and running, Studio builds its image and starts the container. Installing Docker itself requires OS setup.')}</p><label className="flex items-center gap-2 mt-3 text-xs"><input type="checkbox" disabled={busy} checked={dockerGpu} onChange={e=>setDockerGpu(e.target.checked)}/>{l('Пробросить NVIDIA GPU в контейнер','Pass NVIDIA GPU to the container')}</label><div className="flex flex-wrap gap-2 mt-3"><Button variant="outline" size="sm" disabled={busy||!docker} onClick={()=>void startDocker()}>{dockerPending?l('Запуск…','Starting…'):l('Подготовить и запустить Docker','Prepare and start Docker')}</Button><Button size="sm" variant="ghost" onClick={()=>void window.electronAPI!.shell.openExternal('https://docs.docker.com/get-started/get-docker/')}>{l('Установить Docker','Install Docker')}</Button><Button size="sm" variant="ghost" disabled={busy} onClick={()=>void window.electronAPI!.docker.available().then(setDocker)}>{l('Проверить Docker','Check Docker')}</Button></div><p className="text-xs text-muted-foreground mt-2">{docker?l('Docker доступен','Docker available'):l('Docker не найден или daemon не запущен','Docker missing or daemon not running')}</p>{!!dockerLogs.length&&<pre className="mt-3 max-h-44 overflow-auto bg-muted p-3 rounded text-xs whitespace-pre-wrap">{dockerLogs.slice(-35).join('\n')}</pre>}</div>
  </section>
}
