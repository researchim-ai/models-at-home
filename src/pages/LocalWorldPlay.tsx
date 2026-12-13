import { ModelDownload } from '@/components/models/ModelDownload'
import { useEffect, useRef, useState } from 'react'
import { WorldResources } from '@/components/world/WorldResources'
import { api } from '@/api/client'
import type { LocalWorldFrame } from '@/api/types'
import { Button } from '@/components/ui/button'
import { Card, CardHeader, CardTitle, CardContent } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { Select } from '@/components/ui/select'

const keyMap: Record<string,number> = { Space:1,ArrowRight:2,ArrowUp:2,KeyD:2,KeyW:2,ArrowLeft:3,ArrowDown:3,KeyA:3,KeyS:3 }
export function LocalWorldPlay({ modelId, gpuId, autoDownload=false }: { modelId: string; gpuId: number; autoDownload?:boolean }) {
  const [path,setPath]=useState('')
  const [game,setGame]=useState('Breakout')
  const [device,setDevice]=useState('auto')
  const [steps,setSteps]=useState(3)
  const [image,setImage]=useState('')
  const [frame,setFrame]=useState<LocalWorldFrame|null>(null)
  const [session,setSession]=useState('')
  const [resourceBlocked,setResourceBlocked]=useState(false)
  const [busy,setBusy]=useState(false)
  const [running,setRunning]=useState(false)
  const [error,setError]=useState('')
  const [selectedGame,setSelectedGame]=useState(false)
  const alive=useRef(true), id=useRef(''), play=useRef(false), action=useRef(0), version=useRef(0), pending=useRef(false)
  const flight=useRef<Promise<LocalWorldFrame>|null>(null)
  const fileVersion=useRef(0)
  function pause() { play.current=false;setRunning(false);action.current=0 }
  useEffect(()=>{
    alive.current=true
    const blur=()=>pause();window.addEventListener('blur',blur)
    return ()=>{alive.current=false;play.current=false;version.current++;window.removeEventListener('blur',blur);if(id.current){void api.stopWorldPlay(id.current).catch(()=>{});id.current=''}}
  },[])
  async function load(){
    if(resourceBlocked)return
    setBusy(true);setError('');const v=++version.current
    try{
      const r=await api.startWorldPlay({model_id:modelId,model_path:path,game,device,denoising_steps:steps,image_base64:image,gpu_ids:[gpuId],seed:42})
      if(!alive.current||v!==version.current){void api.stopWorldPlay(r.session_id);return}
      id.current=r.session_id;setSession(r.session_id);setFrame(r)
    }catch(e){if(alive.current)setError(String(e))}finally{if(alive.current)setBusy(false)}
  }
  async function tick(){
    if(pending.current||!id.current)return
    pending.current=true;const v=version.current
    try{
      const request=api.stepWorldPlay({session_id:id.current,action:action.current});flight.current=request
      const r=await request
      if(alive.current&&v===version.current)setFrame(previous=>({...previous,...r}))
    }catch(e){if(alive.current){pause();setError(String(e))}}
    finally{pending.current=false;flight.current=null}
  }
  useEffect(()=>{
    if(!running)return
    let live=true
    const loop=async()=>{if(!live||!play.current)return;await tick();if(live&&play.current)setTimeout(loop,10)}
    void loop();return()=>{live=false}
  },[running])
  async function close(){
    pause();version.current++;setBusy(true)
    const old=id.current;id.current='';setSession('')
    try{await flight.current?.catch(()=>{});if(old)await api.stopWorldPlay(old)}catch(e){setError(String(e))}finally{setBusy(false)}
  }
  async function reset(){
    pause();version.current++;setBusy(true)
    try{await flight.current?.catch(()=>{});const r=await api.resetWorldPlay({session_id:id.current});if(alive.current)setFrame(r)}catch(e){setError(String(e))}finally{if(alive.current)setBusy(false)}
  }
  return <div className="grid gap-4 xl:grid-cols-[minmax(260px,360px)_minmax(0,1fr)]">
    <Card><CardHeader><CardTitle>Локальный запуск</CardTitle></CardHeader><CardContent className="space-y-4">
      <p className="text-xs text-muted-foreground">Код архитектуры включён в Studio. Один раз скачайте веса; последующие кадры рассчитываются на вашем устройстве без сети и API-ключей.</p>
      <Label className="block text-xs space-y-1">Папка весов (пусто = локальный cache)<Input id="world-play-path" value={path} disabled={!!session||busy} onChange={e=>setPath(e.target.value)} /></Label>
      {<Label className="block text-xs">Игра<Select value={game} disabled={!!session||busy} onChange={e=>{setGame(e.target.value);setSelectedGame(true);setPath('');setImage('');fileVersion.current++}} options={['Breakout','Pong'].map(value=>({value,label:value}))} /></Label>}
      {<Label className="block text-xs space-y-1">Screenshot Atari (Breakout: встроен пример)<Input type="file" accept="image/*" disabled={!!session||busy} onChange={e=>{const file=e.target.files?.[0];const v=++fileVersion.current;if(!file)return;if(file.size>14_000_000){setError('Максимум 14 MB');return}const reader=new FileReader();reader.onload=()=>{if(alive.current&&v===fileVersion.current)setImage(String(reader.result))};reader.readAsDataURL(file)}} /></Label>}
      <Label className="block text-xs">Устройство<Select aria-label="World play device" value={device} disabled={!!session||busy} onChange={e=>setDevice(e.target.value)} options={['auto','cuda','cpu'].map(value=>({value,label:value}))} /></Label>
      <Label className="block text-xs space-y-1">Denoising steps<Input id="world-play-denoising" type="number" min={1} max={10} value={steps} disabled={!!session||busy} onChange={e=>setSteps(Math.max(1,Math.min(10,Math.round(Number(e.target.value)||1))))} /></Label>
      <ModelDownload worldModelId={modelId} game={game} auto={autoDownload||selectedGame} onReady={setPath}/>
      <Button className="w-full" disabled={busy||!path||!!session||resourceBlocked||(game==='Pong'&&!image)} onClick={load}>Загрузить модель</Button>
      {busy&&<p className="text-xs">Выполняется операция…</p>}
      {error&&<p role="alert" className="text-sm text-destructive whitespace-pre-wrap">{error}</p>}
      <p className="text-xs text-muted-foreground">Модель может терять детали и менять геометрию сцены. FPS зависит от GPU/CPU и числа diffusion steps; это нейросимуляция, не исходная игра. Пауза более 5 минут освобождает worker.</p>
    </CardContent></Card>
    <div className="space-y-4"><WorldResources modelId={modelId} operation="inference" config={{model_path:path,device,gpu_ids:[gpuId],denoising_steps:steps,game}} active={!!session} onBlockedChange={setResourceBlocked}/><Card><CardHeader><CardTitle>Попробовать world model</CardTitle></CardHeader><CardContent className="space-y-4">
      <div tabIndex={0} aria-label="Local world viewport" role="application" className="rounded border border-border bg-black min-h-64 flex justify-center items-center outline-none focus:ring-2 focus:ring-primary" onBlur={()=>{action.current=0}} onKeyDown={e=>{
        const key=keyMap[e.code];if(key===undefined||!session)return;e.preventDefault()
        action.current=key
      }} onKeyUp={e=>{if(keyMap[e.code]!==undefined){action.current=0;e.preventDefault()}}}>
        {frame?<img src={frame.frame} alt="Local world frame" draggable={false} className="w-full max-h-[540px] object-contain" style={{imageRendering:'pixelated'}} />:<p className="text-sm text-muted-foreground p-6">Загрузите модель — стартовая сцена появится здесь.</p>}
      </div>
      <p className="text-xs">{frame?`Шаг ${frame.step} · ${frame.device??''} ${frame.seconds?`· ${(1/frame.seconds).toFixed(1)} model FPS`:''}`:'После загрузки нажмите «Играть», затем кликните по сцене для управления клавиатурой.'}</p>
      <div className="flex flex-wrap gap-2"><Button disabled={!session||busy||running} onClick={()=>{play.current=true;setRunning(true)}}>Играть</Button><Button variant="outline" disabled={!running} onClick={pause}>Пауза</Button><Button variant="outline" disabled={!session||busy||running} onClick={()=>void tick()}>Один шаг</Button><Button variant="outline" disabled={!session||busy} onClick={reset}>Сбросить сцену</Button><Button variant="outline" disabled={!session||busy} onClick={close}>Освободить модель</Button></div>
      {<div className="flex flex-wrap gap-2">{frame?.action_names?.map((name,i)=><Button variant="outline" key={name} disabled={!session} onPointerDown={e=>{e.currentTarget.setPointerCapture?.(e.pointerId);action.current=i}} onPointerUp={()=>{action.current=0}} onPointerCancel={()=>{action.current=0}}>{name}</Button>)}</div>}
    </CardContent></Card></div>
  </div>
}
