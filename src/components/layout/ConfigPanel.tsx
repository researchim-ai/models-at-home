import {useId, useState, useEffect, useRef, type HTMLAttributes} from 'react'
import {useTranslation} from 'react-i18next'
import {ChevronDown, SlidersHorizontal} from 'lucide-react'
import {cn} from '@/lib/utils'

export function openTrainingSettings(target?:'model'|'data'|'parameters'){ window.dispatchEvent(new CustomEvent('studio:configure-training',{detail:target})) }

/** Keep settings available on desktop and collapsible above the workspace on small windows. */
export function ConfigPanel({children, className, ...props}: HTMLAttributes<HTMLElement>){
  const [expanded,setExpanded]=useState(false)
  const panel=useRef<HTMLElement>(null)
  useEffect(()=>{
    let frame: number | undefined
    const open=(event:Event)=>{
      const detail=(event as CustomEvent).detail
      const target=detail==='data'||detail==='parameters'?detail:'model'
      setExpanded(true)
      if(frame!==undefined) cancelAnimationFrame(frame)
      frame=requestAnimationFrame(()=>{
        const field=panel.current?.querySelector<HTMLElement>(`[data-training-field="${target}"]`)
          ?? panel.current?.querySelector<HTMLElement>('select,input,textarea')
        field?.scrollIntoView?.({block:'center'})
        field?.focus({preventScroll:true})
      })
    }
    window.addEventListener('studio:configure-training',open)
    return ()=>{
      window.removeEventListener('studio:configure-training',open)
      if(frame!==undefined) cancelAnimationFrame(frame)
    }
  },[])
  const id=useId(), {i18n}=useTranslation()
  const label=i18n.language.startsWith('ru')?'Настройки обучения':'Training settings'
  return <aside ref={panel} {...props} className={cn('config-panel studio-config',className)}>
    <button type="button" className="config-panel-toggle" aria-expanded={expanded} aria-controls={id} onClick={()=>setExpanded(!expanded)}><SlidersHorizontal className="h-4 w-4" aria-hidden="true"/><span>{label}</span><ChevronDown className={cn('ml-auto h-4 w-4 transition-transform',expanded&&'rotate-180')} aria-hidden="true"/></button>
    <div id={id} className="config-panel-content" data-expanded={expanded}>{children}</div>
  </aside>
}
