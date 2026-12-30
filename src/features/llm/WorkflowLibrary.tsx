import {useState} from 'react'
import {useMutation,useQuery,useQueryClient} from '@tanstack/react-query'
import {Bookmark,Trash2} from 'lucide-react'
import {api} from '@/api/client'
import type {Draft} from '@/api/endpoints/workflows'
import {useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'

export function WorkflowLibrary({draft,apply}:{draft:Draft;apply:(value:Draft)=>void}){
  const c=useCopy()
  const [open,setOpen]=useState(false)
  const [name,setName]=useState('')
  const [message,setMessage]=useState('')
  const [confirm,ask]=useState('')
  const [undo,setUndo]=useState<Draft>()
  const cache=useQueryClient()
  const queryKey=['workflow-library']
  const all=useQuery({queryKey,queryFn:api.workflowTemplates,enabled:open})
  const items=all.data?.filter(t=>t.request.modality===draft.modality)
  const refresh=()=>cache.invalidateQueries({queryKey})
  const save=useMutation({mutationFn:api.workflowSave,onSuccess:()=>{
    setName('');setMessage(c('Сохранено в рабочей папке','Saved in the workspace'));void refresh()
  }})
  const remove=useMutation({mutationFn:api.workflowRemove,onSuccess:()=>{
    ask('');setMessage(c('Шаблон удалён. История запусков сохранена.','Template removed. Run history is unchanged.'));void refresh()
  }})
  return <div className="wf-library">
    <div className="qs-row">
      <Button variant="ghost" size="sm" aria-expanded={open} onClick={()=>setOpen(!open)}>
        <Bookmark size={14}/>{c('Библиотека пайплайнов','Pipeline library')}
      </Button>
      {message && <small role="status">{message}</small>}
      {undo && <Button variant="outline" size="sm" onClick={()=>{apply(undo);setUndo(undefined);setMessage('')}}>{c('Вернуть настройки','Undo')}</Button>}
    </div>
    {open && <div className="wf-library-body">
      <small>{c('Сохраняются настройки, пути к данным и модели. При открытии студия проверит их заново.','Templates store settings and paths to data and models. Studio rechecks them on load.')}</small>
      <form className="qs-row" onSubmit={e=>{e.preventDefault();if(name.trim()&&!save.isPending)save.mutate({name:name.trim(),request:draft})}}>
        <input aria-label={c('Название пайплайна','Pipeline name')} placeholder={c('Название пайплайна','Pipeline name')} maxLength={80}
          value={name} onChange={e=>{setName(e.target.value);save.reset();setMessage('')}}/>
        <Button type="submit" disabled={!name.trim()||save.isPending}>{c('Сохранить копию','Save copy')}</Button>
      </form>
      {items?.map(({id,name,request:d})=><div key={id} className="qs-row wf-template">
        <div><b>{name}</b><small>{d.modality==='vla'?d.environment:d.model_path.split(/[/\\]/).pop()+' · '+d.backend} · {d.modality==='vla'?'BC':'SFT'} {d.sft_steps} · {d.modality==='vla'?'GRPO':d.algorithm.toUpperCase()} {d.policy_steps} · seed {d.seed}</small></div>
        {confirm===id?<><Button variant="outline" size="sm" disabled={remove.isPending} onClick={()=>remove.mutate(id)}>{c('Удалить шаблон','Delete template')}</Button>
          <Button size="sm" variant="ghost" onClick={()=>ask('')}>{c('Отмена','Cancel')}</Button></>:<>
          <Button size="sm" variant="outline" onClick={()=>{setUndo(draft);apply(d);setOpen(false);setMessage(name)}}>{c('Открыть','Open')}</Button>
          <Button size="sm" variant="ghost" aria-label={c('Удалить','Delete')+' '+name} onClick={()=>ask(id)}><Trash2 size={14}/></Button></>}
      </div>)}
      {(all.error||save.error||remove.error) && <p role="alert">{all.error?.message||save.error?.message||remove.error?.message}</p>}
    </div>}
  </div>
}
