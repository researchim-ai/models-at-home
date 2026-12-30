import {useState} from 'react'
import {Field, useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import type {AgentBenchmarkConfig, TerminalTask} from '@/api/agent-benchmark-types'

export function TerminalTasks({tasks, config, change}: {
  tasks:TerminalTask[]
  config:AgentBenchmarkConfig
  change:(patch:Partial<AgentBenchmarkConfig>)=>void
}) {
  const l = useCopy()
  const [query, setQuery] = useState('')
  const [cpuOnly, setCpuOnly] = useState(false)
  const ids = config.task_ids
  const visible = tasks.filter(t => (!cpuOnly || !t.gpus) && t.id.includes(query.trim().toLowerCase()))
  const selected = tasks.filter(t => !ids.length || ids.includes(t.id)).slice(0, config.limit ?? undefined)
  const cpus = Math.max(...selected.map(t => t.cpus))
  const ram = Math.ceil(Math.max(...selected.map(t => t.memory_mb)) / 1024)
  const disk = Math.max(...selected.map(t => t.storage_mb)) / 1024
  const gpu = [...new Set(selected.flatMap(t => t.gpu_types))].join(', ')
  const setIds = (next:string[]) => change({task_ids:next, limit:next.length || 1})

  return <section className="space-y-3 rounded-lg border border-border p-3 text-xs">
    <div className="flex items-end gap-3">
      <div className="flex-1"><Field label={l('Поиск задач', 'Search tasks')} value={query} onChange={setQuery}/></div>
      <label className="flex items-center gap-2 pb-2"><input type="checkbox" checked={cpuOnly}
        onChange={e=>setCpuOnly(e.target.checked)}/>{l('Только CPU', 'CPU only')}</label>
    </div>
    <div className="flex flex-wrap gap-2">
      <Button size="sm" variant="outline" disabled={!visible.length}
        onClick={()=>setIds(visible.map(t=>t.id))}>{l('Выбрать найденные', 'Select matches')} ({visible.length})</Button>
      <Button size="sm" variant="ghost" onClick={()=>setIds([])}>{l('Сбросить выбор', 'Clear selection')}</Button>
    </div>
    <div className="max-h-56 divide-y divide-border overflow-auto">
      {visible.map(t=><label key={t.id} className="flex cursor-pointer flex-wrap items-center gap-2 p-2 hover:bg-muted">
        <input type="checkbox" checked={ids.includes(t.id)}
          onChange={e=>setIds(e.target.checked ? [...ids,t.id] : ids.filter(id=>id!==t.id))}/>
        <span className="flex-1 break-all font-mono">{t.id.split('/')[1]}</span>
        <span className="text-muted-foreground">{t.cpus} CPU · {t.memory_mb/1024} GiB {t.gpu_types.join(', ')}</span>
      </label>)}
      {!visible.length && <p>{l('Совпадений нет', 'No matches')}</p>}
    </div>
    <div aria-live="polite" className="space-y-1 rounded bg-muted p-3">
      <strong>{l('В запуске', 'In this run')} · {selected.length} / {tasks.length}</strong>
      {!ids.length && <p>{l('Без выбора берутся первые задачи по порядку в каталоге.', 'With no selection the run starts at the top of the catalog.')}</p>}
      {selected.length>0 && <>
        <p className="break-all">{selected.map(t=>t.id.split('/')[1]).join(', ')}</p>
        <p>{cpus} CPU · {ram} GiB RAM · {disk} GiB {l('на диске','storage')} {gpu}</p>
        {(cpus>config.cpus || ram>config.memory_gib) && <Button size="sm" variant="outline"
          onClick={()=>change({cpus:Math.max(config.cpus,cpus), memory_gib:Math.max(config.memory_gib,ram)})}>
          {l('Поднять лимиты Docker', 'Raise Docker limits')}</Button>}
      </>}
    </div>
  </section>
}
