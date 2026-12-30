import {useState} from 'react'
import {saveBlob, useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import type {PolicyRow, PolicySnapshot} from '@/api/policy-inspector'

type Group = PolicySnapshot['groups'][string]

export function trajectory(group:Group, row:PolicyRow) {
  if (group.vision || !group.messages?.length || group.messages.at(-1)?.role!=='user' ||
      row.more_calls!==false || row.shortened || !row.text.trim()) return null
  const messages = [...group.messages]
  for(const call of row.calls ?? []) {
    if(call.truncated!==false || call.observation==null) return null
    messages.push({role:'assistant',content:(call.tool??'LOOKUP')+' '+call.key},
      {role:'user',content:'Observation: '+call.observation})
  }
  messages.push({role:'assistant',content:row.text})
  return {messages}
}

// Compare an action only in the same context. Later observations can depend on that action.
export function preferencePair(group:Group, better:PolicyRow, worse:PolicyRow) {
  if(better.group!==worse.group || !(better.reward>worse.reward)) return null
  const a = trajectory(group,better)?.messages
  const b = trajectory(group,worse)?.messages
  if(!a || !b) return null
  for(let i=0;i<Math.min(a.length,b.length);i++) {
    if(a[i].role!==b[i].role) return null
    if(a[i].content===b[i].content) continue
    if(a[i].role!=='assistant' || a[i].content.trim()===b[i].content.trim()) return null
    const prompt = i===1 ? a[0].content : a.slice(0,i).map(m=>m.role+': '+m.content).join('\n')
    return {prompt,chosen:a[i].content,rejected:b[i].content}
  }
  return null
}

function download(data:unknown, filename:string) {
  void saveBlob(new Blob([JSON.stringify(data)+'\n'],{type:'application/x-ndjson'}),filename+'.jsonl')
}

export function TrajectoryExport({step,row}:{step:PolicySnapshot;row:PolicyRow}) {
  const l = useCopy()
  const [index,setIndex] = useState(0)
  const [turn,setTurn] = useState(0)
  const group = step.groups[row.group]
  const sft = trajectory(group,row)
  if(!sft) return row.calls?.length ? <p className="text-muted-foreground">{l(
    'Для экспорта нужен полный текстовый диалог с записью наблюдений. Траектории с изображениями доступны в инспекторе.',
    'Export requires a complete text dialogue with recorded observations. Image trajectories are available in the inspector.'
  )}</p> : null
  const pairs = step.rows.flatMap((other,i)=>{
    const data = preferencePair(group,row,other)
    return data ? [{data,i,reward:other.reward}] : []
  })
  const pair = pairs[index] ?? pairs[0]
  const start = group.messages!.length-1
  const replay = sft.messages.slice(start)
  const file = 'step-'+step.step+'-response-'+(step.rows.indexOf(row)+1)
  return <details className="rounded-lg border p-3 space-y-3">
    <summary className="cursor-pointer font-medium">{l('Повтор и экспорт','Replay and export')} · SFT / DPO</summary>
    {replay.slice(0,turn+1).map((m,i)=><p key={i} className="break-all whitespace-pre-wrap">
      <strong>{m.role}</strong> · {m.content}
    </p>)}
    <label className="flex items-center gap-3">
      {turn+1} / {replay.length}
      <input className="flex-1 accent-primary" type="range" min={0} max={replay.length-1}
        value={turn} onChange={e=>setTurn(+e.target.value)}/>
    </label>
    <p>{l('SFT сохранит диалог целиком, включая демонстрации и наблюдения. Проверьте ответ перед обучением.',
      'SFT includes the entire dialogue, demonstrations and observations. Check the answer before training.')}</p>
    <Button size="sm" variant="outline" onClick={()=>download(sft,file+'-sft')}>SFT · JSONL</Button>
    {pair ? <>
      <p>{l('DPO сравнивает первое различающееся действие в общем контексте. Предпочтение основано на итоговой награде.',
        'DPO compares the first different action in the shared context. Preference is based on final reward.')}</p>
      <select aria-label="Rejected" className="rounded border bg-background p-2" value={index} onChange={e=>setIndex(+e.target.value)}>
        {pairs.map((p,j)=><option key={p.i} value={j}>#{p.i+1} · {p.reward}</option>)}
      </select>
      <pre className="whitespace-pre-wrap break-all">+ {pair.data.chosen}{'\n'}− {pair.data.rejected}</pre>
      <Button size="sm" variant="outline" onClick={()=>download(pair.data,file+'-vs-'+(pair.i+1)+'-dpo')}>DPO · JSONL</Button>
    </> : <p>{l('Для DPO выберите ответ с наградой выше другого ответа из той же группы в этом шаге.',
      'For DPO select a response that outscores another response from this group in the same step.')}</p>}
  </details>
}
