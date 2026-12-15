import {useState} from 'react'
import {api} from '@/api/client'
import type {CalibrationResult,RewardTerm,RewardRecipe} from '@/api/endpoints/pipelines'
import {Button} from '@/components/ui/button'

const demo = [
  {chosen:'blue',rejected:'red',reference:'blue'},
  {chosen:'six',rejected:'five',reference:'six'},
  {chosen:'Paris',rejected:'Rome',reference:'Paris',validation:true},
].map(pair=>JSON.stringify(pair)).join('\n')

export function CalibrationPanel({terms,kind,l,disabled,apply}:{
  terms:RewardTerm[];kind:'llm'|'vlm';l:(a:string,b:string)=>string;disabled:boolean;apply:(terms:RewardTerm[],neural?:RewardRecipe["neural"])=>void
}) {
  const [text,setText] = useState(demo)
  const [mode,setMode] = useState('linear')
  const key = JSON.stringify({terms,kind,text,mode})
  const [fitted,setFitted] = useState<{key:string;value:CalibrationResult}>()
  const result = fitted?.key===key ? fitted.value : undefined
  const [busy,setBusy] = useState(false)
  const [error,setError] = useState('')
  function edit(value:string) {
    setText(value)
    setFitted(undefined)
    setError('')
  }
  async function fit() {
    setBusy(true)
    setError('')
    try {
      const pairs = text.split('\n').filter(line=>line.trim()).map(line=>JSON.parse(line))
      setFitted({key,value:await api.calibrateRewards(kind,{terms},pairs,mode)})
    } catch (e) {setError(String(e))}
    finally {setBusy(false)}
  }
  return <details className="space-y-2 rounded border border-border p-3 text-xs">
    <summary className="font-semibold cursor-pointer">{l('Модель награды · подобрать веса по парам','Reward model · fit weights from pairs')}</summary>
    <label className="flex items-center gap-2"><input type="checkbox" checked={mode==='neural'} disabled={busy}
      onChange={e=>setMode(e.target.checked?'neural':'linear')}/>{l('Обучить нейросеть','Train neural reward head')}</label>
    {mode==='neural'?<p>{l('К награде правил прибавится прогноз MLP по символьным триграммам ответа и их совпадению с эталоном. Используются первые 4096 символов. Отметьте проверочные пары полем validation.','Adds a learned MLP score using character trigrams and reference overlap over the first 4096 characters. Mark held-out pairs with validation.')}</p>:
    <p>{l('Линейная модель использует текущие правила и их веса как начальные. До 256 пар JSONL. Отметьте проверочные пары полем validation. Внешние вызовы и regex отключены.','The linear model starts from the current rules and weights. Supply up to 256 JSONL pairs. Mark held-out pairs with validation. External calls and regex are excluded.')}</p>}
    <input type="file" accept=".jsonl" disabled={busy} aria-label="Preference JSONL" onChange={async e=>{
      const file=e.target.files?.[0]
      if (!file) return
      if (file.size>4000000) {setError('Max 4 MB');return}
      try {edit(await file.text())} catch(e){setError(String(e))}
    }}/>
    <textarea aria-label="chosen / rejected" className="font-mono" disabled={busy} rows={5} value={text} onChange={e=>edit(e.target.value)}/>
    <Button size="sm" variant="outline" disabled={busy||disabled} onClick={fit}>{l('Подобрать веса','Fit weights')}</Button>
    {error && <p role="alert" className="text-destructive">{error}</p>}
    {result && <>
      <p>{l('Правильно упорядочено до и после. Ничья не засчитывается.','Correctly ranked before and after. Ties do not count.')}</p>
      {(['train','validation'] as const).map(key=>{
        const s=result[key]
        return <p key={key}>{key} · {s.before} → {s.after} / {s.count} · Δ {s.mean_gap.toFixed(3)}</p>
      })}
      {result.validation.after<result.validation.before && <p className="rl-warning">{l('На проверке стало хуже.','Held-out accuracy declined.')}</p>}
      {result.recipe.neural?<p>MLP · 68 → 16 → 1</p>:terms.map(t=><p key={t.id}>{t.id} · {t.weight} → {result.recipe.terms.find(x=>x.id===t.id)?.weight??0}</p>)}
      <Button size="sm" disabled={busy||disabled} onClick={()=>result.recipe.neural?apply(result.recipe.terms,result.recipe.neural):apply(result.recipe.terms)}>{l('Перенести веса в редактор','Use weights in editor')}</Button>
    </>}
  </details>
}
