import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { useMutation } from '@tanstack/react-query'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { FlaskConical } from 'lucide-react'
import { api } from '@/api/client'
import type { PlaygroundInput, PlaygroundResult, PolicyOption } from '@/api/endpoints/pipelines'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { MethodParameters } from './PreferencePanel'
import { usePolicies } from './AlgorithmGuide'

const colors = ['#d73535','#168579','#6574ca','#b67818']
const fmt = (n:number) => Number(n.toPrecision(5)).toString()
const list = (s:string) => s.trim() ? s.trim().split(/[\s,;]+/).map(Number) : []

export function AlgorithmPlayground({current}: {current?:string}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const query = usePolicies()
  const policies = Array.isArray(query.data) ? query.data : []
  const [picked,setPicked] = useState('')
  const active = policies.find(p=>p.id===(picked || current)) ?? policies[0]
  if (query.isPending) return <p role="status">{ru?'Загружаем методы…':'Loading methods…'}</p>
  if (!active) return <Button onClick={()=>void query.refetch()}>{ru?'Повторить загрузку':'Retry loading'}</Button>
  return <section className="space-y-4 rounded-xl border bg-card p-4 text-sm">
    <div className="flex flex-wrap items-center justify-between gap-3">
      <h2 className="flex items-center gap-2 font-semibold"><FlaskConical size={18}/>Algorithm Playground</h2>
      <Select aria-label="Playground method" className="max-w-xs" value={active.id}
        options={policies.map(p=>({value:p.id,label:p.label}))} onChange={e=>setPicked(e.target.value)}/>
    </div>
    <p className="text-muted-foreground">{ru
      ? 'Проверьте функцию потерь на искусственных данных. Расчёт на CPU не загружает модель и не меняет настройки обучения.'
      : 'Test a loss on synthetic data. This CPU calculation loads no model and leaves training settings unchanged.'}</p>
    <Experiment key={active.id+':'+policies.map(p=>p.id+'@'+p.version).join(',')} active={active} policies={policies} ru={ru}/>
  </section>
}

function Experiment({active,policies,ru}: {active:PolicyOption; policies:PolicyOption[]; ru:boolean}) {
  const t = (a:string,b:string)=>ru?a:b
  const rollout = active.mode==='rollout'
  const scored = rollout || active.mode==='online'
  const initial = scored ? active.example_rewards ?? [0,0,0,1] : active.mode==='teacher'?[1]:[1,0]
  const [raw,setRaw] = useState(initial.join(', '))
  const [sizes,setSizes] = useState(initial.map(()=>3).join(', '))
  const [focus,setFocus] = useState(initial.indexOf(Math.max(...initial)))
  const [methods,setMethods] = useState([active.id])
  const [params,setParams] = useState<Record<string,Record<string,number>>>({})
  const [options,setOptions] = useState<Record<string,string>>({})
  const rewards = list(raw)
  const lengths = list(sizes)
  const selected = methods.map(id=>policies.find(p=>p.id===id)!)
  const choices = policies.filter(p=>p.mode===active.mode)
  const input:PlaygroundInput = {
    parameters:Object.fromEntries(methods.filter(id=>params[id]).map(id=>[id,params[id]])),
    methods, rewards, lengths, focus, delta:0, spread:0, reference_delta:0, threshold:.5, expired:0,
    ...Object.fromEntries(Object.entries(options).filter(([,v])=>v!=='').map(([k,v])=>[k,Number(v)])),
  }
  const run = useMutation({mutationFn:api.playground, retry:false})
  const valid = (!scored || rewards.length>=2) && rewards.length<=16 && rewards.length===lengths.length &&
    focus<rewards.length && rewards.every(r=>Number.isFinite(r)&&Math.abs(r)<=1000) &&
    lengths.every(n=>Number.isInteger(n)&&n>=1&&n<=64)
  const field = (key:keyof PlaygroundInput,label:string,min:number,max:number,step:number,value='') =>
    <label className="space-y-1">{label}<Input type="number" step={step} min={min} max={max}
      placeholder={t('По методу','Method default')} value={options[key]??value}
      onChange={e=>setOptions({...options,[key]:e.target.value})}/></label>
  const results = JSON.stringify(input)===JSON.stringify(run.variables) ? run.data : undefined
  return <form className="space-y-4" onSubmit={e=>{e.preventDefault(); if(valid&&!run.isPending)run.mutate(input)}}>
    <p className="text-sm">{ru?active.description_ru:active.description} <code>{active.guide?.[ru?'ru':'en'].formula}</code></p>
    {choices.length>1 && <fieldset className="flex flex-wrap gap-2">
      <legend className="mb-2 font-medium">{t('Сравнение на одинаковых данных · до 4 методов','Compare on identical inputs · up to 4 methods')}</legend>
      {choices.map(p=><button type="button" className="rounded-full border px-3 py-1 text-xs aria-pressed:border-primary aria-pressed:bg-primary/10 disabled:opacity-60"
        aria-pressed={methods.includes(p.id)} key={p.id} disabled={p.id===active.id || (!methods.includes(p.id)&&methods.length===4)}
        onClick={()=>setMethods(methods.includes(p.id)?methods.filter(m=>m!==p.id):[...methods,p.id])}>{p.label}</button>)}
    </fieldset>}
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
      {scored && <label className="space-y-1">{t('Награды · от 2 до 16','Rewards · 2 to 16')}<Input value={raw} onChange={e=>{
        const values=list(e.target.value)
        setRaw(e.target.value)
        if(values.length && values.length<=16 && values.length!==rewards.length) {
          setSizes(values.map((_,i)=>lengths[i]??3).join(', '))
          setFocus(Math.min(focus,values.length-1))
        }
      }}/></label>}
      <label className="space-y-1">{t('Длины ответов · 1–64','Response lengths · 1–64')}<Input value={sizes} onChange={e=>setSizes(e.target.value)}/></label>
      <label className="space-y-1">{t('Меняемый ответ','Response to vary')}<Select value={String(focus)}
        options={rewards.slice(0,16).map((_,i)=>({value:String(i),label:scored?'#'+(i+1):active.mode==='teacher'?'Teacher':i?'Rejected':'Chosen'}))}
        onChange={e=>setFocus(Number(e.target.value))}/></label>
      {field('delta','Δ log p',-1,1,.0001,'0')}
      {rollout && field('spread',t('Разброс по токенам ±','Token spread ±'),0,.9,.01,'0')}
      {(rollout || selected.some(p=>p.needs_reference)) && field('reference_delta','Δ log p · reference',-1,1,.01,'0')}
      {rollout && field('kl','KL',0,10,.001)}
      {rollout && selected.some(p=>p.clipping!=='smooth') && field('clip',t('Запрошенный clip ε','Requested clip ε'),.00001,.99,.00001)}
      {selected.some(p=>p.retry) && <>
        {field('threshold',t('Порог успеха','Success threshold'),-1000,1000,.01,'0.5')}
        {field('expired',t('Старые ошибки','Expired failures'),0,10000,1,'0')}
      </>}
      {selected.some(p=>p.controls?.length) && field('beta','β / λ',.01,10,.01)}
      {selected.some(p=>p.controls?.some(c=>c.key==='preference_margin')) && field('margin','γ',0,10,.01)}
    </div>
    {selected.map(p=>p.parameters?.length ? <fieldset key={p.id} className="grid gap-3 rounded-lg border p-3 sm:grid-cols-2">
      <legend className="px-1 text-xs font-medium">{p.label}</legend>
      <MethodParameters policy={p} values={params[p.id]} change={v=>setParams({...params,[p.id]:v})}/>
    </fieldset> : null)}
    <p className="text-xs leading-relaxed text-muted-foreground">{t(
      'Исходный log p каждого токена равен −2. Δ сдвигает все токены одного ответа. Длины задаются через запятую. Пустые параметры сохраняют настройки метода.',
      'Each token starts at log p = −2. Δ shifts all tokens of one answer. Separate lengths with commas. Blank overrides keep method defaults.')}
      {rollout && t(' Разброс плавно меняет сдвиг от −s до +s внутри ответа, сохраняя его среднее. Попробуйте 0.5 для GRPO и GSPO.', ' Spread ramps from −s to +s within each response, keeping its mean unchanged. Try 0.5 with GRPO and GSPO.')}
      {selected.some(p=>p.base==='sdpo') && t(' У SDPO синтетический учитель с log p = −1.9.',' SDPO uses a synthetic teacher with log p = −1.9.')}
      {active.mode==='online' && t(' Участвуют только лучший и худший ответы.',' Only the best and worst responses contribute.')}
    </p>
    {!valid && <p role="alert">{t('Проверьте награды и укажите одну целую длину для каждого ответа.','Check rewards and supply one integer length per response.')}</p>}
    <Button type="submit" disabled={!valid||run.isPending}>{run.isPending?t('Считаем на CPU…','Computing on CPU…'):t('Рассчитать','Calculate')}</Button>
    {run.error && JSON.stringify(input)===JSON.stringify(run.variables) && <p role="alert" className="text-destructive">{run.error.message}</p>}
    {results && <Results results={results} policies={selected} delta={input.delta} ru={ru}/>}
  </form>
}

function Results({results,policies,delta,ru}: {results:PlaygroundResult[];policies:PolicyOption[];delta:number;ru:boolean}) {
  const [zoom,setZoom]=useState(false)
  const [metric,setMetric]=useState<'loss'|'gradient'>('loss')
  const values = results.filter(r=>!r.skipped)
  if (!values.length) return <p role="status">{ru?'Все награды равны. Пара пропущена.':'All rewards tied. Pair skipped.'}</p>
  const data = values[0].curve.map(({x},i)=>({x,...Object.fromEntries(values.map((r,j)=>['v'+j,r.curve[i][metric]]))}))
  const range = zoom ? .001 : 1
  const max = Math.max(1e-12,...values.flatMap(r=>r.gradients.flat().map(Math.abs)))
  return <div className="space-y-4 border-t pt-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <h3 className="font-semibold">{ru?'Сдвиг log p выбранного ответа':'Log p shift of selected response'}</h3>
      <label className="flex items-center gap-1"><input type="checkbox" checked={zoom} onChange={e=>setZoom(e.target.checked)}/>±0.001</label>
      <Select aria-label="Chart metric" className="max-w-52" value={metric}
        onChange={e=>setMetric(e.target.value as typeof metric)}
        options={[{value:'loss',label:'Loss'},{value:'gradient',label:'∂ Loss / ∂ Δ'}]}/>
    </div>
    <div className="h-56"><ResponsiveContainer width="100%" height="100%">
      <LineChart data={data}>
        <CartesianGrid vertical={false} strokeDasharray="3 3" opacity={.3}/>
        <XAxis type="number" dataKey="x" allowDataOverflow domain={[-range,range]}/><YAxis width={72} domain={['auto','auto']} tickFormatter={fmt}/>
        <Tooltip/><ReferenceLine x={delta} stroke="currentColor" strokeDasharray="4 4"/>
        {values.map((r,i)=><Line key={r.id} name={policies.find(p=>p.id===r.id)?.label} dataKey={'v'+i}
          stroke={colors[i]} strokeWidth={2} dot={false} isAnimationActive={false}/>)}
      </LineChart>
    </ResponsiveContainer></div>
    <p className="text-xs text-muted-foreground">{ru
      ? 'Сравнивайте форму кривых. Шкалы loss различаются. Красный градиент положительный, синий отрицательный. При спуске отрицательный градиент повышает log p. Нажмите на строку для точных значений.'
      : 'Compare curve shapes. Loss scales differ. Red gradients are positive, blue negative. Under descent a negative gradient increases log p. Expand rows for exact values.'}</p>
    {values.map((r,i)=><div key={r.id} className="space-y-2 rounded-lg border p-3">
      <div className="flex justify-between font-semibold"><span style={{color:colors[i]}}>{policies.find(p=>p.id===r.id)?.label}</span>
        <span>Loss {fmt(r.loss)}</span></div>
      {r.kl != null && <p className="text-xs text-muted-foreground">KL {r.kl}{r.clip && ' · clip −'+r.clip[0]+' / +'+r.clip[1]}</p>}
      {r.uniform && <p className="text-xs text-warning">{ru?'Нет контраста наград. Дополнительные слагаемые могут давать градиент.':'No reward contrast. Auxiliary terms may still contribute gradients.'}</p>}
      {r.gradients.map((row,j)=><details key={j}>
        <summary className="cursor-pointer text-xs tabular-nums">#{j+1} {r.advantages && ' · A '+fmt(r.advantages[j])}
          {' · Σ∇ '+fmt(row.reduce((a,b)=>a+b,0))}
          {!r.indices.includes(j) && (ru?' · пропущен':' · skipped')}
          <span className="mt-1 flex gap-px">{row.map((v,k)=><span key={k} className="h-3 min-w-0 flex-1 rounded-sm"
            title={'#'+(k+1)+' · '+fmt(v)} style={{backgroundColor:v===0?'#939393':v>0?'#d73535':'#347bc5',opacity:.18+.82*Math.abs(v)/max}}/>)}</span>
        </summary>
        <code className="block break-all py-2 text-xs">{row.map(fmt).join(', ')}</code>
      </details>)}
    </div>)}
  </div>
}
