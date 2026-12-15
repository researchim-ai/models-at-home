import { useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { BookOpen, FlaskConical, Activity } from 'lucide-react'
import { api } from '@/api/client'
import type { PolicyOption, Lesson } from '@/api/endpoints/pipelines'
import { Input } from '@/components/ui/input'

type Kind = 'llm' | 'vlm'
const modes = {
  rollout: ['Reward groups', 'Группы ответов'],
  online: ['Generated pairs', 'Генерация пар'],
  pairs: ['Labelled pairs', 'Готовые пары'],
  teacher: ['Teacher responses', 'Ответы учителя'],
}

export function usePolicies() {
  return useQuery({ queryKey: ['training','objectives'], queryFn: api.trainingObjectives, staleTime: 60000 })
}

export function LessonBody({lesson}: {lesson:Lesson}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  return <div className="space-y-3 leading-relaxed">
    <p>{lesson.use}</p>
    <code className="block rounded-md border bg-muted/50 px-3 py-2 break-words">{lesson.formula}</code>
    <div>
      <h4 className="flex items-center gap-2 font-semibold"><FlaskConical size={15}/>{ru?'Мини-эксперимент':'Try an experiment'}</h4>
      <p className="mt-1 text-muted-foreground">{lesson.experiment}</p>
    </div>
    <div>
      <h4 className="flex items-center gap-2 font-semibold"><Activity size={15}/>{ru?'Что проверить':'What to check'}</h4>
      <p className="mt-1 text-muted-foreground">{lesson.diagnostic}</p>
    </div>
  </div>
}

export function PolicyLesson({policy, kind}: {policy:PolicyOption; kind:Kind}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const lesson = policy.guide?.[ru?'ru':'en']
  const row = policy.examples?.[kind]
  return <div className="space-y-4">
    {lesson && <LessonBody lesson={lesson}/>}
    {ru && policy.example_ru && policy.example_ru !== lesson?.experiment &&
      <p className="leading-relaxed">{policy.example_ru}</p>}
    {policy.example_rewards && <p className="text-xs text-muted-foreground">
      {ru?'Награды для проверки в ноутбуке':'Notebook reward sample'} <code>{JSON.stringify(policy.example_rewards)}</code>
    </p>}
    {row && <div>
      <h4 className="font-semibold">{ru?'Одна строка JSONL':'One JSONL row'} · {kind.toUpperCase()}</h4>
      <pre className="mt-2 select-all whitespace-pre-wrap break-all rounded-md border bg-muted/50 p-3 text-xs">{JSON.stringify(row)}</pre>
      {kind==='vlm' && <p className="mt-1 text-muted-foreground">{ru?'Замените sky.jpg путём к своему изображению.':'Replace sky.jpg with your image path.'}</p>}
    </div>}
    <div className="flex flex-wrap gap-2 text-xs text-muted-foreground">
      {policy.native_only && <span>{ru?'Одно устройство · без pure FP16':'Single device · no pure FP16'}</span>}
      {policy.needs_reference && <span>{ru?'Нужна опорная модель':'Reference policy required'}</span>}
      {policy.paper && <a className="text-primary underline" href={'https://arxiv.org/abs/'+policy.paper} target="_blank" rel="noreferrer">arXiv {policy.paper} ↗</a>}
    </div>
  </div>
}

export function AlgorithmGuide({kind, current}: {kind:Kind; current?:string}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const query = usePolicies()
  const [search, setSearch] = useState('')
  const [picked, setPicked] = useState('')
  const policies = Array.isArray(query.data) ? query.data : []
  const visible = policies.filter(p => [p.id, p.label, p.description, p.description_ru, p.guide?.ru.use, p.guide?.en.use]
    .join(' ').toLowerCase().includes(search.trim().toLowerCase()))
  const active = visible.find(p=>p.id===(picked || current)) ?? visible[0]
  if (query.isPending) return <p role="status">{ru?'Загружаем методы…':'Loading methods…'}</p>
  if (!policies.length) return <div role="alert">{ru?'Каталог недоступен. ':'Catalog unavailable. '}
    <button className="underline" onClick={()=>void query.refetch()}>{ru?'Повторить':'Retry'}</button></div>
  const placeholder = ru?'Поиск по названию или задаче':'Search by name or task'
  return <section className="rounded-xl border bg-card p-4 text-sm">
    <header className="mb-4 flex flex-wrap items-center justify-between gap-3">
      <h2 className="flex items-center gap-2 font-semibold"><BookOpen size={18}/>{ru?'Алгоритмы посттренинга':'Post-training methods'} · {visible.length}</h2>
      <Input type="search" className="max-w-xs" aria-label={placeholder} placeholder={placeholder}
        value={search} onChange={event=>setSearch(event.target.value)}/>
    </header>
    {active ? <div className="grid gap-5 lg:grid-cols-[14rem_minmax(0,1fr)]">
      <nav className="max-h-64 space-y-3 overflow-auto pr-1 lg:max-h-[34rem]" aria-label={ru?'Методы':'Methods'}>
        {Object.entries(modes).map(([mode,labels])=>{
          const rows = visible.filter(p=>(p.mode ?? 'rollout')===mode)
          return rows.length>0 && <div key={mode}>
            <h3 className="mb-1 px-2 text-xs font-medium text-muted-foreground">{labels[ru?1:0]}</h3>
            {rows.map(p=><button type="button" key={p.id} aria-pressed={p.id===active.id}
              className="flex w-full items-center justify-between gap-1 rounded-md p-2 text-left hover:bg-muted aria-pressed:bg-primary/10 aria-pressed:text-primary"
              onClick={()=>setPicked(p.id)}>{p.label}
              {current===p.id && <span className="text-xs">{ru?'Выбран':'In use'}</span>}</button>)}
          </div>
        })}
      </nav>
      <article className="min-w-0 max-w-3xl space-y-4" aria-live="polite">
        <h3 className="text-xl font-semibold">{active.label} {active.version && <span className="text-xs text-muted-foreground">v{active.version}</span>}</h3>
        <p>{ru?active.description_ru:active.description}</p>
        <PolicyLesson policy={active} kind={kind}/>
        <details className="border-t pt-3 text-xs leading-relaxed">
          <summary className="cursor-pointer font-medium">{ru?'Как читать формулы':'Reading the formulas'}</summary>
          <p className="mt-2">{ru
            ? 'r — награда за ответ. A — преимущество, которое задаёт направление обновления. G — число ответов на один запрос. L — потери, которые минимизирует обучение. log p — логарифм вероятности токена.'
            : 'r is the reward, A the advantage guiding the update, G the responses per prompt, L the loss to minimize and log p the token log probability.'}</p>
          <p>{ru?'В карточке показана ключевая часть расчёта. Полную реализацию можно открыть в экспортированном ноутбуке.':'This card highlights one part of the calculation. See the exported notebook for the full implementation.'}</p>
        </details>
      </article>
    </div> : <p role="status">{ru?'Совпадений нет. Измените запрос.':'No matches. Try a different query.'}</p>}
  </section>
}
