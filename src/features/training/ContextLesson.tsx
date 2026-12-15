import { type ReactNode } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { BookOpen } from 'lucide-react'
import { api } from '@/api/client'
import { useTrainingStore } from '@/stores/trainingStore'
import { LessonBody, PolicyLesson, usePolicies } from './AlgorithmGuide'

function Disclosure({label, children}: {label:string; children:ReactNode}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  return <details className="mb-4 rounded-lg border bg-card px-4 py-3 text-sm">
    <summary className="cursor-pointer font-medium">
      <BookOpen className="mx-2 inline text-primary" size={16}/>
      {label} · {ru?'Как работает и что проверить':'How it works and what to check'}
    </summary>
    <div className="mt-4 max-w-3xl space-y-3">{children}</div>
  </details>
}

export function ContextLesson({area, id, paper}: {
  area:'stages'|'vla'|'world'|'diffusion'; id:string; paper?:string
}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const query = useQuery({queryKey:['training','guides'], queryFn:api.trainingGuides, staleTime:60000})
  const guide = query.data?.[area]?.[id]
  return <Disclosure label={guide?.label ?? (ru?'Метод':'Method')}>
      {guide ? <>
        <LessonBody lesson={ru ? guide.ru : guide.en}/>
        {paper && <a className="block text-primary underline" href={paper} target="_blank" rel="noreferrer">{ru?'Статья':'Paper'} ↗</a>}
      </> : query.isPending ? <p role="status">{ru?'Загрузка…':'Loading…'}</p>
        : <button type="button" className="underline" onClick={()=>void query.refetch()}>{ru?'Справка недоступна. Повторить':'Guide unavailable. Retry'}</button>}
  </Disclosure>
}

export function CurrentPolicy({kind,id}: {kind:'llm'|'vlm'; id:string}) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const {data} = usePolicies()
  const policy = Array.isArray(data) ? data.find(p=>p.id===id) : undefined
  return policy?.guide && <Disclosure label={policy.label}>
    <p>{ru ? policy.description_ru : policy.description}</p>
    <PolicyLesson policy={policy} kind={kind}/>
  </Disclosure>
}

export function TextLesson() {
  const stage = useTrainingStore(s=>s.config.stage)
  const id = useTrainingStore(s=>s.config.grpo_algorithm)
  return stage==='grpo' ? <CurrentPolicy kind="llm" id={id ?? 'grpo'}/> : <ContextLesson area="stages" id={stage ?? 'pretrain'}/>
}
