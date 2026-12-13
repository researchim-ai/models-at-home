import { useState, useEffect, useRef } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { ScrollArea } from '@/components/ui/scroll-area'
import { BookOpen, FileText, RefreshCw, Search } from 'lucide-react'
import { LessonMarkdown } from '@/components/notebooks/LessonMarkdown'
import { RequestError } from '@/components/RequestError'
import { api } from '@/api/client'

export function StudyCenter() {
  const { t, i18n } = useTranslation()
  const lang = i18n.language.startsWith('ru') ? 'ru' : 'en'
  const l = (ru: string, en: string) => lang === 'ru' ? ru : en
  const [selection, setSelection] = useState<{ path: string; lang: string } | null>(null)
  const [search, setSearch] = useState('')
  const selectedDoc = selection?.lang === lang ? selection.path : null
  const reader = useRef<HTMLDivElement>(null)
  const index = useQuery({ queryKey: ['study', 'index', lang], queryFn: () => api.studyIndex(lang), retry: false, staleTime: 60_000 })
  const document = useQuery({ queryKey: ['study', 'document', selectedDoc], queryFn: () => api.studyDocument(selectedDoc!), enabled: !!selectedDoc, retry: false, staleTime: 60_000 })
  const docs = index.data?.documents ?? []
  const visible = docs.filter(doc => doc.name.toLocaleLowerCase().includes(search.trim().toLocaleLowerCase()))
  const select = (path: string) => setSelection({ path, lang })
  useEffect(() => { reader.current?.scrollTo({ top: 0 }) }, [selectedDoc])

  return <div className="flex h-full min-h-0 flex-col md:flex-row">
    <aside aria-label={l('Библиотека материалов', 'Document library')} className="w-full md:w-72 shrink-0 border-b md:border-b-0 md:border-r border-border p-4 space-y-4">
      <div className="flex items-center justify-between gap-2">
        <div><h2 className="text-xs font-semibold uppercase tracking-wide">{t('study.title')}</h2><p className="text-xs text-muted-foreground mt-1">{l('Устройство моделей и обучение', 'Model architecture and training')}</p></div>
        <Button variant="ghost" size="icon" aria-label={l('Обновить материалы', 'Refresh documents')} disabled={index.isFetching} onClick={() => void index.refetch()}><RefreshCw className={`h-3.5 w-3.5 ${index.isFetching ? 'animate-spin' : ''}`} /></Button>
      </div>
      <div className="relative"><Search className="absolute left-3 top-3 h-3.5 w-3.5 text-muted-foreground" /><Input className="pl-9" aria-label={l('Поиск материалов', 'Search documents')} placeholder={l('Найти материал…', 'Find a document…')} value={search} onChange={event => setSearch(event.target.value)} /></div>
      {index.isError && <RequestError title={l('Не удалось загрузить библиотеку', 'Could not load the library')} error={index.error} pending={index.isFetching} onRetry={() => void index.refetch()} />}
      <ScrollArea className="max-h-48 md:max-h-none md:h-[calc(100vh-245px)]">
        <nav aria-label={l('Материалы', 'Documents')} className="space-y-1">
          {index.isLoading && <p role="status" className="text-sm text-muted-foreground p-3">{t('common.loading')}</p>}
          {visible.map(doc => <button key={doc.path} aria-current={selectedDoc === doc.path ? 'page' : undefined} onClick={() => select(doc.path)} className={`flex w-full items-center gap-2 rounded-lg px-3 py-2 text-sm transition-colors text-left ${selectedDoc === doc.path ? 'bg-accent text-accent-foreground' : 'text-muted-foreground hover:bg-accent/50 hover:text-foreground'}`}><FileText className="h-4 w-4 shrink-0" /><span>{doc.name}</span></button>)}
          {!index.isPending && !index.isError && visible.length === 0 && <div className="p-4 text-sm text-muted-foreground"><p>{docs.length ? l('Ничего не найдено', 'No matching documents') : l('Материалов пока нет', 'No documents yet')}</p>{search && <Button variant="ghost" size="sm" onClick={() => setSearch('')}>{l('Сбросить поиск', 'Clear search')}</Button>}</div>}
        </nav>
      </ScrollArea>
    </aside>
    <ScrollArea ref={reader} className="min-h-0 min-w-0 flex-1 p-4 md:p-8" aria-label={l('Текст материала', 'Document reader')} aria-busy={!!selectedDoc && document.isFetching}>
      {selectedDoc && document.isLoading ? <p role="status" className="text-sm text-muted-foreground">{t('common.loading')}</p> : selectedDoc && document.isError ? <RequestError title={l('Не удалось открыть материал', 'Could not open the document')} error={document.error} pending={document.isFetching} onRetry={() => void document.refetch()} /> : selectedDoc && document.data ? <article className="max-w-4xl mx-auto">
        <LessonMarkdown onDocumentLink={href => {
          if (!/^[^:#?]+\.md(?:#[^?]*)?$/i.test(href)) return false
          try {
            const base = new URL(selectedDoc, 'https://studio.invalid/')
            const target = new URL(href, base)
            if (target.origin !== base.origin) return false
            select(decodeURIComponent(target.pathname.slice(1)))
            return true
          } catch { return false }
        }}>{document.data.content}</LessonMarkdown>
      </article> : <div className="max-w-2xl mx-auto py-16 space-y-4"><BookOpen className="h-10 w-10 text-primary" /><h1 className="text-2xl font-semibold">{l('Разберитесь, как устроены модели', 'Understand how models work')}</h1><p className="text-muted-foreground">{l('Выберите материал в библиотеке. Здесь собраны объяснения архитектур, математика и примеры кода. Проверять идеи на практике можно в разделе «Ноутбуки».', 'Choose a document from the library for architecture explanations, mathematics, and code examples. Continue with hands-on experiments in Notebooks.')}</p><a className="inline-flex text-sm text-primary underline underline-offset-4" href="#/notebooks">{l('Открыть учебные ноутбуки', 'Open learning notebooks')} →</a></div>}
    </ScrollArea>
  </div>
}
