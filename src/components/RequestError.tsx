import { useTranslation } from 'react-i18next'
import { AlertCircle, RefreshCw } from 'lucide-react'
import { Button } from '@/components/ui/button'

export function RequestError({ title, error, onRetry, pending = false }: {
  title: string; error: unknown; onRetry: () => void; pending?: boolean
}) {
  const { i18n } = useTranslation()
  const ru = i18n.language.startsWith('ru')
  return <div role="alert" className="rounded-xl border border-destructive/30 bg-destructive/5 p-4 space-y-3">
    <p className="flex items-center gap-2 text-sm font-medium"><AlertCircle className="h-4 w-4 shrink-0 text-destructive" />{title}</p>
    <p className="text-xs text-muted-foreground">{ru ? 'Проверьте подключение к backend и повторите попытку.' : 'Check the backend connection and try again.'}</p>
    {error instanceof Error && <details className="text-xs text-muted-foreground"><summary className="cursor-pointer">{ru ? 'Подробности' : 'Details'}</summary><pre className="mt-2 whitespace-pre-wrap break-words">{error.message}</pre></details>}
    <Button variant="outline" size="sm" disabled={pending} onClick={onRetry}><RefreshCw className={`h-3.5 w-3.5 ${pending ? 'animate-spin' : ''}`} />{ru ? 'Повторить' : 'Try again'}</Button>
  </div>
}
