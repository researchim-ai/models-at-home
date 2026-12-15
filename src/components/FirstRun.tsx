import { useState } from 'react'
import { Link } from 'react-router-dom'
import { X } from 'lucide-react'
import { useCopy } from '@/components/lab/Common'

const key = 'mah-first-run-complete'
export function FirstRun() {
  const l = useCopy()
  const [visible, setVisible] = useState(()=>!!window.electronAPI && !localStorage.getItem(key))
  if (!visible) return null
  const dismiss = () => { setVisible(false); localStorage.setItem(key, '1') }
  return <aside className="flex items-start gap-3 border-b bg-muted/50 px-5 py-3 text-xs">
    <div className="grow space-y-2">
      <strong>{l('Первый эксперимент','First experiment')}</strong>
      <p>{l('Проверьте окружение или обучите небольшой энкодер на встроенных данных. Для демо достаточно CPU.',
        'Check your environment or train a small encoder on built-in data. The demo runs on CPU.')}</p>
      <div className="flex flex-wrap gap-4 text-primary underline">
        <Link to="/settings">{l('Диагностика','Diagnostics')}</Link>
        <Link to="/self-supervised">{l('Попробовать JEPA','Try JEPA')}</Link>
        <Link to="/notebooks">{l('Открыть уроки','Open lessons')}</Link>
      </div>
    </div>
    <button aria-label={l('Скрыть подсказку','Dismiss getting started')} onClick={dismiss}><X size={16}/></button>
  </aside>
}
