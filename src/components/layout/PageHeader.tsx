import { useId, type ReactNode } from 'react'
import type { LucideIcon } from 'lucide-react'
import { cn } from '@/lib/utils'

type PageHeaderProps = {
  title: string
  description?: string
  eyebrow?: string
  icon?: LucideIcon
  actions?: ReactNode
  className?: string
}

/** Shared hierarchy for training and research pages; actions stay next to context. */
export function PageHeader({ title, description, eyebrow, icon: Icon, actions, className }: PageHeaderProps) {
  const id = useId()
  return <header className={cn('page-header', className)} aria-labelledby={id}>
    <div className="page-header-copy">
      {eyebrow && <p className="page-eyebrow">{eyebrow}</p>}
      <div className="page-heading">{Icon && <Icon aria-hidden="true" className="h-5 w-5 shrink-0 text-muted-foreground" />}<h1 id={id}>{title}</h1></div>
      {description && <p className="page-description">{description}</p>}
    </div>
    {actions && <div className="page-header-actions">{actions}</div>}
  </header>
}
