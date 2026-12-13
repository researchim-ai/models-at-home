import * as React from 'react'
import { cn } from '@/lib/utils'

interface TabsContextValue {
  value: string
  onValueChange: (value: string) => void
  id: string
}
const TabsContext = React.createContext<TabsContextValue | null>(null)
function useTabs() {
  const ctx = React.useContext(TabsContext)
  if (!ctx) throw new Error('Tabs components must be used within <Tabs>')
  return ctx
}
interface TabsProps extends React.HTMLAttributes<HTMLDivElement> {
  value: string
  onValueChange: (value: string) => void
}
function Tabs({ value, onValueChange, className, ...props }: TabsProps) {
  const id = React.useId()
  return <TabsContext.Provider value={{ value, onValueChange, id }}><div className={cn('w-full', className)} {...props} /></TabsContext.Provider>
}
function TabsList({ className, onKeyDown, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return <div className={cn('studio-tabs inline-flex items-center justify-start gap-1 rounded-lg p-1 text-muted-foreground', className)} role="tablist" {...props}
    onKeyDown={event => {
      onKeyDown?.(event)
      if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return
      const tabs = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]:not(:disabled)')).filter(tab => tab.closest('[role="tablist"]') === event.currentTarget)
      const current = tabs.indexOf(document.activeElement as HTMLButtonElement)
      if (current < 0 || !tabs.length) return
      const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1 : (current + (event.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length
      event.preventDefault()
      tabs[next].focus()
      tabs[next].click()
    }} />
}
interface TabsTriggerProps extends React.ButtonHTMLAttributes<HTMLButtonElement> { value: string }
function TabsTrigger({ value, className, onClick, ...props }: TabsTriggerProps) {
  const { value: selected, onValueChange, id } = useTabs()
  const active = selected === value
  const key = encodeURIComponent(value)
  return <button {...props} type={props.type ?? 'button'} role="tab" id={`${id}-tab-${key}`} aria-controls={`${id}-panel-${key}`} aria-selected={active} tabIndex={active ? 0 : -1}
    className={cn('studio-tab inline-flex items-center justify-center whitespace-nowrap rounded-md px-3 py-1.5 text-sm font-medium transition-all', 'focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50', active ? 'bg-background text-foreground shadow-sm' : 'hover:text-foreground/80', className)}
    onClick={event => { onClick?.(event); if (!event.defaultPrevented) onValueChange(value) }} />
}
interface TabsContentProps extends React.HTMLAttributes<HTMLDivElement> { value: string }
function TabsContent({ value, className, ...props }: TabsContentProps) {
  const { value: selected, id } = useTabs()
  if (selected !== value) return null
  const key = encodeURIComponent(value)
  return <div {...props} role="tabpanel" id={`${id}-panel-${key}`} aria-labelledby={`${id}-tab-${key}`} tabIndex={0} className={cn('mt-4 animate-fade-in focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring rounded-md', className)} />
}
export { Tabs, TabsList, TabsTrigger, TabsContent }
