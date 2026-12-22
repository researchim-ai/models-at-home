import {useState, type ReactNode} from 'react'
import {useTranslation} from 'react-i18next'
import {Play, Square, Check, ChevronRight, Loader2, AlertCircle, SlidersHorizontal} from 'lucide-react'
import {Button} from '@/components/ui/button'
import {cn} from '@/lib/utils'

export type Verification = 'pending'|'checking'|'passed'|'failed'|'on-start'
const orders = [[0,1,2], [1,0,2], [0,2,1], [1,2,0], [2,0,1], [2,1,0]]
const orderKey = 'studio.training.stepOrder'
function savedOrder() {
  try {
    const index = Number(localStorage.getItem(orderKey))
    return orders[index] ? index : 0
  } catch { return 0 }
}

type Props = {
  parameters?: string
  onParameters?: ()=>void
  parameterSets?: ReactNode
  actions?: ReactNode
  unavailable?: string
  model: string
  data: string
  verification: Verification
  running?: boolean
  onConfigure?: ()=>void
  onData?: ()=>void
}

/** Selection is deliberately separate from backend validation; this never authorizes a run. */
export function TrainingWorkflow({model,data,verification,running=false,onConfigure,onData,parameters,onParameters,parameterSets,actions,unavailable}:Props){
  const {i18n}=useTranslation(),ru=i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const [order, setOrder] = useState(savedOrder)
  const dataFirst = orders[order].indexOf(1) < orders[order].indexOf(0)
  const checks={pending:l('Не проверено','Not checked'),checking:l('Проверяем…','Checking…'),passed:l('Проверка пройдена','Checks passed'),failed:l('Проверка не пройдена','Checks failed'),'on-start':l('Проверяется при запуске','Checked at launch')}
  const next=running?l('Обучение идёт. Следите за метриками и логами ниже или на вкладке мониторинга.','Training is running. Follow metrics and logs below or in Monitoring.'):
    unavailable?unavailable:
    !model && (!dataFirst || data)?l('Выберите модель или архитектуру.','Choose a model or architecture.'):
    !data?l('Добавьте обучающий датасет. Выбор файла ещё не проверяет его содержимое.','Add a training dataset. Selecting a file does not validate its contents.'):
    verification==='checking'?l('Дождитесь результата проверки.','Wait for the checks to finish.'):
    verification==='failed'?l('Исправьте ошибки в отчёте проверки перед запуском.','Resolve the errors in the check report before starting.'):
    verification==='passed'?l('Можно начинать обучение. Если измените настройки, повторите проверку.','Ready to start training. Check again if you change the settings.'):
    verification==='on-start'?l('Студия проверит данные и настройки при запуске.','Settings are selected. Checks run at launch.'):
    l('Проверьте данные и ресурсы перед запуском. После изменения настроек нужна новая проверка.','Check data and resources before starting. Changed settings require new checks.')
  const dataName = data.split(/[\\/]/).filter(Boolean).pop() || data
  const steps = [
    {title:l('Модель','Model'), detail:model, action:onConfigure},
    {title:l('Данные','Data'), detail:dataName, action:onData, path:data},
    {title:l('Параметры','Parameters'), detail:parameters, action:onParameters},
  ]
  const ordered = orders[order].map(index => steps[index])
  const missing = ordered.findIndex(step => !step.detail && step !== steps[2])
  const current = running || unavailable || verification==='checking' || missing < 0 ? 3 : missing
  const Status = verification==='checking' ? Loader2 : verification==='failed' ? AlertCircle : verification==='passed' ? Check : null
  return <section className="training-workflow" aria-label={l('Подготовка обучения','Training preparation')}>
    <div className="flex items-center justify-between flex-wrap gap-3 mb-3">
      <h2 className="text-sm font-semibold">{l('Подготовка к обучению','Training readiness')}</h2>
      <label className="ml-auto flex items-center gap-2 text-xs text-muted-foreground">
        {l('Порядок','Order')}
        <select className="studio-field rounded-md border bg-background px-2 py-1 text-foreground"
          aria-label={l('Порядок шагов обучения','Training step order')}
          value={order} disabled={running || verification==='checking'}
          onChange={event => {
            setOrder(Number(event.target.value))
            try { localStorage.setItem(orderKey, event.target.value) } catch { /* session only */ }
          }}>
          {orders.map((indices, index) => <option key={index} value={index}>
            {indices.map(i => steps[i].title).join(' · ')}
          </option>)}
        </select>
      </label>
      {onConfigure && <Button size="sm" variant="ghost" onClick={()=>onConfigure()} disabled={running}>
        <SlidersHorizontal className="h-3.5 w-3.5"/>{l('Настроить','Configure')}
      </Button>}
    </div>
    {parameterSets}
    <ol className="training-workflow-steps">
      {ordered.map((step,index)=><li key={step.title} aria-current={index===current?'step':undefined}>
        <button type="button" aria-label={`${index+1}. ${step.title} ${step.detail || l('Выберите здесь','Select here')}`} className="training-workflow-step" disabled={running || !step.action} onClick={()=>step.action?.()}>
          <span className="flex items-center gap-2 text-sm font-medium">
            <span className="training-number">{index+1}</span>{step.title}
            <ChevronRight className="ml-auto h-4 w-4 text-muted-foreground" aria-hidden="true"/>
          </span>
          <span title={step.path || step.detail} className="mt-2 text-xs text-muted-foreground break-words line-clamp-2">
            {step.detail || l('Выберите здесь','Select here')}
          </span>
        </button>
      </li>)}
      <li className="training-launch" aria-current={current===3?'step':undefined}>
        <div className="flex flex-wrap items-center gap-2 text-sm font-medium">
          <span className="training-number">4</span>{l('Проверка и запуск','Check and launch')}
          <span className={cn('inline-flex items-center gap-1 text-xs text-muted-foreground',
            verification==='passed' && 'text-success',verification==='failed' && 'text-destructive')} role="status">
            {Status && <Status aria-hidden="true" className={cn('h-4 w-4',verification==='checking' && 'animate-spin')}/>}
            {running ? l('Обучение идёт','Training in progress') : checks[verification]}
          </span>
        </div>
        <p className="text-xs leading-relaxed text-muted-foreground">{next}</p>
        <div className="flex flex-wrap gap-2 items-center">{actions}</div>
      </li>
    </ol>
  </section>
}

type ActionProps = {
  onCheck: () => void
  onStart: () => void
  onStop?: () => void
  ready: boolean
  busy: boolean
  running: boolean
  checkDisabled?: boolean
  stopDisabled?: boolean
  monitor?: { active: string; selected: string | null; select: (id: string) => void }
}

export function TrainingActions({onCheck,onStart,onStop,ready,busy,running,checkDisabled,stopDisabled,monitor}:ActionProps) {
  const {t}=useTranslation()
  if (running && monitor && monitor.active !== monitor.selected) {
    return <Button type="button" variant="outline" className="h-auto whitespace-normal break-all"
      onClick={() => monitor.select(monitor.active)}>
      {t('button.view_active_run', {id: monitor.active})}
    </Button>
  }
  return <>
    <Button type="button" variant="outline" disabled={busy || running || checkDisabled} data-training-action="check" onClick={onCheck}>
      {t('button.check_training')}
    </Button>
    {running && onStop ? (
      <Button type="button" variant="destructive" disabled={busy || stopDisabled} data-training-action="stop" onClick={onStop}>
        <Square className="h-4 w-4"/>{t('button.stop_training')}
      </Button>
    ) : (
      <Button type="button" disabled={running || busy || !ready} data-training-action="start" onClick={onStart}>
        <Play className="h-4 w-4"/>{t('button.start_training')}
      </Button>
    )}
  </>
}
