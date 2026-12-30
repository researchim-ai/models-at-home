import {useCopy} from '@/components/lab/Common'
import {Input} from '@/components/ui/input'
import type {EvaluationSettings} from './PolicyEvaluation'

export function AgentFields({settings,change,vision=false}:{
  settings:EvaluationSettings
  change:(patch:EvaluationSettings)=>void
  vision?:boolean
}) {
  const l = useCopy()
  return <fieldset className="space-y-3 rounded-lg border p-3 text-xs">
    <legend className="px-1 font-medium">{l('Агент и среда','Agent and environment')}</legend>
    {vision && <label className="block space-y-1">
      {l('Ходов на задачу','Turns per task')}
      <Input type="number" min={1} max={32} value={settings.policy_turns ?? 1}
        onChange={e=>{
          const policy_turns = Math.min(32,Math.max(1,Math.trunc(+e.target.value)))
          change({policy_turns,...(policy_turns===1 ? {policy_record_observations:false} : {})})
        }}/>
      <span className="block text-muted-foreground">{l(
        'Для смены кадров добавьте к ACT поле state_images. Укажите относительный путь к изображению для каждого перехода в новое состояние. Требуется совместимый процессор Qwen.',
        'For changing frames, map ACT states to relative image paths in state_images. Requires a Qwen-compatible processor.'
      )}</span>
      {(settings.policy_turns??1)>1 && <code className="block break-all">{JSON.stringify({policy_tools:['ACT'],state_images:{opened:'open.png'}})}</code>}
    </label>}
    <label className="flex items-start gap-2">
      <input type="checkbox" className="accent-primary" checked={!!settings.policy_curriculum}
        onChange={e=>change({policy_curriculum:e.target.checked})}/>
      <span>{l('Адаптивная выборка','Adaptive sampling')}
        <span className="block text-muted-foreground mt-1">{l(
          'Нужно 2–64 категории task_name. Чаще выбираются задачи, где агент иногда ошибается и иногда справляется.',
          'Requires 2–64 task_name categories. Prioritizes tasks with a mix of successes and mistakes.'
        )}</span>
      </span>
    </label>
    {(settings.policy_turns ?? 1)>1 && <label className="flex gap-2 items-start">
      <input type="checkbox" className="accent-primary" checked={!!settings.policy_record_observations}
        onChange={e=>change({policy_record_observations:e.target.checked})}/>
      <span>{l('Записывать наблюдения','Record observations')}
        <span className="block mt-1 text-muted-foreground">{l(
          'Сохраняет ответы инструментов и текст диалога локально для разбора. Не включайте для конфиденциальных данных.',
          'Stores tool outputs and conversation text locally for replay. Leave off for sensitive data.'
        )}</span>
      </span>
    </label>}
  </fieldset>
}
