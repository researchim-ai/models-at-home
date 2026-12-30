import { useEffect, useState } from 'react'
import { useMutation, useQuery } from '@tanstack/react-query'
import { api } from '@/api/client'
import { useTrainingStore } from '@/stores/trainingStore'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { AgentPipeline } from '@/features/training/AgentPipeline'
import { Field, useCopy } from '@/components/lab/Common'

type Counts = {count: number; validation: number}
export type PracticeMix = {seed:number;counts:Record<string,Counts>}
const initial: Counts = {count: 128, validation: 8}
const positive = (n: number) => Number.isInteger(n) && n > 0

export function OnlineEnvironment({suggestion,lab=false,onSft}: {suggestion?:PracticeMix;lab?:boolean;onSft?:()=>void} = {}) {
  const l = useCopy()
  const {config, updateConfig} = useTrainingStore()
  const catalog = useQuery({queryKey: ['online-scenarios'], queryFn: api.onlineScenarios})
  const [automatic,setAutomatic] = useState<boolean>()
  const [interval,setInterval] = useState(config.policy_round_steps || config.eval_steps || 20)
  const [adaptive,setAdaptive] = useState<boolean>()
  const [demonstrations, setDemonstrations] = useState(false)
  const [checkTransfer, setCheckTransfer] = useState(!!config.policy_transfer_count)
  const [perTask, setPerTask] = useState(config.policy_transfer_count || 4)
  useEffect(() => {
    setCheckTransfer(!!config.policy_transfer_count)
    if (config.policy_transfer_count) setPerTask(config.policy_transfer_count)
  }, [config.policy_transfer_count])
  const transfer = lab && checkTransfer
  const [record,setRecord] = useState<boolean>()
  const [selected, setSelected] = useState(suggestion ? Object.keys(suggestion.counts) : ['warehouse'])
  const [counts, setCounts] = useState<Record<string, Counts>>(suggestion?.counts ?? {})
  const [seed, setSeed] = useState(suggestion?.seed ?? 42)
  const scenarios = Array.isArray(catalog.data) ? catalog.data : []
  const parts = scenarios.filter(s => selected.includes(s.id)).map(({id}) => ({
    scenario: id, ...(counts[id] ?? initial),
  }))
  const tokens = scenarios.some(s => s.advanced && selected.includes(s.id)) ? 160 : 128
  const canAdapt = parts.length > 1 && config.grpo_algorithm === 'grpo'
  const useAdaptive = canAdapt && (adaptive ?? config.policy_curriculum ?? !!(lab || suggestion))
  const rounds = useAdaptive && lab && (automatic ?? !!config.policy_round_steps)
  const steps = config.max_steps ?? 0
  const groups = config.grpo_prompt_batch_size ?? 1
  const aligned = groups * (config.grpo_group_size ?? 8) ===
    (config.grpo_train_batch_size ?? 2) * (config.gradient_accumulation ?? 1)
  const saveObservations = record ?? !!config.policy_record_observations
  const train = parts.reduce((sum, p) => sum + p.count, 0)
  const validation = parts.reduce((sum, p) => sum + p.validation, 0)
  const invalid = !parts.length ? l('Выберите хотя бы одну среду.', 'Select at least one environment.')
    : transfer && (!positive(perTask) || perTask > 24)
      ? l('Выберите от 1 до 24 задач каждого типа.', 'Choose 1 to 24 cases per family.')
    : rounds && (!positive(interval) || interval>=steps || steps>64*interval)
      ? l('Выберите интервал, чтобы получилось от 2 до 64 раундов.', 'Choose an interval that gives 2 to 64 rounds.')
    : rounds && !aligned
      ? l('Для раундов число ответов за генерацию должно совпадать с размером батча обучения × накопление градиента.',
          'For rounds, responses per rollout must equal training batch size × gradient accumulation.')
    : parts.some(p => !positive(p.count) || !positive(p.validation))
      ? l('Для каждой выборки укажите целое число от 1.', 'Enter a positive integer for each split.')
    : train > 10000 || validation > 512
      ? l('Максимум 10 000 задач для обучения и 512 для проверки суммарно.', 'Combined limit of 10,000 training and 512 validation tasks.')
    : !Number.isInteger(seed) || seed < 0 || seed > 2147483647
      ? l('Seed должен быть целым числом от 0 до 2147483647.', 'Use an integer seed from 0 to 2147483647.')
    : null

  const generate = useMutation({
    mutationFn: () => api.prepareScenarios({
      ...(parts.length === 1 ? parts[0] : {mix: parts}), seed,
      ...(demonstrations ? {demonstrations: true} : {}),
    }),
    onSuccess: data => {
      const state = useTrainingStore.getState().config
      if (state.stage !== 'grpo' || !['grpo','ngu'].includes(state.grpo_algorithm ?? 'grpo') ||
          (state.parallel_mode ?? 'single') !== 'single' || (state.fp16_pure && state.mixed_precision === 'fp16')) return
      setAutomatic(undefined)
      updateConfig({
        grpo_dataset_path: data.train, dataset_path: data.train, data_path:undefined, val_data_path: data.validation,
        policy_round_steps: rounds ? interval : undefined,
        policy_error_replay: undefined, policy_fade_demos: undefined,
        ...(rounds ? {eval_steps:interval, grpo_max_prompts:Math.max(state.grpo_max_prompts ?? 0,steps*groups)} : {}),
        policy_curriculum: useAdaptive && state.grpo_algorithm === 'grpo',
        policy_record_observations: lab ? saveObservations : state.policy_record_observations,
        policy_transfer_count: transfer ? perTask : undefined,
        policy_turns: transfer ? Math.max(data.turns, 4) : data.turns, policy_eval_limit: data.sizes?.validation ?? validation,
        grpo_reward_fn: 'exact_match', grpo_reward_recipe: undefined,
        grpo_secondary_reward: undefined, grpo_reward_rules: undefined,
        grpo_max_new_tokens: Math.max(state.grpo_max_new_tokens || 0, tokens),
      })
    },
  })

  function change(id: string, patch: Partial<Counts>) {
    generate.reset()
    setCounts(prev => ({...prev, [id]: {...(prev[id] ?? initial), ...patch}}))
  }

  return <fieldset disabled={generate.isPending} className="space-y-4 rounded-xl border border-border bg-card p-5 text-sm">
    <div className="space-y-1">
      <h3 className="font-semibold">{l('Online RL · среды для агента','Online RL · agent environments')}</h3>
      <p className="text-muted-foreground">{l(
        'Выберите одну или несколько сред. Укажите, сколько задач каждой среды войдёт в общий датасет и сколько останется для проверки.',
        'Choose one or more environments. Set how many tasks each contributes to training and how many to hold out for evaluation.',
      )}</p>
    </div>
    {suggestion && <p role="status" className="rounded-lg bg-muted p-3 text-xs">{l(
      'Черновик по ошибкам обучения. Seed и размеры проверки взяты из исходной смеси. Чтобы применить, создайте задачи.',
      'Draft based on training errors. Seed and validation counts come from the original mix. Create the tasks to apply.'
    )}</p>}
    {catalog.isPending && <p role="status">{l('Загружаем среды…','Loading environments…')}</p>}
    {scenarios.some(s => s.advanced) && <div className="flex flex-wrap gap-2">
      {(['basic','advanced','all'] as const).map(kind => {
        const ids = scenarios.filter(s=>kind === 'all' || !!s.advanced === (kind === 'advanced')).map(s=>s.id)
        const active = selected.length === ids.length && ids.every(id=>selected.includes(id))
        return <Button key={kind} type="button" size="sm" variant={active ? 'default' : 'outline'}
          disabled={!ids.length} aria-pressed={active} onClick={()=>{generate.reset();setSelected(ids)}}>
          {kind === 'basic' ? l('Базовые','Basic') : kind === 'advanced' ? l('Составные','Advanced') : l('Все среды','All environments')}
        </Button>
      })}
    </div>}
    <div className="divide-y rounded-lg border">
      {scenarios.map(s => {
        const active = selected.includes(s.id)
        const amounts = counts[s.id] ?? initial
        const title = ({warehouse:l('Склад','Warehouse'), inventory:l('Поиск цены','Inventory'),
          calculator:l('Калькулятор','Calculator'), linked:l('Цепочка записей','Linked records'),
          invoice:l('Стоимость заказа','Invoice'), dispatch:l('Выдача посылки','Dispatch'),
          pickup:l('Вес груза','Freight'), tracking:l('Маршрут посылки','Tracking')} as Record<string,string>)[s.id] ?? s.name
        return <div key={s.id} className={active ? 'space-y-2 bg-muted/40 p-3' : 'p-3'}>
          <div className="flex flex-wrap items-center justify-between gap-3">
            <label className="flex cursor-pointer items-center gap-3">
              <input type="checkbox" className="accent-primary" checked={active} aria-label={title}
                onChange={() => {
                  generate.reset()
                  setSelected(active ? selected.filter(x => x !== s.id) : [...selected, s.id])
                }}/>
              <span><strong>{title}</strong>
                <span className="block text-xs text-muted-foreground">{s.tools.join(' · ')} · {l('Лимит ходов','Turn limit')} {s.turns}</span>
              </span>
            </label>
            {active && <div className="grid w-64 max-w-full grid-cols-2 gap-3">
              <label className="space-y-1 text-xs">{l('Обучение','Train')}
                <Input aria-label={title + ' · ' + l('обучение','train')} type="number" value={amounts.count}
                  min={1} max={10000} onChange={e => change(s.id, {count: Number(e.target.value)})}/>
              </label>
              <label className="space-y-1 text-xs">{l('Проверка','Validation')}
                <Input aria-label={title + ' · ' + l('проверка','eval')} type="number" value={amounts.validation}
                  min={1} max={512} onChange={e => change(s.id, {validation: Number(e.target.value)})}/>
              </label>
            </div>}
          </div>
          {active && <p className="break-words text-xs text-muted-foreground">{s.preview}</p>}
        </div>
      })}
    </div>
    <div className="flex flex-wrap items-end gap-4">
      <div className="w-32"><Field label="Seed" type="number" value={seed} min={0} max={2147483647}
        onChange={v => {generate.reset(); setSeed(Number(v))}}/></div>
      <p className="pb-2 tabular-nums">{l('Обучение','Train')} <strong>{train}</strong> · {l('Проверка','Validation')} <strong>{validation}</strong></p>
    </div>
    {parts.length > 1 && <p className="text-xs">{l(
      'При том же seed и составе сред можно менять количество тренировочных задач. Проверочная выборка сохранится, если оставить её размеры прежними.',
      'With the same seed, environments and validation counts, changing the training mix keeps validation examples fixed.',
    )}</p>}
    {lab && <AgentPipeline seed={seed} mix={parts}/>}
    {lab && <div className="space-y-3 rounded-lg bg-muted/50 p-3 text-xs">
      <h4 className="font-semibold">{l('Настроить GRPO вручную','Configure GRPO manually')}</h4>
      <label className="flex items-start gap-2">
        <input type="checkbox" className="accent-primary" checked={transfer}
          onChange={e=>{generate.reset();setCheckTransfer(e.target.checked)}}/>
        <span>{l('Проверить перенос навыка до и после обучения','Test skill transfer before and after training')}</span>
      </label>
      {transfer && <div className="space-y-2 border-b pb-3">
        <p>{l('Три типа задач без примеров решения. Поиск с расчётом, доступ по ключу и вычисление индекса. Результаты не влияют на выбор весов.',
          'Three tasks without demonstrations. Search and calculate, unlock a gate and compute an index. Scores do not affect checkpoint selection.')}</p>
        <div className="flex flex-wrap items-end gap-3">
          <label>{l('На каждый тип','Cases per family')}
            <Input className="mt-1 w-24" type="number" min={1} max={24} value={perTask}
              onChange={e=>{generate.reset();setPerTask(+e.target.value)}}/>
          </label>
          <p className="pb-2">{l('Дополнительных диалогов','Extra dialogues')} · {positive(perTask) && perTask<=24 ? 6*perTask : '—'}</p>
        </div>
      </div>}
      <label className="flex items-start gap-2">
        <input type="checkbox" className="accent-primary" checked={demonstrations}
          onChange={e=>{generate.reset();setDemonstrations(e.target.checked)}}/>
        <span>{l('Создать отдельный JSONL для SFT. На каждую тренировочную задачу записать правильные команды, ответы среды и итоговое решение.',
          'Create a separate SFT JSONL with correct commands, observations and the final answer for each training task.')}</span>
      </label>
      {canAdapt && <label className="flex items-start gap-2">
        <input type="checkbox" className="accent-primary" checked={useAdaptive}
          onChange={e=>{generate.reset();setAdaptive(e.target.checked)}}/>
        <span>{l('Адаптировать частоту задач во время обучения. После первого обхода каждый четвёртый запрос поддерживает охват всех сред.',
          'Adjust task frequency during training. After the first sweep, every fourth draw rotates through all environments.')}</span>
      </label>}
      {useAdaptive && <div className="border-y py-3 space-y-3">
        <label className="flex items-start gap-2 font-medium">
          <input type="checkbox" className="accent-primary" checked={rounds}
            onChange={e=>{generate.reset();setAutomatic(e.target.checked)}}/>
          {l('Автоматические раунды','Automatic rounds')}
        </label>
        {rounds && <>
          <div className="flex items-end gap-3 flex-wrap">
            <label>{l('Шагов в раунде','Steps per round')}
              <Input type="number" min={1} max={steps-1} value={interval} className="w-24 mt-1"
                onChange={e=>{generate.reset();setInterval(+e.target.value)}}/>
            </label>
            <p className="pb-2 font-medium tabular-nums">{l('Раундов','Rounds')} · {interval>0 ? Math.ceil(steps/interval) : '—'} / 64</p>
          </div>
          <p>{l('После проверки студия создаст новые задачи и чаще будет давать те, где модель ошибалась. Шагов всего',
            'After validation, generate new tasks and prioritize areas with training errors. Total steps')} · {steps}</p>
          <p className="text-muted-foreground">{l('Интервал проверки станет равен длине раунда. Лимит запросов при необходимости увеличится до',
            'Evaluation follows the round interval. Prompt budget will be raised if necessary to')} {steps*groups}.</p>
        </>}
      </div>}
      <label className="flex items-start gap-2">
        <input type="checkbox" className="accent-primary" checked={saveObservations}
          onChange={e=>{generate.reset();setRecord(e.target.checked)}}/>
        <span>{l('Записывать диалоги и наблюдения для повтора и экспорта. Тексты сохраняются на диске вместе с запуском.',
          'Record dialogues and observations for replay and export. Text is stored on disk with the run.')}</span>
      </label>
    </div>}
    <p className="text-xs text-muted-foreground">{l(
      'Студия заменит оба пути к данным и выберет Exact Match. Для награды нужны верные действия и точный ответ. Минимальный бюджет токенов на диалог',
      'This replaces both dataset paths and selects Exact Match. Reward requires the requested actions and an exact answer. Minimum tokens per dialogue',
    )} · {tokens}</p>
    <Button type="button" disabled={!!invalid || generate.isPending} onClick={() => generate.mutate()}>
      {generate.isPending ? l('Готовим задачи…','Preparing tasks…') : l('Создать задачи и подключить','Create and attach tasks')}
    </Button>
    {(catalog.error || generate.error || (!catalog.isPending && invalid)) &&
      <p role="alert" className="text-destructive">{catalog.error?.message ?? generate.error?.message ?? invalid}</p>}
    {generate.data && config.grpo_dataset_path === generate.data.train &&
      <p role="status" className="break-all text-xs">{l('Подключено. Перейдите к запуску.','Attached. Continue to Launch.')} {generate.data.train}</p>}
    {generate.data?.demonstrations && config.grpo_dataset_path === generate.data.train &&
      <div className="space-y-2 border-t pt-3 text-xs">
        <p className="break-all">SFT · {train} {l('диалогов','dialogues')} · {generate.data.demonstrations}</p>
        {onSft && <>
          <p>{l('Переход заменит настройки GRPO на SFT с LoRA. Файлы GRPO останутся на диске.',
            'Switching replaces the GRPO settings with SFT and LoRA. GRPO files remain on disk.')}</p>
          <Button type="button" variant="outline" onClick={()=>{
            const dataset_path = generate.data?.demonstrations
            if (!dataset_path) return
            useTrainingStore.getState().setStage('sft')
            updateConfig({dataset_path, grpo_dataset_path:undefined, data_path:undefined,
              sft_data_format:'chat', sft_chat_template:'', tuning_method:'lora', use_lora:true, merge_lora:true,
              sft_train_on_completions_only:config.training_backend !== 'unsloth'})
            onSft()
          }}>{l('Перейти к настройке SFT','Configure SFT')}</Button>
        </>}
      </div>}
  </fieldset>
}
