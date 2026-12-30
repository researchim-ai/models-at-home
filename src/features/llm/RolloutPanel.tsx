import {useQuery} from '@tanstack/react-query'
import {api} from '@/api/client'
import type {GpuStats,TrainingConfig} from '@/api/types'
import {useCopy} from '@/components/lab/Common'
import {Select} from '@/components/ui/select'
import {Slider} from '@/components/ui/slider'
import {useTrainingStore} from '@/stores/trainingStore'

const engines = {transformers:'Transformers',vllm:'vLLM',sglang:'SGLang'}

export function RolloutPanel({gpus}:{gpus:GpuStats[]}) {
  const {config:c,updateConfig} = useTrainingStore()
  const l = useCopy()
  const status = useQuery({queryKey:['rollout-engines'],queryFn:api.rolloutEngines,staleTime:60_000})
  const active = c.policy_rollout_gpu != null
  const engine = c.policy_rollout_engine ?? (active?'vllm':'transformers')
  const mode = c.policy_rollout_mode ?? 'sync'
  const compatible = c.training_backend==='models-at-home' && c.tuning_method==='lora' &&
    (!c.peft_variant || c.peft_variant==='lora') && !c.fp16_pure && c.mixed_precision!=='no' &&
    (c.lora_r??0)<=64 && !c.policy_token_budget
  const aligned = c.grpo_temperature===1 &&
    (c.grpo_group_size??8)*(c.grpo_prompt_batch_size??8)===(c.grpo_train_batch_size??2)*(c.gradient_accumulation??1)

  return <details className="space-y-3 rounded-lg border p-3 text-xs">
    <summary className="cursor-pointer font-medium">{l('Генерация на второй GPU','Separate rollout GPU')}
      {active && <span className="ml-1 text-primary">· GPU {c.policy_rollout_gpu} · {engines[engine]}</span>}
    </summary>
    <p>{l('Первая карта обучает LoRA. Вторая держит копию модели и ведёт диалог со средой.',
      'The first GPU trains LoRA. The second runs a model replica and handles environment turns.')}</p>
    {!compatible && <p className="text-muted-foreground">{l(
      'Выберите Models at Home, обычную LoRA с рангом до 64 и AMP. Общий лимит токенов должен быть 0.',
      'Select Models at Home, standard LoRA with rank ≤64 and AMP. Set the global token budget to 0.')}</p>}
    {status.data?.linux===false && <p role="alert">{l('Для двух GPU требуется Linux.','Two-GPU rollouts require Linux.')}</p>}
    {status.error && <p role="alert">{status.error.message}</p>}
    <Select aria-label="Rollout GPU" value={active?c.gpu_ids?.[0]+'/'+c.policy_rollout_gpu:''}
      disabled={!active && (!compatible || !status.data?.linux)}
      options={[{value:'',label:l('Отключено','Off')},...gpus.flatMap(train=>gpus.filter(g=>g.id!==train.id).map(g=>({
        value:train.id+'/'+g.id,
        label:l('Обучение','Train')+' '+train.id+' · '+l('Генерация','Sample')+' '+g.id+' · '+
          Math.max(0,g.memory_total_gb-g.memory_used_gb).toFixed(1)+' GB '+l('свободно','free'),
      })))]}
      onChange={event=>{
        const [train,rollout]=event.target.value.split('/').map(Number)
        updateConfig(event.target.value
          ? {gpu_ids:[train],policy_rollout_gpu:rollout,policy_rollout_engine:engine}
          : {policy_rollout_gpu:undefined,policy_rollout_mode:undefined})
      }}/>
    {active && <>
      <Select aria-label="Rollout engine" value={engine}
        options={Object.entries(engines).map(([value,label])=>{
          const missing=status.data?.installed?.[value]===false
          return {value,disabled:missing,label:label+(missing?l(' · не установлен',' · missing'):'')}
        })}
        onChange={e=>updateConfig({policy_rollout_engine:e.target.value as TrainingConfig['policy_rollout_engine']})}/>
      {status.data && (!status.data.installed?.sglang || !status.data.installed?.vllm) && <p className="text-muted-foreground">{l(
        'Для SGLang нужен серверный пакет с sgl_kernel. Сверяйте версии Torch и Transformers перед установкой дополнительных движков. Для общего окружения используйте Transformers.',
        'SGLang needs the server runtime with sgl_kernel. Check Torch and Transformers compatibility before installing optional engines. Use Transformers with the shared environment.')}</p>}
      {status.data?.installed?.[engine]===false && <p role="alert">{l('Выберите установленный движок.','Select an installed engine.')}</p>}
      <Select aria-label="Rollout mode" value={mode}
        options={[{value:'sync',label:l('Один снимок LoRA','Same LoRA snapshot')},
          {value:'corrected',label:l('С коррекцией весов','Importance correction')},
          {value:'async',label:l('Параллельно с обновлением · до 1 шага','Overlap update · lag ≤ 1')}]}
        onChange={e=>updateConfig({policy_rollout_mode:e.target.value as TrainingConfig['policy_rollout_mode']})}/>
      {mode!=='sync' && <>
        <p>{l('Коррекция учитывает вероятность каждого токена модели. Наблюдения среды исключены.',
          'Correction uses the probability of each model token, excluding environment observations.')}</p>
        <Slider label={l('Максимальный вес токена','Token weight cap')} value={c.policy_rollout_cap??2} min={1} max={10} step={.25}
          onValueChange={policy_rollout_cap=>updateConfig({policy_rollout_cap})}/>
        {!aligned && <div className="space-y-2 rounded-md bg-muted p-2">
          <p>{l('Нужны температура 1 и один батч генерации на шаг оптимизатора.',
            'Set temperature 1 and one rollout batch per optimizer step.')}</p>
          <button type="button" className="underline" onClick={()=>updateConfig({grpo_temperature:1,
            grpo_prompt_batch_size:1,grpo_train_batch_size:c.grpo_group_size??8,gradient_accumulation:1})}>
            {l('Настроить одну группу на шаг и T = 1','Set one group per step and T = 1')}</button>
        </div>}
      </>}
    </>}
  </details>
}
