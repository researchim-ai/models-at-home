import {useTranslation} from 'react-i18next'
import type {TrainingRun} from '@/api/types'

export function AdapterComparison({runs,stage}:{runs:TrainingRun[];stage:'sft'|'vlm_sft'}){
  const ru=useTranslation().i18n.language.startsWith('ru')
  const l=(a:string,b:string)=>ru?a:b
  const groups=new Map<string,TrainingRun[]>()
  for(const run of runs){
    if(run.stage!==stage||!run.adapter||run.status!=='completed') continue
    const c=run.config
    const model=c.base_model_path||c.model_path
    if(!model||!c.dataset_path)continue
    const key=JSON.stringify([model,c.dataset_path,c.val_data_path,c.training_backend,c.mixed_precision,
      c.gpu_ids,c.batch_size,c.gradient_accumulation,c.seq_len,c.learning_rate,c.optimizer,c.lr_schedule,
      c.warmup_steps,c.lora_target_modules,c.lora_dropout,c.lora_alpha,c.lora_r,run.current_step])
    const list=groups.get(key)??[]
    list.push(run)
    groups.set(key,list)
  }
  const matches=[...groups.values()].filter(list=>new Set(list.map(r=>r.adapter?.name)).size>1)
  if(!matches.length)return null
  return <details className="rounded-lg border p-4 text-sm">
    <summary className="cursor-pointer font-semibold">{l('Сравнение адаптеров','Compare adapters')} · SFT</summary>
    <p className="mt-2 text-xs text-muted-foreground">{l(
      'Совпадают пути к модели и данным, ранг, размер батча и число шагов. Содержимое файлов могло измениться. Время включает подготовку.',
      'Model and data paths, rank, batch size and step count match. Files may have changed. Time includes setup.')}</p>
    {matches.map(list=><div key={list[0].run_id} className="mt-4 overflow-auto">
      <p className="mb-2 break-all text-xs">{list[0].config.base_model_path||list[0].config.model_path} · {list[0].config.dataset_path} · r={list[0].config.lora_r} · {list[0].current_step} {l('шагов','steps')}</p>
      <table className="w-full text-left text-xs tabular-nums">
        <thead><tr>{[l('Метод','Method'),l('Запуск','Run'),l('Обучаемые параметры','Trainable parameters'),'Loss','Val loss',l('Секунды','Seconds')].map(h=><th key={h} className="p-2">{h}</th>)}</tr></thead>
        <tbody>{list.map(({run_id,adapter:a,config:c})=><tr key={run_id} className="border-t">
          <td className="p-2">{a?.name} {a?.active_rank!=null?'r̄ '+a.active_rank.toFixed(1):c.loraplus_ratio?'×'+c.loraplus_ratio:''}</td>
          <td className="p-2 font-mono">{run_id}</td>
          <td className="p-2">{a?.trainable?.toLocaleString()??'—'}</td>
          <td className="p-2">{a?.loss?.toFixed(4)??'—'}</td>
          <td className="p-2">{a?.validation?.toFixed(4)??'—'}</td>
          <td className="p-2">{a?.elapsed?.toFixed(1)??'—'}</td>
        </tr>)}</tbody>
      </table>
    </div>)}
  </details>
}
