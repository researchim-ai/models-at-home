import {useState} from 'react'
import {useQuery} from '@tanstack/react-query'
import {useTranslation} from 'react-i18next'
import {api} from '@/api/client'
import type {AgentDataConfig} from '@/api/agent-data-types'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'
import {Label} from '@/components/ui/label'
import {Select} from '@/components/ui/select'
export function CollectorControls({config:c,update}:{config:AgentDataConfig;update:(patch:Partial<AgentDataConfig>)=>void}){
 const {i18n}=useTranslation(),ru=i18n.language.startsWith('ru'),l=(a:string,b:string)=>ru?a:b
 const [name,setName]=useState(c.environment_profile||'My collector'),[error,setError]=useState('')
 const presets=useQuery({queryKey:['agent-generation-connections'],queryFn:api.agentGenerationConnections})
 return <div className="rounded-lg border border-border p-4 space-y-3">
 <p className="text-sm">{l('Настройте команду установленного upstream-коллектора один раз и сохраните подключение. Дальше студия запускает сбор, показывает логи и сама импортирует результат.','Configure the installed upstream collector once and save the connection. Studio then runs collection, shows logs and automatically imports the result.')}</p>
 <Select aria-label="Saved collector" value="" onChange={e=>{const row=presets.data?.connections.find(row=>row.id===e.target.value);if(row){update({...row.config,...(c.task_source_run?{task_source_run:c.task_source_run}:{})});setName(row.name)}}} options={[{value:'',label:l('Сохранённые подключения','Saved connections')},...(presets.data?.connections??[]).filter(row=>row.config.generator==='external').map(row=>({value:row.id,label:row.name}))]}/>
 {c.task_source_run&&<p className="text-xs rounded bg-muted p-3">{l('RL-пул задач передаётся через {task_file}:','RL task pool is supplied through {task_file}:')} {c.task_source_run}</p>}
 <Label className="block text-xs">{l('Команда · JSON-массив аргументов, без shell','Command · JSON argument array, no shell')}<textarea aria-label="Collector argument array" className="w-full min-h-28 rounded-md border border-border bg-background p-3 font-mono text-xs" value={c.collector_argv??'[]'} onChange={e=>update({collector_argv:e.target.value})}/></Label>
 <p className="text-xs text-muted-foreground">{'{output_dir} · {episodes} · {seed} · {policy_url} · {policy_model} · {task_file}'}<br/>{l('Используйте {output_dir} в аргументах команды. Это отдельная папка этой задачи. Аргументы передаются напрямую; bash, PowerShell и inline -c не используются. CLI-флаги зависят от установленной версии: берите их из --help вашего upstream-коллектора.','Include {output_dir} in the command arguments. It is the job’s own output folder. Arguments are passed directly; bash, PowerShell and inline -c are not used. CLI flags depend on the installed version: use your upstream collector’s --help.')}</p>
 <Label className="block text-xs">{l('Рабочая директория upstream-проекта (необязательно)','Upstream working directory (optional)')}<Input aria-label="Collector working directory" value={c.collector_cwd??''} onChange={e=>update({collector_cwd:e.target.value})}/></Label>
 <Label className="block text-xs">{l('Путь к экспорту внутри {output_dir}','Export path inside {output_dir}')}<Input aria-label="Collector export path" value={c.collector_export??'traces.jsonl'} onChange={e=>update({collector_export:e.target.value})}/></Label>
 <Select aria-label="Collector export format" value={c.import_format??'auto'} onChange={e=>update({import_format:e.target.value as AgentDataConfig['import_format']})} options={[{value:'auto',label:'Auto · conversations / ADP / ATIF'},{value:'harbor',label:'Harbor · ATIF v1 folder'},{value:'tau2',label:'τ² · simulation JSON'},{value:'verifiers',label:'Verifiers · prompt/completion JSONL'},{value:'messages',label:'Messages JSONL'},{value:'adp',label:'ADP OpenHands SFT'},{value:'jsonl',label:'Prompt / response JSONL'}]}/>
 <Label className="block text-xs">{l('Лимит времени, секунд','Time limit, seconds')}<Input aria-label="Collector timeout" type="number" min={5} max={7200} value={c.collector_timeout??900} onChange={e=>update({collector_timeout:Number(e.target.value)})}/></Label>
 <Label className="block text-xs">Policy URL<Input aria-label="Collector policy URL" value={c.policy_url} onChange={e=>update({policy_url:e.target.value})}/></Label><Label className="block text-xs">{l('Модель','Model')}<Input aria-label="Collector policy model" value={c.policy_model} onChange={e=>update({policy_model:e.target.value})}/></Label>
 <div className="flex gap-2"><Input aria-label="Collector preset name" value={name} onChange={e=>setName(e.target.value)}/><Button variant="outline" onClick={()=>{setError('');void api.saveAgentGenerationConnection(name,c).then(()=>presets.refetch()).catch(e=>setError(String(e)))}}>{l('Сохранить подключение','Save connection')}</Button></div>
 <p className="text-xs text-muted-foreground">{l('Bridge управляет процессом и импортом, но не устанавливает произвольный upstream-проект. Среда, task assets, verifier и необходимые модели должны быть настроены upstream. Коллектор обязан записать выбранный поддерживаемый формат.','The bridge manages the process and import; it does not install arbitrary upstream projects. Configure the upstream environment, task assets, verifier and required models first. The collector must write the selected supported format.')}</p>{error&&<p role="alert" className="text-destructive">{error}</p>}
 </div>
}
