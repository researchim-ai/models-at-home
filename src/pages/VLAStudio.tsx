import { TrainingProfiler } from '@/features/training/TrainingProfiler'
import { VisionComponentSelect } from '@/features/jepa/VisionComponentSelect'
import { SeriesBuilder } from '@/features/training/SeriesBuilder'
import { ContextLesson } from '@/features/training/ContextLesson'
import { ParameterSets } from '@/features/training/ParameterSets'
import { PipelineDownload } from '@/features/training'
import { useTranslation } from 'react-i18next'
import { TrainingActions, TrainingWorkflow } from '@/features/training'
import { ConfigPanel, openTrainingSettings } from '@/components/layout/ConfigPanel'
import { useEnvironmentHandoff } from '@/stores/environmentHandoff'
import { ModelDownload } from '@/components/models/ModelDownload'
import { RunResearchSignals } from '@/components/builder/RunResearchSignals'
import { useLabStore } from '@/stores/labStore'
import { Link } from 'react-router-dom'
import { WorkspaceIntro } from '@/components/layout/WorkspaceIntro'
import { useEffect, useRef, useState } from 'react'
import { useQuery } from '@tanstack/react-query'
import {ActionPipeline, initialActionWorkflow} from '@/features/vla/ActionPipeline'
import { Bot, Workflow, FlaskConical } from 'lucide-react'
import { ResponsiveContainer, LineChart, Line, XAxis, YAxis, Tooltip, CartesianGrid } from 'recharts'
import { api } from '@/api/client'
import type { VLAPreflightReport } from '@/api/types'
import { useGpuInfo, useRunLogs } from '@/api/hooks'
import { Card, CardHeader, CardTitle, CardContent, CardDescription } from '@/components/ui/card'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Label } from '@/components/ui/label'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Badge } from '@/components/ui/badge'
import { initial, standalonePolicies, presets } from '@/features/vla/presets'
import { SimulatorReport } from '@/features/vla/SimulatorReport'
import { RobotData } from '@/features/vla/RobotData'
import { ActionPreview } from '@/features/vla/ActionPreview'

export function VLAStudio() {
  const {t,i18n}=useTranslation()
  const ru=i18n.language.startsWith('ru')
  const [pipeline,setPipeline]=useState(false)
  const [draft,setDraft]=useState(initialActionWorkflow)
  const [selectedPipeline,selectPipeline]=useState('')
  const handoff=useLabStore(state=>state.handoffs.vla)
  const [config, setConfig] = useState(()=>({ ...initial, ...presets.robotics,vision_component:handoff?.profile.vision_component??null,...(handoff?{
    research_diagnostics:true,architecture:'blueprint_vla',training_backend:'transformers',tuning_method:'full',device:'auto',mixed_precision:'no',model_blueprint_spec:handoff.blueprint,source_blueprint_spec:handoff.blueprint,model_blueprint:handoff.path,
    vision_image_size:handoff.profile.vision_image_size,vision_patch_size:handoff.profile.vision_patch_size,image_size:handoff.profile.vision_image_size,
    action_type:handoff.profile.action_type,action_dim:handoff.profile.action_dim,action_horizon:handoff.profile.action_horizon,state_dim:handoff.profile.state_dim,hidden_dim:handoff.profile.hidden_dim,
    action_names:[],discrete_names:[],discrete_labels:[],discrete_classes:handoff.profile.action_type==='hybrid'?handoff.profile.discrete_classes:[],seq_len:Number(handoff.blueprint.max_position_embeddings),
  }:{}) }))
  const [autoDownload,setAutoDownload]=useState(false)
  const standalone=standalonePolicies[config.architecture]
  function selectArchitecture(architecture:string){
    if(architecture!=='blueprint_vla')useLabStore.getState().clearHandoff('vla')
    const policy=standalonePolicies[architecture]
    const keepDemo=!!config.dataset_path && config.action_type==='continuous' && config.domain==='robotics'
      && (architecture==='act'||(architecture==='openvla'?config.state_dim===0&&config.action_dim===7&&config.action_horizon===1:
        config.state_dim>0&&config.state_dim<=32&&config.action_dim<=32&&config.action_horizon===50))
    setAutoDownload(true)
    patch({architecture,vision_component:['native_vla','blueprint_vla'].includes(architecture)?config.vision_component:null,model_blueprint_spec:architecture==='blueprint_vla'?handoff?.blueprint??null:null,source_blueprint_spec:architecture==='blueprint_vla'?handoff?.blueprint??null:null,
      training_backend:'transformers',tuning_method:architecture==='vlm_action'||architecture==='openvla'?'lora':'full',
      ...(architecture==='vlm_action'?{model_path:'Qwen/Qwen3.5-0.8B'}:{}),
      ...(policy?{model_path:policy.model,action_type:'continuous',domain:'robotics',
        ...(keepDemo?{action_dim:config.action_dim,state_dim:config.state_dim,action_names:config.action_names,action_horizon:config.action_horizon}
          :{dataset_path:'',val_data_path:'',action_names:presets.robotics.action_names,action_dim:7,
            state_dim:architecture==='openvla'?0:7,action_horizon:architecture==='openvla'?1:architecture==='act'?8:50}),discrete_classes:[],discrete_names:[],discrete_labels:[],batch_size:1,gradient_accumulation:1,
        learning_rate:architecture==='pi0'?2.5e-5:1e-4,device:architecture==='act'?'auto':'cuda',mixed_precision:architecture==='act'?'no':'bf16',policy_camera_key:'',policy_revision:''}:{})})
  }
  const [gpuId, setGpuId] = useState(0)
  const [name] = useState(() => `vla_${Date.now().toString(36)}`)
  const [collection,setCollection]=useState('')
  const [tab, setTab] = useState('launch')
  const environmentDataset=useEnvironmentHandoff(s=>s.target==='vla'?s.config:null)
  useEffect(()=>{if(environmentDataset){useLabStore.getState().clearHandoff('vla');setConfig(value=>({...value,online_env:'',...environmentDataset,architecture:'native_vla',domain:'simulation',training_backend:'transformers',tuning_method:'full',action_horizon:1,model_path:'',model_blueprint:'',model_blueprint_spec:null,source_blueprint_spec:null,action_names:[],discrete_classes:[],discrete_names:[],discrete_labels:[]}));setTab('launch');useEnvironmentHandoff.getState().clear()}},[environmentDataset])
  const [observed, setObserved] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [checking, setChecking] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [report, setReport] = useState<{ key: string; value: VLAPreflightReport } | null>(null)
  const { data: gpu } = useGpuInfo()
  const demos = useQuery({ queryKey: ['vla', 'examples'], queryFn: api.vlaExamples })
  const runs = useQuery({ queryKey: ['vla', 'runs'], queryFn: api.vlaRuns, refetchInterval: 3000 })
  const active = runs.data?.runs.find(run => run.process_running)
  useEffect(() => { if (!observed && active?.run_id) setObserved(active.run_id) }, [active?.run_id, observed])
  const selected = observed ?? active?.run_id ?? null
  const metrics = useQuery({ queryKey: ['vla', 'metrics', selected], queryFn: () => api.runMetrics(selected!),
    enabled: !!selected, refetchInterval: 2000 })
  const logs = useRunLogs(selected)
  const guides = useQuery({queryKey:['training','guides'],queryFn:api.trainingGuides,staleTime:60000}).data?.vla
  const method = config.architecture==='native_vla' ? config.offline_method : 'bc'
  const offline = method !== 'bc'
  const [simulator,setSimulator] = useState('grid')
  const online = config.architecture==='native_vla' && !offline ? config.online_env : ''
  const payload = { ...config, online_env:online, offline_method:method, stage: 'vla_sft', experiment_name: name, gpu_ids: [gpuId] }
  const key = JSON.stringify(payload)
  const currentKey = useRef(key)
  currentKey.current = key
  const version = useRef(0)
  useEffect(() => { version.current++; setChecking(false); setReport(null) }, [key])
  useEffect(() => () => { version.current++ }, [])
  const ready = report?.key === key && report.value.ready
  const patch = (value: Partial<typeof config>) => setConfig(previous => ({ ...previous,
    ...(('dataset_path' in value || 'domain' in value || 'architecture' in value || 'offline_method' in value) ? {online_env:''} : {}),
    ...value }))
  const fail = (value: unknown) => setError(value instanceof Error ? value.message : String(value))
  async function check() {
    const requestVersion = ++version.current
    setReport(null); setChecking(true); setError(null)
    try {
      const value = await api.preflightVLA(payload)
      if (currentKey.current === key && version.current === requestVersion) setReport({ key, value })
    } catch (value) { if (version.current === requestVersion) fail(value) }
    finally { if (version.current === requestVersion) setChecking(false) }
  }
  async function start() {
    if (!ready || checking || busy || active) return
    setBusy(true); setError(null)
    try { const result = await api.startVLA(payload); setObserved(result.run_id); await runs.refetch() }
    catch (value) { fail(value) } finally { setBusy(false) }
  }
  async function stop() {
    if (!active || active.run_id !== selected || busy) return
    setBusy(true)
    try { await api.stopVLA(active.run_id); await runs.refetch() } catch (value) { fail(value) } finally { setBusy(false) }
  }
  const numberField = (field: keyof typeof config, label: string, min: number, step = 1) => <div className="space-y-1" key={field}>
    <Label htmlFor={`vla-${field}`} className="text-xs">{label}</Label>
    <Input data-training-field={field==='batch_size'?'parameters':undefined} id={`vla-${field}`} type="number" min={min} step={step} value={String(config[field])}
      onChange={event => {
        const caps: Record<string, number> = { online_group:16, online_horizon:64, online_eval:16, online_sigma:1, seed:2147483647, action_dim: config.action_type === 'discrete' ? 4096 : 256, state_dim: 1024, action_horizon: 256, image_size: 512, vision_grid: 8, batch_size: 128, gradient_accumulation: 128 }
        const value = Math.min(caps[field] ?? 1e9, Math.max(min, Number(event.target.value) || min))
        patch({ [field]: value, ...(field === 'action_dim' ? { action_names: [] } : {}) })
      }} />
  </div>
  const sample = report?.key === key ? report.value.sample : null
  const current = metrics.data?.metrics
  const prepareSimulation = async () => {
    setBusy(true)
    setError(null)
    try {
      const demo = await api.vlaOnlineDemo(simulator,config.seed)
      patch({...initial,...demo,vision_component:null,mixed_precision:'no',max_steps:simulator==='grid'?300:90,batch_size:16,
        online_after:simulator==='grid'?30:80,online_eval:8,
        learning_rate:0.002,save_every:30,eval_every:30})
      setTab('launch')
    } catch (e) { fail(e) } finally { setBusy(false) }
  }
  const selectedRun = runs.data?.runs.find(run => run.run_id === selected)
  const exportPath = current?.status === 'completed' && selectedRun?.process_running !== true
    ? current.final_model_dir ?? selectedRun?.final_model_path ?? '' : ''

  const modes=!handoff && <div className="quick-modes" role="group" aria-label={ru?'Режим работы':'Workspace mode'}>
    <button type="button" aria-pressed={pipeline} onClick={()=>setPipeline(true)}><Workflow size={15}/>{ru?'Пайплайн':'Pipeline'}</button>
    <button type="button" aria-pressed={!pipeline} onClick={()=>setPipeline(false)}><FlaskConical size={15}/>{ru?'Исследование':'Research'}</button>
  </div>
  if(pipeline && !handoff) return <div className="studio-workspace flex h-full">
    <main className="studio-workspace-main min-w-0 flex-1 overflow-auto p-6">
      <WorkspaceIntro space="vla" actions={modes}/>
      <ActionPipeline draft={draft} edit={setDraft} selected={selectedPipeline} select={selectPipeline}/>
    </main>
  </div>
  return <div className="studio-workspace flex h-full">
    <ConfigPanel className="studio-config w-80 shrink-0 overflow-auto border-r border-border p-4 space-y-5">
      <div className="space-y-1"><h2 className="text-sm font-semibold flex items-center gap-2"><Bot className="h-4 w-4" />{t('launch.model_step')}</h2>
        <p className="text-xs text-muted-foreground">Изображение + инструкция + состояние → action chunk.</p></div>
      <div className="space-y-2"><Label className="text-xs">Сценарий</Label>
        <Select disabled={!!standalone} aria-label="VLA domain" value={config.domain} onChange={event => {
          const domain = event.target.value as keyof typeof presets
          patch({ domain, ...presets[domain] })
        }} options={[{ value: 'robotics', label: 'Робототехника' }, { value: 'simulation', label: 'Игры и симуляторы' }, { value: 'desktop', label: 'Мышь и клавиатура' }]} /></div>
      <div className="space-y-2"><Label className="text-xs">Модель</Label>
        <Select data-training-field="model" aria-label="VLA architecture" value={config.architecture} onChange={event=>selectArchitecture(event.target.value)}
          options={[{value:'native_vla',label:'Native VLA — с нуля'},{value:'vlm_action',label:'VLM + Action Head'},{value:'blueprint_vla',label:'Research Lab blueprint + Action Head',disabled:!handoff},...Object.entries(standalonePolicies).map(([value,p])=>({value,label:p.name+' — standalone policy'}))]} />
        {standalone&&<div className="space-y-3 rounded-lg border border-border bg-muted/30 p-3 text-xs">
          <strong>{standalone.name} · {standalone.objective}</strong><p className="text-muted-foreground">{standalone.note}</p>
          <a className="text-primary underline" href={standalone.paper} target="_blank" rel="noreferrer" onClick={event=>{if(window.electronAPI){event.preventDefault();void window.electronAPI.shell.openExternal(standalone.paper)}}}>Статья об архитектуре ↗</a>
          <p className="text-[11px] text-muted-foreground">Обучение без Unsloth и GRPO. Проверка охватывает данные и обработчик входов. Расход памяти зависит от весов и настроек.</p>
          <Label htmlFor="vla-policy-model">{config.architecture==='act'?'ACT checkpoint (пусто — с нуля)':'Pretrained policy ID / local path'}</Label>
          <Input id="vla-policy-model" value={config.model_path} placeholder={standalone.model||'Train ACT from scratch'} onChange={e=>{setAutoDownload(false);patch({model_path:e.target.value})}} onBlur={()=>setAutoDownload(true)}/>
          {config.architecture==='openvla'?<><Label>Метод обучения</Label><Select aria-label="Standalone tuning" value={config.tuning_method} onChange={e=>patch({tuning_method:e.target.value})} options={['full','lora'].map(value=>({value,label:value.toUpperCase()}))}/><Input aria-label="OpenVLA revision" placeholder="Checkpoint revision / commit (optional)" value={config.policy_revision} onChange={e=>{setAutoDownload(false);patch({policy_revision:e.target.value})}} onBlur={()=>setAutoDownload(true)}/></>:<><Input aria-label="Policy camera key" placeholder="Camera key (auto from checkpoint)" value={config.policy_camera_key} onChange={e=>patch({policy_camera_key:e.target.value})}/>{config.architecture==='act'?<>{numberField('image_size','ACT image size (scratch)',32)}{numberField('act_dim_model','ACT transformer width',32,8)}{numberField('act_encoder_layers','ACT encoder layers',1)}<Label className="flex items-center gap-2"><input type="checkbox" checked={config.act_pretrained_backbone} onChange={e=>patch({act_pretrained_backbone:e.target.checked})}/>ImageNet ResNet weights (скачивание)</Label></>:<Label className="flex items-center gap-2"><input type="checkbox" checked={config.policy_train_expert_only} onChange={e=>patch({policy_train_expert_only:e.target.checked})}/>Train action expert only</Label>}</>}
          {config.architecture!=='act'&&<Label className="flex items-center gap-2"><input type="checkbox" checked={config.freeze_vision_tower??true} onChange={e=>patch({freeze_vision_tower:e.target.checked})}/>Freeze vision encoder</Label>}
        </div>}
        {['native_vla','blueprint_vla'].includes(config.architecture) && <VisionComponentSelect value={config.vision_component} onChange={vision_component=>patch({vision_component})}/>}
        {config.architecture==='blueprint_vla'&&<div className="space-y-2 rounded-lg border border-border p-3 text-xs"><strong>{handoff?.name??'Research blueprint'}</strong><p className="text-[11px] text-muted-foreground">Blueprint backbone + vision adapter + byte text + action head. Native SFT. Final action settings are configured on this page.</p><Link to="/builder" className="text-primary underline">Open Research Lab</Link><Label className="flex items-center gap-2 text-[11px]"><input type="checkbox" checked={config.research_diagnostics} onChange={e=>patch({research_diagnostics:e.target.checked})}/>Capture research batch signals</Label>{numberField('vision_image_size','Image size',16)}{numberField('vision_patch_size','Patch size',2)}</div>}
        {config.architecture === 'native_vla' && <>{numberField('image_size', 'Размер изображения', 16)}{numberField('vision_grid', 'Пространственная сетка', 1)}</>}
        {config.architecture === 'vlm_action' && <>
          <Select aria-label="VLA backend" value={config.training_backend} onChange={event => patch({ training_backend: event.target.value })}
            options={[{ value: 'transformers', label: 'Transformers' }, { value: 'unsloth', label: 'Unsloth' }]} />
          <Input aria-label="VLA backbone" placeholder="Qwen/Qwen3.5-0.8B or local VLM" value={config.model_path} onChange={event => {setAutoDownload(false);patch({ model_path: event.target.value })}} onBlur={()=>setAutoDownload(true)} />
          <Select aria-label="VLA tuning" value={config.tuning_method} onChange={event => patch({ tuning_method: event.target.value })}
            options={['full', 'lora', 'qlora'].map(value => ({ value, label: value.toUpperCase() }))} />
          {numberField('seq_len', 'Контекст VLM', 1)}{numberField('max_pixels', 'Максимум пикселей', 1)}
        </>}
      </div>
      {(standalone||config.architecture==='vlm_action')&&config.model_path&&<ModelDownload repoId={config.model_path} revision={config.policy_revision} auto={autoDownload}/>}
      <h2 className="training-group">{t('launch.data_step')}</h2>
      <Button variant="outline" className="w-full" onClick={() => setTab('data')}>Среды и датасеты</Button>
      <Button variant="outline" onClick={() => {
        const example = demos.data?.examples?.find(value => value.domain === config.domain)
        if (example) patch({ ...presets[config.domain as keyof typeof presets], dataset_path: example.dataset_path, val_data_path: example.val_data_path })
      }} disabled={!!standalone&&config.architecture!=='act'||!demos.data?.examples?.some(value => value.domain === config.domain)}>Синтетическое демо</Button>
      <div className="space-y-2"><Label htmlFor="vla-dataset" className="text-xs">Демонстрации JSONL</Label>
        <Input id="vla-dataset" data-training-field="data" placeholder="datasets/actions/train.jsonl" value={config.dataset_path} onChange={event => patch({ dataset_path: event.target.value })} />
        <Label htmlFor="vla-validation" className="text-xs">Holdout JSONL (опционально)</Label>
        <Input id="vla-validation" placeholder="datasets/actions/validation.jsonl" value={config.val_data_path} onChange={event => patch({ val_data_path: event.target.value })} /></div>
      <div className="space-y-2"><Label className="text-xs">Тип действий</Label>
        <Select disabled={!!standalone} aria-label="VLA action type" value={config.action_type} onChange={event => patch({ action_type: event.target.value,
          discrete_classes: event.target.value === 'hybrid' ? [4] : [], discrete_names: [], discrete_labels: [], action_names: [] })}
          options={[{ value: 'continuous', label: 'Непрерывные векторы' }, { value: 'discrete', label: 'Дискретные команды' }, { value: 'hybrid', label: 'Смешанные действия' }]} />
        {numberField('action_dim', config.action_type === 'discrete' ? 'Число классов' : 'Размер непрерывного вектора', config.action_type === 'discrete' ? 2 : 1)}
        {config.action_type === 'hybrid' && <><Label htmlFor="vla-classes" className="text-xs">Классов в каждой категории (через запятую)</Label>
          <Input id="vla-classes" value={config.discrete_classes.join(',')} onChange={event => patch({ discrete_classes: event.target.value.split(',').map(Number), discrete_names: [], discrete_labels: [] })} /></>}
        {numberField('action_horizon', 'Горизонт действий', 1)}{numberField('state_dim', 'Размер состояния (0 — без состояния)', 0)}
        <Label htmlFor="vla-action-names" className="text-xs">Имена координат / классов (через запятую)</Label>
        <Input id="vla-action-names" value={config.action_names.join(',')} onChange={event => patch({ action_names: event.target.value ? event.target.value.split(',').map(value => value.trim()) : [] })} />
        <p className="text-[11px] text-muted-foreground">{config.action_names.join(', ') || 'Семантика координат/классов определяется вашим датасетом.'}</p>
      </div>
      {config.architecture==='native_vla' && <section className="space-y-2 border-y py-3">
        <Label className="text-xs">Метод обучения</Label>
        <Select aria-label="VLA objective" value={method} onChange={e=>patch({offline_method:e.target.value})}
          options={[{value:'bc',label:online?'BC → GRPO · '+online:'Behavior cloning'},...Object.entries(guides??{}).filter(([,v])=>v.actions).map(([value,v])=>({value,label:'Offline RL · '+v.label}))]}/>
        {online && <div className="space-y-2 rounded-md border p-3">
          <strong className="text-sm">{online} · Online GRPO</strong>
          <p className="text-xs">Сначала учимся на демонстрациях, затем сравниваем попытки из одной стартовой позиции. Число шагов включает обе фазы.</p>
          {numberField('online_after','Шагов на демонстрациях',0)}
          {numberField('online_group','Попыток на старт (2–16)',2)}
          {numberField('online_horizon','Действий за попытку (1–64)',1)}
          {numberField('online_eval','Проверочных эпизодов (1–16)',1)}
          {online!=='grid' && numberField('online_sigma','Разброс действий σ (до 1)',.01,.01)}
          <Button size="sm" variant="outline" onClick={()=>patch({online_env:''})}>Оставить только демонстрации</Button>
        </div>}
        {offline && <>
          <p className="text-xs">Один переход на строку. Нужны reward, done и следующее наблюдение. Формат действий — {guides?.[method]?.actions?.join(' / ')}.</p>
          {(config.action_horizon!==1 || !guides?.[method]?.actions?.includes(config.action_type)) &&
            <Button size="sm" variant="outline" onClick={()=>patch({action_horizon:1,action_type:method==='iql'&&config.action_type==='continuous'?'continuous':'discrete',action_names:[],discrete_classes:[],discrete_names:[],discrete_labels:[]})}>Настроить одно действие</Button>}
          {numberField('discount','Дисконт γ',0,.01)}
          {numberField('target_tau','Обновление целевых критиков',.001,.001)}
          {method==='iql' && numberField('iql_expectile','Экспектиль',.01,.01)}
          {method==='cql'?numberField('cql_alpha','Штраф α',.01,.1):numberField('adv_temperature','Температура преимущества',.001,.1)}
        </>}
      </section>}
      <h2 className="training-group">{t('launch.params_step')}</h2>
      <div className="space-y-2">{numberField('batch_size', 'Batch size', 1)}{numberField('gradient_accumulation', 'Gradient accumulation', 1)}
        {numberField('learning_rate', 'Learning rate', 0.000001, 0.00001)}{numberField('max_steps', 'Optimizer steps', 1)}
        {numberField('save_every', 'Checkpoint every', 1)}{numberField('eval_every', 'Validation every', 1)}
        <Label className="text-xs">Устройство</Label><Select aria-label="VLA device" value={config.device} onChange={event => patch({ device: event.target.value })}
          options={[{ value: 'auto', label: 'Auto' }, { value: 'cuda', label: 'CUDA' }, { value: 'cpu', label: 'CPU (Native / ACT / blueprint)', disabled: ['vlm_action','openvla'].includes(config.architecture) }]} />
        <Select aria-label="VLA GPU" value={String(gpuId)} onChange={event => setGpuId(Number(event.target.value))}
          options={gpu?.gpus.length ? gpu.gpus.map(value => ({ value: String(value.id), label: `GPU ${value.id}` })) : [{ value: '0', label: 'GPU 0' }]} />
        <Select aria-label="VLA precision" value={config.mixed_precision} onChange={event => patch({ mixed_precision: event.target.value })}
          options={[{ value: 'bf16', label: 'BF16' }, { value: 'fp16', label: 'FP16', disabled:!!standalone }, { value: 'no', label: 'Float32' }]} />
      </div>
    </ConfigPanel>
    <main className="studio-workspace-main min-w-0 flex-1 overflow-auto p-6 space-y-4">
      <WorkspaceIntro space="vla" actions={modes}/>
        <ContextLesson area="vla" id={offline ? method : standalone ? config.architecture : config.action_type} paper={offline?guides?.[method]?.paper:standalone?.paper}/>
      <Tabs value={tab} onValueChange={setTab}><TabsList className="flex-wrap"><TabsTrigger value="launch">{t('tabs.launch')}</TabsTrigger><TabsTrigger value="data">Среды и датасеты</TabsTrigger><TabsTrigger value="predict">Action preview</TabsTrigger><TabsTrigger value="history">История</TabsTrigger><TabsTrigger value="format">Формат данных</TabsTrigger></TabsList>
        <TabsContent value="launch"><div className="space-y-4">
          <TrainingWorkflow
            model={config.architecture==='native_vla'?'Native VLA':config.architecture==='blueprint_vla'?handoff?.name || 'Blueprint VLA':config.architecture==='act'&&!config.model_path?'ACT':config.model_path}
            data={config.dataset_path}
            verification={checking?'checking':ready?'passed':report?.key===key?'failed':'pending'}
            running={!!active}
            onConfigure={openTrainingSettings}
            onData={()=>openTrainingSettings('data')}
            parameters={`Batch ${config.batch_size} · ${t('training.max_steps')} ${config.max_steps}`}
            onParameters={()=>openTrainingSettings('parameters')}
            parameterSets={<ParameterSets kind="vla" config={payload} disabled={busy || checking || !!active} apply={patch} />}
            actions={<>
              <TrainingActions
              onCheck={check} onStart={start} onStop={stop}
              monitor={active && {active: active.run_id, selected, select: setObserved}}
              busy={busy || checking} running={!!active} ready={ready} checkDisabled={!config.dataset_path}
              />
              <PipelineDownload kind="vla" config={payload} disabled={!config.dataset_path}/>
            </>}
          />
          <SeriesBuilder kind="vla" config={payload}/>
            {report?.key === key && <Card><CardContent className="pt-4 space-y-2"><Badge variant={ready ? 'success' : 'destructive'}>{ready ? 'VLA проверка пройдена' : 'Исправьте настройки или данные'}</Badge>
              {report.value.checks.map((item, index) => <p key={index} className={`text-xs ${item.status === 'error' ? 'text-destructive' : item.status === 'warning' ? 'text-warning' : 'text-muted-foreground'}`}><strong>{item.name}</strong>: {item.detail}</p>)}
              {sample && <div className="grid grid-cols-[minmax(80px,160px)_minmax(0,1fr)] gap-3 rounded-lg bg-muted/40 p-3"><img src={sample.image} alt="VLA observation" className="w-40 rounded" /><div className="space-y-2 text-xs"><p>{sample.instruction}</p><p>State: {JSON.stringify(sample.state)}</p><p>Действий в примере: {sample.valid_timesteps} / {sample.horizon}</p><pre className="max-h-36 overflow-auto">{JSON.stringify(sample.actions, null, 2)}</pre></div></div>}
          </CardContent></Card>}
          {selected && <Card><CardHeader><CardTitle>Эксперимент {selected}</CardTitle></CardHeader><CardContent className="space-y-2 text-sm">
            <RunResearchSignals signals={current?.research_signals} />
            <SimulatorReport metrics={current}/>
            {current?.offline_method && current.offline_method!=='bc' && <div className="rounded border p-3 text-xs">
              {current.offline_method.toUpperCase()} · Actor {current.actor_loss?.toFixed(4)} · TD {current.critic_loss?.toFixed(4)} · {current.offline_method==='cql'?'CQL gap':'Advantage'} {current.offline_diagnostic?.toFixed(4)}
              <p>Validation loss измеряет совпадение с демонстрациями. Награду политики проверяйте отдельно в симуляторе.</p>
            </div>}
            <p>{current?.status ?? 'initializing'} · Step {current?.step ?? 0} · Loss {current?.loss?.toFixed(6) ?? '—'} · Val loss {current?.val_loss?.toFixed(6) ?? '—'}</p>
            <div className="h-1.5 rounded bg-muted overflow-hidden"><div className="h-full bg-primary" style={{ width: `${Math.min(100, 100 * (current?.step ?? 0) / Math.max(1, selectedRun?.total_steps ?? config.max_steps))}%` }} /></div>
            {(metrics.data?.history.length ?? 0) > 0 && <div className="h-52 w-full"><ResponsiveContainer width="100%" height="100%"><LineChart data={metrics.data?.history}>
              <CartesianGrid strokeDasharray="3 3" opacity={0.15} /><XAxis dataKey="step" /><YAxis width={45} /><Tooltip />
              <Line dataKey="loss" name="Action loss" stroke="var(--color-chart-training)" dot={false} isAnimationActive={false} />
              <Line dataKey="val_loss" name="Validation loss" stroke="var(--color-chart-validation)" strokeDasharray="6 4" connectNulls dot={false} isAnimationActive={false} />
            </LineChart></ResponsiveContainer></div>}
            {current?.action_mae != null && <p className="text-xs">Action MAE (исходные единицы): {current.action_mae.toFixed(6)}</p>}
            {current?.action_accuracy != null && <p className="text-xs">Discrete accuracy: {(100 * current.action_accuracy).toFixed(1)}%</p>}
            <TrainingProfiler profile={current?.training_profile} showLimit={false}/>
            {current?.error && <pre role="alert" className="whitespace-pre-wrap text-xs text-destructive">{current.error}</pre>}
            {exportPath && <p className="break-all text-xs">Policy export: {exportPath}</p>}
            <details><summary className="cursor-pointer">Логи</summary><pre className="max-h-64 overflow-auto whitespace-pre-wrap text-xs">{logs.data?.stderr || logs.data?.stdout || 'Ожидание логов…'}</pre></details>
          </CardContent></Card>}
        </div></TabsContent>
        <TabsContent value="predict"><ActionPreview initialPath={exportPath} gpuId={gpuId} stateDim={selectedRun?.config.state_dim ?? config.state_dim} /></TabsContent>
        <TabsContent value="history"><div className="space-y-3">
          {!runs.data?.runs.length && <p className="text-sm text-muted-foreground">VLA экспериментов пока нет.</p>}
          {runs.data?.runs.map(run => <Card key={run.run_id}><CardContent className="p-4 flex flex-wrap items-center gap-3"><div className="flex-1 text-sm"><strong>{run.experiment_name || run.run_id}</strong><p className="text-xs text-muted-foreground">{run.status} · {run.current_step} / {run.total_steps} · {String(run.config.domain ?? '')} · {String(run.config.action_type ?? '')}</p></div>
            <Button variant="outline" onClick={() => { setObserved(run.run_id); setTab('launch') }}>Метрики</Button>
            {!run.process_running && !!run.checkpoints?.length && <Button variant="outline" disabled={busy || !!active} onClick={async () => {
              if (busy || active) return
              setBusy(true); setError(null)
              try { const result = await api.continueTraining(run.run_id, { max_steps: Math.max(config.max_steps, run.current_step + 100) }); setObserved(result.run_id); setTab('launch'); await runs.refetch() }
              catch (value) { fail(value) } finally { setBusy(false) }
            }}>Продолжить до {Math.max(config.max_steps, run.current_step + 100)}</Button>}
          </CardContent></Card>)}
        </div></TabsContent>
        <TabsContent value="data">
          {config.architecture==='native_vla' && <Card className="mb-4"><CardHeader>
            <CardTitle>Обучение в симуляторе</CardTitle>
            <CardDescription>Соберите демонстрации, затем дайте политике действовать самой. Grid работает на CPU. Для Fetch нужны Gymnasium Robotics и MuJoCo.</CardDescription>
          </CardHeader><CardContent className="space-y-3">
            <Select aria-label="Симулятор VLA" value={simulator} onChange={event=>setSimulator(event.target.value)}
              options={['grid','FetchReach-v4','FetchPush-v4','FetchPickAndPlace-v4','FetchSlide-v4'].map(value=>({value,label:value==='grid'?'Grid · навигация':value}))}/>
            {numberField('seed','Seed для демонстраций и проверки',0)}
            <p className="text-xs text-muted-foreground">Заменит текущие настройки запуска пресетом Native VLA. {simulator==='grid'?'30 шагов имитации и 270 шагов GRPO':'80 шагов имитации и 10 шагов GRPO для проверки запуска'}, FP32. Файлы текущего датасета сохранятся.</p>
            <Button disabled={busy || checking || !!active} onClick={prepareSimulation}>{busy?'Подготовка…':'Собрать данные и настроить GRPO'}</Button>
            {error && <p role="alert" className="text-sm text-destructive">{error}</p>}
          </CardContent></Card>}
          <RobotData job={collection} onJob={setCollection} architecture={config.architecture} horizon={config.action_horizon}
            manual={()=>openTrainingSettings('data')} apply={demo=>{
              patch({...demo.config,domain:'robotics',action_names:[],discrete_names:[],discrete_labels:[],discrete_classes:[]})
              setError(null)
              setTab('launch')
            }}/>
        </TabsContent>
        <TabsContent value="format"><Card><CardHeader><CardTitle>Демонстрации JSONL</CardTitle><CardDescription>Каждая строка — наблюдение, инструкция, состояние и явный action chunk. Пути изображений считаются от JSONL. Короткие chunks маскируются для поддерживающих это политик; π0 требует полный horizon. Границы эпизодов не склеиваются.</CardDescription></CardHeader><CardContent className="space-y-4 text-sm">
          <p>Робототехника: вектор перемещений/суставов и gripper. Симуляторы: аналоговые оси и классы команд. Desktop: координаты/дельты, scroll, классы кнопок и клавиш. Единицы и таблица классов задаются вашим контрактом данных; пресеты можно менять.</p>
          <pre className="overflow-auto rounded bg-muted p-3 text-xs">{JSON.stringify({ image: 'frames/0001.png', instruction: 'move to target', state: config.state_dim ? Array(config.state_dim).fill(0) : [],
            ...(offline?{reward:0.25,done:false,next_image:'frames/0002.png',next_state:Array(config.state_dim).fill(0)}:{}),
            actions: [config.action_type === 'continuous' ? Array(config.action_dim).fill(0) : config.action_type === 'discrete' ? 0 : { continuous: Array(config.action_dim).fill(0), discrete: config.discrete_classes.map(() => 0) }] }, null, 2)}</pre>
          {config.discrete_labels.length > 0 && <pre className="overflow-auto rounded bg-muted p-3 text-xs">{JSON.stringify(Object.fromEntries(config.discrete_names.map((name, index) => [name, config.discrete_labels[index].map((value, id) => `${id}: ${value}`)])), null, 2)}</pre>}
          <p>Нормализация считается только по train, сохраняется с моделью и применяется при action preview. Для оценки обобщения нужен отдельный holdout по эпизодам/сессиям.</p>
        </CardContent></Card></TabsContent>
      </Tabs>
      {error && <pre role="alert" className="whitespace-pre-wrap text-sm text-destructive">{error}</pre>}
    </main>
  </div>
}
