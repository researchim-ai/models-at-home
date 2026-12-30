import { VisionComponentSelect } from '@/features/jepa/VisionComponentSelect'
import { availableOptimizer } from '@/features/training/optimizers'
import type { OptimizerSettings } from '@/api/types'
import type { AdapterSettings } from '@/api/types'
import { AlgorithmPlayground } from '@/features/training/AlgorithmPlayground'
import { CurrentPolicy, ContextLesson } from '@/features/training/ContextLesson'
import { AlgorithmGuide } from '@/features/training/AlgorithmGuide'
import { preferenceDefaults, usePolicyCatalog, type PreferenceSettings } from '@/features/training/preferences'
import { useAgentDataHandoff } from '@/stores/agentDataHandoff'
import { useLabStore } from '@/stores/labStore'
import { BlueprintTrainingPanel } from '@/components/builder/BlueprintTrainingPanel'
import { useNavigate } from 'react-router-dom'
import { WorkspaceIntro } from '@/components/layout/WorkspaceIntro'
import { useState, useEffect } from 'react'
import { useTranslation } from 'react-i18next'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { api } from '@/api/client'
import { toast } from 'sonner'
import { Workflow, FlaskConical } from 'lucide-react'
import { WorkflowBuilder, initialVisionWorkflow } from '@/features/llm/WorkflowBuilder'
import { VLMConfigSidebar } from '@/features/vlm/ConfigSidebar'
import { VLMLaunchTab } from '@/features/vlm/LaunchTab'
import { VLMInferenceTab } from '@/features/vlm/InferenceTab'
import { VLMHistoryTab } from '@/features/vlm/HistoryTab'

export function VLMStudio() {
  const { t, i18n } = useTranslation()
  const ru=i18n.language.startsWith('ru')
  const [workflow,setWorkflow]=useState(initialVisionWorkflow)
  const [selected,setSelected]=useState('')
  const [pipeline,setPipeline]=useState(false)
  const handoff=useLabStore(state=>state.handoffs.vlm)
  const navigate=useNavigate()
  const [device,setDevice]=useState('auto')
  const [researchDiagnostics,setResearchDiagnostics]=useState(true)
  const [holdout,setHoldout]=useState('')
  const [visionComponent,setVisionComponent]=useState(handoff?.profile.vision_component??null)
  const [visionSize,setVisionSize]=useState(handoff?.profile.vision_image_size??32)
  const [patchSize,setPatchSize]=useState(handoff?.profile.vision_patch_size??8)
  const [activeTab, setActiveTab] = useState('launch')

  const [adapter,setAdapter]=useState<AdapterSettings>({})
  const [stage, setStage] = useState('vlm_sft')
  const [model, setModel] = useState('')
  const [datasetPath, setDatasetPath] = useState('')
  const importedDataset=useAgentDataHandoff(s=>s.vlmPath)
  useEffect(()=>{if(importedDataset){setPipeline(false);setDatasetPath(importedDataset);setStage('vlm_sft');useAgentDataHandoff.getState().clear()}},[importedDataset])
  const [batchSize, setBatchSize] = useState(2)
  const [lr, setLr] = useState(handoff?3e-4:2e-5)
  const [maxSteps, setMaxSteps] = useState(500)
  const [epochs] = useState(1)
  const [backend, setBackend] = useState('transformers')
  const [evaluation, setEvaluation] = useState<import('@/features/training/PolicyEvaluation').EvaluationSettings>({})
  const [algorithm, setAlgorithm] = useState('grpo')
  const [scoringBatch, setScoringBatch] = useState(1)
  const [preferences, setPreferences] = useState<PreferenceSettings>({})
  const findPolicy = usePolicyCatalog()
  const offline = ['pairs', 'teacher'].includes(findPolicy(algorithm)?.mode ?? 'rollout')
  const [groupSize, setGroupSize] = useState(4)
  const [completionTokens, setCompletionTokens] = useState(256)
  const [recipe, setRecipe] = useState<import('@/api/endpoints/pipelines').RewardRecipe>()
  const [secondary, setSecondary] = useState<import('@/api/endpoints/pipelines').SecondaryReward>()
  const [reward, setReward] = useState('exact_match')
  const [experimentName] = useState(() => `vlm_${Date.now().toString(36)}`)
  const [tuningMethod, setTuningMethod] = useState(handoff?'full':'lora')
  const [gpuId, setGpuId] = useState(0)
  const [seqLen, setSeqLen] = useState(Number(handoff?.blueprint.max_position_embeddings??2048))
  const [maxPixels, setMaxPixels] = useState<number | undefined>(undefined)
  const [precision, setPrecision] = useState(handoff?'no':'bf16')

  const [optim, setOptim] = useState<OptimizerSettings>({})
  const optimizerContext = { stage, tuning_method: tuningMethod, training_backend: backend,
    peft_variant: tuningMethod === 'lora' && stage !== 'vlm_pretrain' ? adapter.peft_variant : undefined }
  const active = availableOptimizer(optim.optimizer ?? 'adamw', optimizerContext) ? optim : {}
  const config = {
    ...(!handoff ? active : {}),
    stage,
    model_path: model,
    dataset_path: datasetPath,
    batch_size: batchSize,
    learning_rate: lr,
    max_steps: maxSteps,
    training_backend: backend,
    grpo_algorithm: algorithm,
    ...(!offline && !handoff && stage === 'vlm_grpo' ? {...evaluation, ...(algorithm === 'grpo' ? {} : {policy_turns:1,policy_curriculum:false,policy_record_observations:false})} : {}),
    ...(stage === 'vlm_grpo' && !handoff ? preferences : {}),
    grpo_scoring_batch_size: scoringBatch,
    grpo_group_size: groupSize,
    grpo_max_new_tokens: completionTokens,
    grpo_reward_fn: offline ? 'exact_match' : reward,
    grpo_reward_recipe: !offline && !handoff && stage === 'vlm_grpo' ? recipe : undefined,
    grpo_secondary_reward: !offline && !handoff && stage === 'vlm_grpo' ? secondary : undefined,
    num_epochs: epochs,
    use_lora: tuningMethod !== 'full',
    tuning_method: tuningMethod,
    ...(!handoff && tuningMethod==='lora' && stage!=='vlm_pretrain'?adapter:{}),
    gpu_ids: [gpuId],
    seq_len: seqLen,
    max_pixels: maxPixels,
    mixed_precision: precision,
    experiment_name: experimentName,
    ...(handoff?{architecture:'blueprint_vlm',model_blueprint_spec:handoff.blueprint,source_blueprint_spec:handoff.blueprint,model_blueprint:handoff.path,model_path:handoff.path,
      research_diagnostics:researchDiagnostics,stage:'vlm_sft',training_backend:'transformers',tuning_method:'full',use_lora:false,freeze_vision_tower:false,
      device,val_data_path:holdout,vision_component:visionComponent,vision_image_size:visionSize,vision_patch_size:patchSize,warmup_steps:0,save_every:Math.min(100,maxSteps)}:{}),
  }

  const showPipeline=pipeline && !handoff
  const modes=!handoff && <div className="quick-modes" role="group" aria-label={ru?'Режим работы':'Workspace mode'}>
    <button type="button" aria-pressed={showPipeline} onClick={()=>{
      if(!workflow.model_path && model) setWorkflow({...workflow,model_path:model,backend:backend==='unsloth'?'unsloth':'transformers'})
      setPipeline(true)
    }}><Workflow size={15}/>{ru?'Пайплайн':'Pipeline'}</button>
    <button type="button" aria-pressed={!showPipeline} onClick={()=>setPipeline(false)}><FlaskConical size={15}/>{ru?'Исследование':'Research'}</button>
  </div>
  return (
    <div className="studio-workspace flex h-full">
      {handoff?<BlueprintTrainingPanel encoder={<VisionComponentSelect value={visionComponent} onChange={setVisionComponent}/>} handoff={handoff} settings={{val_data_path:holdout,dataset_path:datasetPath,batch_size:batchSize,learning_rate:lr,max_steps:maxSteps,mixed_precision:precision,device,vision_image_size:visionSize,vision_patch_size:patchSize,research_diagnostics:researchDiagnostics}}
        patch={value=>{if(value.val_data_path!==undefined)setHoldout(value.val_data_path);if(value.research_diagnostics!==undefined)setResearchDiagnostics(value.research_diagnostics);if(value.dataset_path!==undefined)setDatasetPath(value.dataset_path);if(value.batch_size!==undefined)setBatchSize(value.batch_size);if(value.learning_rate!==undefined)setLr(value.learning_rate);if(value.max_steps!==undefined)setMaxSteps(value.max_steps);if(value.mixed_precision!==undefined)setPrecision(value.mixed_precision);if(value.device!==undefined)setDevice(value.device);if(value.vision_image_size!==undefined)setVisionSize(value.vision_image_size);if(value.vision_patch_size!==undefined)setPatchSize(value.vision_patch_size)}}
        example={async()=>{try{const data=await api.researchExamples();setDatasetPath(data.train);setHoldout(data.validation);setMaxSteps(20)}catch(e){toast.error(String(e))}}}
        detach={()=>{useLabStore.getState().clearHandoff('vlm');setModel('');setTuningMethod('lora');setPrecision('bf16');navigate('/vlm')}} />:!showPipeline && <VLMConfigSidebar
        adapter={adapter} changeAdapter={patch=>setAdapter(old=>({...old,...patch}))}
        stage={stage} setStage={value=>{setStage(value);setAdapter({})}}
        model={model} setModel={setModel}
        evaluation={evaluation} changeEvaluation={patch => setEvaluation(prev => ({ ...prev, ...patch }))}
        datasetPath={datasetPath} setDatasetPath={setDatasetPath}
        batchSize={batchSize} setBatchSize={setBatchSize}
        lr={lr} setLr={setLr}
        maxSteps={maxSteps} setMaxSteps={setMaxSteps}
        backend={backend} setBackend={value=>{setBackend(value);setAdapter(old=>({...old,peft_variant:undefined}))}} algorithm={algorithm}
        setAlgorithm={id => { setAlgorithm(id); setPreferences(preferenceDefaults(findPolicy(id))) }}
        preferences={preferences} changePreferences={patch => setPreferences(prev => ({ ...prev, ...patch }))}
        scoringBatch={scoringBatch} setScoringBatch={setScoringBatch}
        groupSize={groupSize} setGroupSize={setGroupSize} completionTokens={completionTokens} setCompletionTokens={setCompletionTokens}
        reward={reward} secondary={secondary} recipe={recipe} setReward={(id, mix, formula) => { setReward(id); setSecondary(mix); setRecipe(formula) }}
        optimizer={{ ...active, ...optimizerContext }} changeOptimizer={patch => setOptim({ ...active, ...patch })}
        tuningMethod={tuningMethod} setTuningMethod={setTuningMethod} gpuId={gpuId} setGpuId={setGpuId}
        seqLen={seqLen} setSeqLen={setSeqLen} maxPixels={maxPixels} setMaxPixels={setMaxPixels} precision={precision} setPrecision={setPrecision}
      />}
      <div className="studio-workspace-main min-w-0 flex-1 p-6 overflow-auto">
        <WorkspaceIntro space="vlm" actions={modes} />
        {showPipeline?<WorkflowBuilder draft={workflow} edit={setWorkflow} selected={selected} select={setSelected}/>:<>
        {!handoff && (stage === 'vlm_grpo' ? <CurrentPolicy kind="vlm" id={algorithm}/> : <ContextLesson area="stages" id={stage}/>)}
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList className="flex-wrap">
            <TabsTrigger value="launch">{t('tabs.launch')}</TabsTrigger>
            <TabsTrigger value="inference">Inference</TabsTrigger>
            <TabsTrigger value="history">{t('tabs.history')}</TabsTrigger>
            <TabsTrigger value="docs">{t('tabs.docs')}</TabsTrigger>
            <TabsTrigger value="playground">Playground</TabsTrigger>
          </TabsList>
          <TabsContent value="playground"><AlgorithmPlayground current={algorithm}/></TabsContent>
          <TabsContent value="docs"><AlgorithmGuide key={algorithm} kind="vlm" current={!handoff && stage==='vlm_grpo' ? algorithm : undefined}/></TabsContent>

          <TabsContent value="launch"><VLMLaunchTab config={config} apply={values => {
            if (values.batch_size !== undefined) setBatchSize(values.batch_size)
            if (values.learning_rate !== undefined) setLr(values.learning_rate)
            if (values.max_steps !== undefined) setMaxSteps(values.max_steps)
            if (values.preference_beta !== undefined || values.preference_margin !== undefined) {
              setPreferences(prev => ({
                ...prev,
                ...(values.preference_beta !== undefined && { preference_beta: values.preference_beta }),
                ...(values.preference_margin !== undefined && { preference_margin: values.preference_margin }),
              }))
            }
            if (values.ngu_threshold !== undefined) {
              setPreferences(prev => ({ ...prev, ngu_continue_prob: values.ngu_continue_prob, ngu_threshold: values.ngu_threshold, ngu_max_rounds: values.ngu_max_rounds,
                ngu_token_budget: values.ngu_token_budget, ngu_max_age: values.ngu_max_age }))
            }
            if (values.grpo_group_size !== undefined) setGroupSize(values.grpo_group_size)
            if (values.grpo_max_new_tokens !== undefined) setCompletionTokens(values.grpo_max_new_tokens)
          }} /></TabsContent>
          <TabsContent value="inference"><VLMInferenceTab /></TabsContent>
          <TabsContent value="history"><VLMHistoryTab /></TabsContent>
        </Tabs></>}
      </div>
    </div>
  )
}
