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
import { VLMConfigSidebar } from '@/features/vlm/ConfigSidebar'
import { VLMLaunchTab } from '@/features/vlm/LaunchTab'
import { VLMInferenceTab } from '@/features/vlm/InferenceTab'
import { VLMHistoryTab } from '@/features/vlm/HistoryTab'

export function VLMStudio() {
  const { t } = useTranslation()
  const handoff=useLabStore(state=>state.handoffs.vlm)
  const navigate=useNavigate()
  const [device,setDevice]=useState('auto')
  const [researchDiagnostics,setResearchDiagnostics]=useState(true)
  const [visionSize,setVisionSize]=useState(handoff?.profile.vision_image_size??32)
  const [patchSize,setPatchSize]=useState(handoff?.profile.vision_patch_size??8)
  const [activeTab, setActiveTab] = useState('launch')

  const [stage, setStage] = useState('vlm_sft')
  const [model, setModel] = useState('')
  const [datasetPath, setDatasetPath] = useState('')
  const importedDataset=useAgentDataHandoff(s=>s.vlmPath)
  useEffect(()=>{if(importedDataset){setDatasetPath(importedDataset);setStage('vlm_sft');useAgentDataHandoff.getState().clear()}},[importedDataset])
  const [batchSize, setBatchSize] = useState(2)
  const [lr, setLr] = useState(handoff?3e-4:2e-5)
  const [maxSteps, setMaxSteps] = useState(500)
  const [epochs] = useState(1)
  const [backend, setBackend] = useState('transformers')
  const [algorithm, setAlgorithm] = useState('grpo')
  const [groupSize, setGroupSize] = useState(4)
  const [completionTokens, setCompletionTokens] = useState(256)
  const [secondary, setSecondary] = useState<import('@/api/endpoints/pipelines').SecondaryReward>()
  const [reward, setReward] = useState('exact_match')
  const [experimentName] = useState(() => `vlm_${Date.now().toString(36)}`)
  const [tuningMethod, setTuningMethod] = useState(handoff?'full':'lora')
  const [gpuId, setGpuId] = useState(0)
  const [seqLen, setSeqLen] = useState(Number(handoff?.blueprint.max_position_embeddings??2048))
  const [maxPixels, setMaxPixels] = useState<number | undefined>(undefined)
  const [precision, setPrecision] = useState(handoff?'no':'bf16')

  const config = {
    stage,
    model_path: model,
    dataset_path: datasetPath,
    batch_size: batchSize,
    learning_rate: lr,
    max_steps: maxSteps,
    training_backend: backend,
    grpo_algorithm: algorithm,
    grpo_group_size: groupSize,
    grpo_max_new_tokens: completionTokens,
    grpo_reward_fn: reward,
    grpo_secondary_reward: !handoff && stage === 'vlm_grpo' ? secondary : undefined,
    num_epochs: epochs,
    use_lora: tuningMethod !== 'full',
    tuning_method: tuningMethod,
    gpu_ids: [gpuId],
    seq_len: seqLen,
    max_pixels: maxPixels,
    mixed_precision: precision,
    experiment_name: experimentName,
    ...(handoff?{architecture:'blueprint_vlm',model_blueprint_spec:handoff.blueprint,source_blueprint_spec:handoff.blueprint,model_blueprint:handoff.path,model_path:handoff.path,
      research_diagnostics:researchDiagnostics,stage:'vlm_sft',training_backend:'transformers',tuning_method:'full',use_lora:false,freeze_vision_tower:false,
      device,vision_image_size:visionSize,vision_patch_size:patchSize,warmup_steps:0,save_every:Math.min(100,maxSteps)}:{}),
  }

  return (
    <div className="studio-workspace flex h-full">
      {handoff?<BlueprintTrainingPanel handoff={handoff} settings={{dataset_path:datasetPath,batch_size:batchSize,learning_rate:lr,max_steps:maxSteps,mixed_precision:precision,device,vision_image_size:visionSize,vision_patch_size:patchSize,research_diagnostics:researchDiagnostics}}
        patch={value=>{if(value.research_diagnostics!==undefined)setResearchDiagnostics(value.research_diagnostics);if(value.dataset_path!==undefined)setDatasetPath(value.dataset_path);if(value.batch_size!==undefined)setBatchSize(value.batch_size);if(value.learning_rate!==undefined)setLr(value.learning_rate);if(value.max_steps!==undefined)setMaxSteps(value.max_steps);if(value.mixed_precision!==undefined)setPrecision(value.mixed_precision);if(value.device!==undefined)setDevice(value.device);if(value.vision_image_size!==undefined)setVisionSize(value.vision_image_size);if(value.vision_patch_size!==undefined)setPatchSize(value.vision_patch_size)}}
        example={async()=>{try{const data=await api.researchExamples();setDatasetPath(data.train);setMaxSteps(20)}catch(e){toast.error(String(e))}}}
        detach={()=>{useLabStore.getState().clearHandoff('vlm');setModel('');setTuningMethod('lora');setPrecision('bf16');navigate('/vlm')}} />:<VLMConfigSidebar
        stage={stage} setStage={setStage}
        model={model} setModel={setModel}
          datasetPath={datasetPath} setDatasetPath={setDatasetPath}
        batchSize={batchSize} setBatchSize={setBatchSize}
        lr={lr} setLr={setLr}
        maxSteps={maxSteps} setMaxSteps={setMaxSteps}
        backend={backend} setBackend={setBackend} algorithm={algorithm} setAlgorithm={setAlgorithm}
        groupSize={groupSize} setGroupSize={setGroupSize} completionTokens={completionTokens} setCompletionTokens={setCompletionTokens}
        reward={reward} secondary={secondary} setReward={(id, mix) => { setReward(id); setSecondary(mix) }}
        tuningMethod={tuningMethod} setTuningMethod={setTuningMethod} gpuId={gpuId} setGpuId={setGpuId}
        seqLen={seqLen} setSeqLen={setSeqLen} maxPixels={maxPixels} setMaxPixels={setMaxPixels} precision={precision} setPrecision={setPrecision}
      />}
      <div className="studio-workspace-main min-w-0 flex-1 p-6 overflow-auto">
        <WorkspaceIntro space="vlm" />
        <Tabs value={activeTab} onValueChange={setActiveTab}>
          <TabsList>
            <TabsTrigger value="launch">{t('tabs.launch')}</TabsTrigger>
            <TabsTrigger value="inference">Inference</TabsTrigger>
            <TabsTrigger value="history">{t('tabs.history')}</TabsTrigger>
          </TabsList>

          <TabsContent value="launch"><VLMLaunchTab config={config} apply={values => {
            if (values.batch_size !== undefined) setBatchSize(values.batch_size)
            if (values.learning_rate !== undefined) setLr(values.learning_rate)
            if (values.max_steps !== undefined) setMaxSteps(values.max_steps)
            if (values.grpo_group_size !== undefined) setGroupSize(values.grpo_group_size)
            if (values.grpo_max_new_tokens !== undefined) setCompletionTokens(values.grpo_max_new_tokens)
          }} /></TabsContent>
          <TabsContent value="inference"><VLMInferenceTab /></TabsContent>
          <TabsContent value="history"><VLMHistoryTab /></TabsContent>
        </Tabs>
      </div>
    </div>
  )
}
