import { PolicySelect, RewardSelect } from '@/features/training'
import { ConfigPanel } from '@/components/layout/ConfigPanel'
import { ModelDownload } from '@/components/models/ModelDownload'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { useModels, useDatasets, useGpuInfo } from '@/api/hooks'

export function VLMConfigSidebar({
  stage, setStage,
  model, setModel,
  datasetPath, setDatasetPath,
  batchSize, setBatchSize,
  lr, setLr,
  maxSteps, setMaxSteps,
  tuningMethod, setTuningMethod, gpuId, setGpuId,
  backend, setBackend, algorithm, setAlgorithm, groupSize, setGroupSize, completionTokens, setCompletionTokens, reward, secondary, setReward,
  seqLen, setSeqLen, maxPixels, setMaxPixels, precision, setPrecision,
}: {
  stage: string; setStage: (v: string) => void
  model: string; setModel: (v: string) => void
  datasetPath: string; setDatasetPath: (v: string) => void
  batchSize: number; setBatchSize: (v: number) => void
  lr: number; setLr: (v: number) => void
  maxSteps: number; setMaxSteps: (v: number) => void
  backend: string; setBackend: (v: string) => void
  algorithm: string; setAlgorithm: (v: string) => void
  groupSize: number; setGroupSize: (v: number) => void
  completionTokens: number; setCompletionTokens: (v: number) => void
  reward: string
  secondary?: import('@/api/endpoints/pipelines').SecondaryReward
  setReward: (v: string, mix?: import('@/api/endpoints/pipelines').SecondaryReward) => void
  tuningMethod: string; setTuningMethod: (v: string) => void
  gpuId: number; setGpuId: (v: number) => void
  seqLen: number; setSeqLen: (v: number) => void
  maxPixels: number | undefined; setMaxPixels: (v: number | undefined) => void
  precision: string; setPrecision: (v: string) => void
}) {
  const [autoDownload,setAutoDownload]=useState(false)
  const { t } = useTranslation()
  const { data: gpuData } = useGpuInfo()
  const { data: modelsData } = useModels()
  const { data: datasetsData } = useDatasets()

  return (
    <ConfigPanel className="studio-config w-80 shrink-0 border-r border-border p-4 space-y-6 h-full">
      <div className="space-y-6">
        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            VLM Stage
          </Label>
          <Select
            options={[
              { value: 'vlm_pretrain', label: t('vlm.stage.pretrain') },
              { value: 'vlm_sft', label: t('vlm.stage.sft') },
              { value: 'vlm_grpo', label: t('training.posttraining')+' · VLM GRPO' },
            ]}
            value={stage}
            onChange={(e) => setStage(e.target.value)}
          />
          <p className="text-[11px] text-muted-foreground">GRPO использует наш homellm RL: несколько ответов на изображение, относительная награда и обновление политики.</p>
        </div>

        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('sidebar.base_model')}
          </Label>
          <Select
            options={[
              { value: '', label: '-- HF repo or local --' },
              ...['Qwen/Qwen3.5-0.8B', 'Qwen/Qwen3.5-2B', 'Qwen/Qwen3.5-4B',
                'Qwen/Qwen3-VL-2B-Instruct', 'Qwen/Qwen3-VL-4B-Instruct',
                'google/gemma-3-4b-it'].map(value => ({ value, label: value })),
              ...(modelsData?.models ?? []).map((m) => ({ value: m.path, label: m.name })),
            ]}
            value={model}
            onChange={(e) => {setModel(e.target.value);setAutoDownload(true)}}
          />
          <Input
            data-training-field="model" placeholder="e.g. Qwen/Qwen3.5-0.8B"
            value={model}
            onChange={(e) => {setModel(e.target.value);setAutoDownload(false)}}
            onBlur={()=>setAutoDownload(true)}
          />
          {model&&<ModelDownload repoId={model} auto={autoDownload}/>}
        </div>

        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Dataset
          </Label>
          <Select
            options={[
              { value: '', label: '-- select dataset or type path --' },
              ...(datasetsData?.datasets ?? []).map((d) => ({ value: d.path, label: d.name })),
            ]}
            value={datasetPath}
            onChange={(e) => setDatasetPath(e.target.value)}
          />
          <Input
            data-training-field="data" placeholder="datasets/my_vlm_dataset.jsonl"
            value={datasetPath}
            onChange={(e) => setDatasetPath(e.target.value)}
          />
          {!datasetPath && (
            <p className="text-[11px] text-warning">
              Для VLM-тренировки нужен dataset_path
            </p>
          )}
        </div>

        <div className="space-y-3">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('sidebar.hyperparams')}
          </Label>
          <Slider
            label={t('training.batch_size')}
            value={batchSize}
            onValueChange={setBatchSize}
            min={1} max={16} step={1}
          />
          <div className="space-y-1">
            <Label className="text-xs">{t('training.learning_rate')}</Label>
            <Input
              type="number"
              data-training-field="parameters" step="0.000001"
              value={lr}
              onChange={(e) => setLr(parseFloat(e.target.value))}
            />
          </div>
          <Slider label={t('training.max_steps')} value={maxSteps} onValueChange={setMaxSteps}
            min={1} max={10000} step={1} />
          <Label className="text-xs">Training backend</Label>
          <Select aria-label="VLM backend" value={backend} onChange={event => setBackend(event.target.value)}
            options={[{ value: 'transformers', label: 'Transformers' }, { value: 'unsloth', label: 'Unsloth' }]} />
          {stage === 'vlm_grpo' && <div className="space-y-2">
            <Label className="text-xs">{t('training.posttraining')}</Label>
            <PolicySelect label="VLM GRPO algorithm" value={algorithm} onChange={setAlgorithm}/>
            <Label className="text-xs">Ответов на один prompt</Label>
            <Input aria-label="VLM GRPO group size" type="number" min={2} max={64} value={groupSize}
              onChange={event => setGroupSize(Number(event.target.value))} />
            <Label className="text-xs">Максимум токенов ответа</Label>
            <Input aria-label="VLM GRPO completion tokens" type="number" min={1} value={completionTokens}
              onChange={event => setCompletionTokens(Number(event.target.value))} />
            <Label className="text-xs">Reward</Label>
            <RewardSelect kind="vlm" value={reward} secondary={secondary} onChange={setReward} />
            <p className="text-[11px] text-muted-foreground">Нужен эталонный answer. Batch size задаёт число prompt-групп; градиенты считаются по одному ответу для экономии VRAM. Одинаковые награды дают нулевой reward-сигнал.</p>
          </div>}
          <Label className="text-xs">Tuning</Label>
          <Select aria-label="VLM tuning" options={[{ value: 'full', label: 'Full fine-tuning' },
            { value: 'lora', label: 'LoRA' }, { value: 'qlora', label: 'QLoRA (4-bit)' }]}
            value={tuningMethod} onChange={event => setTuningMethod(event.target.value)} />
          <Label className="text-xs">GPU</Label>
          <Select aria-label="VLM GPU" options={gpuData?.gpus?.length ? gpuData.gpus.map(gpu => ({ value: String(gpu.id), label: `GPU ${gpu.id}` }))
            : [{ value: '0', label: 'GPU 0' }]} value={String(gpuId)} onChange={event => setGpuId(Number(event.target.value))} />
          <Label htmlFor="vlm-seq-len" className="text-xs">Максимум токенов после processor</Label>
          <Input id="vlm-seq-len" type="number" min={1} value={seqLen} onChange={event => setSeqLen(Number(event.target.value))} />
          <Label htmlFor="vlm-max-pixels" className="text-xs">Лимит пикселей изображения (опционально)</Label>
          <Input id="vlm-max-pixels" type="number" min={1} value={maxPixels ?? ''} placeholder="Processor default"
            onChange={event => setMaxPixels(event.target.value === '' ? undefined : Number(event.target.value))} />
          <Label className="text-xs">Precision</Label>
          <Select aria-label="VLM precision" options={[{ value: 'no', label: 'Float32' }, { value: 'fp16', label: 'Float16' }, { value: 'bf16', label: 'BFloat16' }]}
            value={precision} onChange={event => setPrecision(event.target.value)} />
        </div>

        {gpuData?.gpus?.map((gpu) => (
          <div key={gpu.id} className="rounded-lg bg-muted/50 p-2.5 space-y-1">
            <div className="flex justify-between text-xs">
              <span>GPU {gpu.id}</span>
              <span>{gpu.memory_used_gb.toFixed(1)} / {gpu.memory_total_gb.toFixed(1)} GB</span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-secondary overflow-hidden">
              <div className="h-full bg-primary" style={{ width: `${gpu.memory_percent}%` }} />
            </div>
          </div>
        ))}
      </div>
    </ConfigPanel>
  )
}
