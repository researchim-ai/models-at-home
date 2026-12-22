import { OptimizerControls } from '@/features/training/OptimizerControls'
import { AdapterControls } from '@/features/training/AdapterControls'
import { EvaluationFields } from '@/features/training/PolicyEvaluation'
import { NGUPanel } from '@/features/training/NGUPanel'
import { PreferencePanel } from '@/features/training/PreferencePanel'
import { preferenceDefaults, usePolicyCatalog } from '@/features/training/preferences'
import { ScoringBatch } from '@/features/training/ScoringBatch'
import { PolicySelect, RewardSelect } from '@/features/training'
import { ConfigPanel } from '@/components/layout/ConfigPanel'
import { ModelDownload } from '@/components/models/ModelDownload'
import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Input } from '@/components/ui/input'
import { Select } from '@/components/ui/select'
import { Label } from '@/components/ui/label'
import { Slider } from '@/components/ui/slider'
import { Progress } from '@/components/ui/progress'
import { useTrainingStore } from '@/stores/trainingStore'
import { useGpuInfo } from '@/api/hooks'

export function ConfigSidebar() {
  const [autoDownload,setAutoDownload]=useState(false)
  const { t, i18n } = useTranslation()
  const russian = i18n.language.startsWith('ru')
  const { config, updateConfig, setStage } = useTrainingStore()
  const { data: gpuData } = useGpuInfo()

  const stage = config.stage ?? 'pretrain'
  const findPolicy = usePolicyCatalog()
  const policy = findPolicy(config.grpo_algorithm)
  const mode = policy?.mode ?? 'rollout'
  const offline = mode === 'pairs' || mode === 'teacher'
  const nativePolicy = stage === 'grpo' && (config.parallel_mode ?? 'single') === 'single' && !(config.fp16_pure && config.mixed_precision === 'fp16')

  const stageOptions = [
    { value: 'pretrain', label: t('stage.pretrain') },
    { value: 'continual_pretrain', label: t('stage.continual_pretrain') },
    { value: 'sft', label: t('stage.sft') },
    { value: 'grpo', label: t('training.posttraining') },
  ]

  const precisionOptions = [
    { value: 'no', label: 'Float32 (no)' },
    { value: 'fp16', label: 'Float16' },
    { value: 'bf16', label: 'BFloat16' },
  ]

  const schedulerOptions = [
    { value: 'cosine', label: 'Cosine (with warmup)' },
    { value: 'linear', label: 'Linear (with warmup)' },
    { value: 'constant_with_warmup', label: 'Constant (with warmup)' },
    { value: 'cosine_with_restarts', label: 'Cosine with Restarts (with warmup)' },
  ]

  const tuningOptions = (config.training_backend === 'unsloth'
    ? [
        ...(stage === 'grpo' ? [{ value: 'full', label: 'Full fine-tuning' }] : []),
        { value: 'lora', label: 'LoRA' },
        { value: 'qlora', label: 'QLoRA (4-bit + LoRA)' },
      ]
    : [
        { value: 'full', label: 'Full fine-tuning' },
        { value: 'lora', label: 'LoRA' },
        { value: 'qlora', label: 'QLoRA (4-bit + LoRA)' },
      ])

  const LORA_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'lm_head', 'embed_tokens']

  const archOptions =
    stage === 'pretrain'
      ? [
          { value: 'home', label: 'HomeModel (LLaMA-style)' },
          { value: 'gpt2', label: 'GPT-2 (Classic)' },
          { value: 'home_moe', label: 'HomeModel MoE' },
          { value: 'blueprint', label: 'Model Builder blueprint' },
          { value: 'hf', label: 'HuggingFace arch (from scratch)' },
        ]
      : [
          { value: 'hf', label: 'HuggingFace Model' },
          { value: 'checkpoint', label: 'Локальный checkpoint' },
        ]

  const tuningMethod = config.tuning_method ?? 'full'
  const isLora = tuningMethod === 'lora' || tuningMethod === 'qlora'
  const trainingMode = config.training_mode ?? (stage === 'sft' ? 'epochs' : 'steps')
  const isPretrainArch = stage === 'pretrain' && !['hf', 'blueprint'].includes(config.model_type ?? 'home')
  const toggleModule = (m: string) => {
    const cur = config.lora_target_modules ?? []
    updateConfig({
      lora_target_modules: cur.includes(m) ? cur.filter((x) => x !== m) : [...cur, m],
    })
  }

  const parallelOptions = [
    { value: 'single', label: t('parallel.single_gpu') },
    { value: 'multi_gpu', label: 'Multi-GPU (DDP)' },
    { value: 'fsdp', label: 'FSDP' },
    { value: 'deepspeed_zero2', label: 'DeepSpeed ZeRO-2' },
    { value: 'deepspeed_zero3', label: 'DeepSpeed ZeRO-3' },
  ]

  const requiresBaseModel = stage === 'sft' || stage === 'continual_pretrain' || stage === 'grpo'

  return (
    <ConfigPanel className="studio-config w-80 shrink-0 border-r border-border p-4 space-y-6 h-full">
      <div className="space-y-6">
        {/* Stage */}
        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('sidebar.training_stage')}
          </Label>
          <Select
            aria-label="LLM training stage"
            options={stageOptions}
            value={stage}
            onChange={(e) => {
              const next = e.target.value as any
              setStage(next)
              if (next === 'pretrain' || next === 'continual_pretrain') updateConfig({ training_backend: 'models-at-home' })
            }}
          />
          <div className="rounded-md bg-muted/40 px-2.5 py-2 text-[11px] text-muted-foreground">
            {stage === 'pretrain' && 'Предобучение с нуля. LR~3e-4, большой warmup, seq_len.'}
            {stage === 'continual_pretrain' && 'Продолжение претрейна на новых токенах. Нужна базовая модель.'}
            {stage === 'sft' && 'Supervised fine-tuning по chat/instruct данным. Нужна базовая модель.'}
            {stage === 'grpo' && (russian?'Выберите метод. Формат данных и параметры зависят от алгоритма.':'Choose a method to see its required data and settings.')}
          </div>
          {stage==='grpo' && <div className="space-y-1">
              <Label className="text-xs">{russian?'Алгоритм':'Algorithm'}</Label>
              <PolicySelect label="LLM GRPO algorithm" native={nativePolicy}
                value={config.grpo_algorithm ?? 'grpo'}
                onChange={(id, defaults) => updateConfig({
                  grpo_algorithm: id, policy_rollout_gpu: findPolicy(id)?.prefetch ? config.policy_rollout_gpu : undefined, policy_turns: findPolicy(id)?.lookup ? config.policy_turns : undefined, ...defaults, ...preferenceDefaults(findPolicy(id)),
                  ...(['pairs', 'teacher'].includes(findPolicy(id)?.mode ?? 'rollout') && {
                    val_data_path: '', policy_save_best: false, policy_patience: 0, policy_token_budget: 0, grpo_reward_fn: 'exact_match', grpo_secondary_reward: undefined,
                    grpo_reward_recipe: undefined, grpo_reward_rules: [],
                  }),
                })}
              />
            </div>}
        </div>

        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {russian ? 'Движок обучения' : 'Training backend'}
          </Label>
          <Select aria-label="LLM training backend" value={config.training_backend ?? 'models-at-home'}
            options={[{value:'models-at-home',label:'Models at Home'},
              {value:'unsloth',label:'Unsloth',disabled:!['sft','grpo'].includes(stage)||config.model_type==='blueprint'}]}
            onChange={event => {
              const backend = event.target.value
              updateConfig(backend === 'unsloth' ? {
                training_backend: backend, tuning_method: stage === 'grpo' && config.tuning_method === 'full' ? 'full' : config.tuning_method === 'qlora' ? 'qlora' : 'lora',
                use_lora: !(stage === 'grpo' && config.tuning_method === 'full'),
                optimizer: ['adamw','adamw_8bit'].includes(config.optimizer ?? 'adamw') ? config.optimizer : 'adamw',
                sft_packing: false, sft_train_on_completions_only: false,
                grpo_algorithm: config.grpo_algorithm, fp16_pure: false,
              } : {training_backend: backend})
            }} />
          <p className="text-[11px] text-muted-foreground">{russian
            ? 'Unsloth доступен для SFT и GRPO на NVIDIA GPU и требует совместимого окружения.'
            : 'Unsloth supports SFT and GRPO on NVIDIA GPUs and requires a compatible environment.'}</p>
        </div>

        {config.model_type==='blueprint'&&<Label className="flex items-center gap-2 text-xs"><input type="checkbox" checked={!!config.research_diagnostics} onChange={e=>updateConfig({research_diagnostics:e.target.checked})}/>Capture research batch signals</Label>}
        {/* Model / Architecture */}
        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {stage === 'pretrain' ? t('sidebar.architecture') : t('sidebar.base_model')}
          </Label>
          <Select
            data-training-field="model" options={archOptions}
            value={config.model_type ?? (stage === 'pretrain' ? 'home' : 'hf')}
            onChange={(e) => updateConfig({ model_type: e.target.value })}
          />
          {(config.model_type === 'hf' || requiresBaseModel) && (
            <Input
              placeholder="e.g. Qwen/Qwen2.5-0.5B"
              value={config.base_model_path ?? config.model_path ?? ''}
              onChange={(e) => {setAutoDownload(false);updateConfig({base_model_path:e.target.value,model_path:e.target.value})}}
              onBlur={()=>setAutoDownload(true)}
            />
          )}
          {(config.model_type==='hf'||requiresBaseModel)&&!!(config.base_model_path||config.model_path)&&<ModelDownload repoId={config.base_model_path||config.model_path||''} auto={autoDownload}/>}
          {requiresBaseModel && !config.base_model_path && !config.model_path && (
            <p className="text-[11px] text-warning">
              Для этого этапа нужна базовая модель (HF repo или локальный путь)
            </p>
          )}
        </div>

        {stage === 'pretrain' && config.model_type === 'blueprint' && (
          <div className="space-y-2">
            <Label className="text-xs">Blueprint</Label>
            <Input value={config.model_blueprint ?? ''} placeholder="blueprints/my_model.json"
              onChange={event => updateConfig({ model_blueprint: event.target.value, model_blueprint_spec: null })} />
            <Label className="text-xs">Tokenizer</Label>
            <Input value={config.model_id ?? ''} placeholder="gpt2 or local tokenizer path"
              onChange={event => updateConfig({ model_id: event.target.value })} />
          </div>
        )}

        {/* Architecture params (pretrain from scratch) */}
        {isPretrainArch && (
          <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3">
            <Label className="text-xs font-semibold uppercase tracking-wide text-primary">
              {t('arch.title')}
            </Label>
            <Slider
              label={t('arch.hidden_size')}
              value={config.hidden_size ?? 512}
              onValueChange={(v) => updateConfig({ hidden_size: v })}
              min={128} max={2048} step={64}
            />
            <Slider
              label={t('arch.num_layers')}
              value={config.num_layers ?? 8}
              onValueChange={(v) => updateConfig({ num_layers: v })}
              min={nativePolicy ? 2 : 8} max={32} step={1}
            />
            <Slider
              label={t('arch.n_heads')}
              value={config.n_heads ?? 8}
              onValueChange={(v) => updateConfig({ n_heads: v })}
              min={nativePolicy ? 2 : 8} max={32} step={1}
            />
            {config.model_type === 'home_moe' && (
              <>
                <Slider
                  label={t('arch.num_experts')}
                  value={config.num_experts ?? 8}
                  onValueChange={(v) => updateConfig({ num_experts: v })}
                  min={nativePolicy ? 2 : 8} max={32} step={1}
                />
                <Slider
                  label={t('arch.experts_per_tok')}
                  value={config.num_experts_per_tok ?? 2}
                  onValueChange={(v) => updateConfig({ num_experts_per_tok: v })}
                  min={1} max={8} step={1}
                />
              </>
            )}
          </div>
        )}

        {/* Tuning method (full / LoRA / QLoRA) */}
        <div className="space-y-3">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('sidebar.tuning_method')}
          </Label>
          <Select
            options={tuningOptions}
            value={tuningMethod}
            onChange={(e) => {
              const m = e.target.value as 'full' | 'lora' | 'qlora'
              updateConfig({ tuning_method: m, use_lora: m !== 'full' })
            }}
          />
          {isLora && (
            <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3">
              {tuningMethod==='lora' && (stage==='sft'||nativePolicy) && (config.parallel_mode??'single')==='single' &&
                <AdapterControls settings={config} backend={config.training_backend} stage={stage} steps={config.max_steps}
                  lr={stage==='grpo'?(config.grpo_learning_rate||config.learning_rate||5e-6):(config.learning_rate??2e-5)}
                  change={patch=>updateConfig({...patch,
                    ...(patch.peft_variant==='adalora'?{training_mode:'steps' as const}:{}),
                    ...(patch.peft_variant==='loraplus'&&!['adamw','adamw_8bit'].includes(config.optimizer??'adamw')?{optimizer:'adamw' as const}:{}),
                    ...(patch.peft_variant&&patch.peft_variant!=='lora'?{policy_rollout_gpu:undefined}:{})})}/>}
              <Slider
                label={t('tuning.lora_r')}
                value={config.lora_r ?? 32}
                onValueChange={(v) => updateConfig({ lora_r: v, lora_rank: v })}
                min={8} max={128} step={8}
              />
              <Slider
                label={t('tuning.lora_alpha')}
                value={config.lora_alpha ?? 32}
                onValueChange={(v) => updateConfig({ lora_alpha: v })}
                min={8} max={256} step={8}
              />
              <Slider
                label={t('tuning.lora_dropout')}
                value={nativePolicy ? 0 : (config.lora_dropout ?? 0.05)}
                disabled={nativePolicy}
                title={nativePolicy ? 'Native policy updates disable dropout for consistent rollout probabilities' : undefined}
                onValueChange={(v) => updateConfig({ lora_dropout: v })}
                min={0} max={0.5} step={0.05}
                formatValue={(v) => v.toFixed(2)}
              />
              <div className="space-y-1">
                <Label className="text-xs">{t('tuning.target_modules')}</Label>
                <div className="flex flex-wrap gap-1.5">
                  {LORA_MODULES.map((m) => {
                    const active = (config.lora_target_modules ?? []).includes(m)
                    return (
                      <button
                        key={m}
                        type="button"
                        onClick={() => toggleModule(m)}
                        className={`rounded-md px-2 py-0.5 text-[10px] font-mono border transition-colors ${
                          active
                            ? 'bg-primary text-primary-foreground border-primary'
                            : 'bg-muted/40 text-muted-foreground border-border hover:bg-muted'
                        }`}
                      >
                        {m}
                      </button>
                    )
                  })}
                </div>
              </div>
            </div>
          )}
        </div>

        <Label className="block space-y-2 text-xs">{t('tabs.data')}
          <Input data-training-field="data" placeholder="datasets/train.jsonl"
            value={(stage === 'grpo' && config.grpo_dataset_path) || config.dataset_path || ''}
            onChange={e=>updateConfig(stage==='grpo' ? {grpo_dataset_path:e.target.value,dataset_path:e.target.value} : {dataset_path:e.target.value})}/>
        </Label>
        {nativePolicy && !offline && <EvaluationFields settings={config} change={updateConfig}
          trainingPath={config.grpo_dataset_path || config.dataset_path || ''} ngu={!!policy?.retry}/>}
        {/* Common Hyperparameters */}
        <div className="space-y-3">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('sidebar.hyperparams')}
          </Label>

          <OptimizerControls settings={config} change={updateConfig}/>

          <Slider
            data-training-field="parameters"
            label={stage === 'grpo' ? 'Train batch size' : t('training.batch_size')}
            value={
              stage === 'grpo'
                ? config.grpo_train_batch_size ?? 2
                : config.batch_size ?? 4
            }
            onValueChange={(v) =>
              stage === 'grpo'
                ? updateConfig({ grpo_train_batch_size: v, batch_size: v })
                : updateConfig({ batch_size: v })
            }
            min={1} max={stage === 'grpo' ? 32 : 256} step={1}
          />

          <Slider
            label={t('training.gradient_accumulation')}
            value={config.gradient_accumulation ?? 8}
            onValueChange={(v) => updateConfig({ gradient_accumulation: v })}
            min={1} max={32} step={1}
          />

          <div className="text-xs text-muted-foreground">
            {t('training.effective_batch')}:{' '}
            {((stage === 'grpo' ? config.grpo_train_batch_size ?? 2 : config.batch_size ?? 4)
              * (config.gradient_accumulation ?? 8))}
          </div>

          <div className="space-y-1">
            <Label className="text-xs">{t('training.learning_rate')}</Label>
            <Input
              type="number"
              step="0.000001"
              value={config.learning_rate ?? 5e-4}
              onChange={(e) => updateConfig({ learning_rate: parseFloat(e.target.value) })}
            />
            {stage === 'grpo' && (
              <p className="text-[11px] text-muted-foreground">
                LoRA: 5e-5 • Full FT: 1e-6 — 5e-6
              </p>
            )}
            {stage === 'sft' && (
              <p className="text-[11px] text-muted-foreground">
                Обычно 1e-5 — 5e-5 для LoRA, 1e-5 — 2e-5 для full FT
              </p>
            )}
          </div>

          <div className="space-y-1">
            <Label className="text-xs">{t('training.lr_scheduler')}</Label>
            <Select
              options={schedulerOptions}
              value={config.lr_scheduler ?? 'cosine'}
              onChange={(e) => updateConfig({ lr_scheduler: e.target.value, lr_schedule: e.target.value })}
            />
          </div>

          <Slider
            label={t('training.min_lr_ratio')}
            value={config.min_lr_ratio ?? 0.0}
            onValueChange={(v) => updateConfig({ min_lr_ratio: v })}
            min={0} max={0.2} step={0.01}
            formatValue={(v) => v.toFixed(2)}
          />

          <Slider
            label={t('training.warmup_steps')}
            value={config.warmup_steps ?? 1000}
            onValueChange={(v) => updateConfig({ warmup_steps: v })}
            min={0} max={10000} step={10}
          />

          {/* Epochs vs Max Steps */}
          <div className="space-y-1">
            <Label className="text-xs">{t('training.mode')}</Label>
            <div className="grid grid-cols-2 gap-1.5">
              {(['epochs', 'steps'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  disabled={m==='epochs' && config.peft_variant==='adalora'}
                  onClick={() => updateConfig({ training_mode: m })}
                  className={`rounded-md px-2 py-1 text-xs border transition-colors ${
                    trainingMode === m
                      ? 'bg-primary text-primary-foreground border-primary'
                      : 'bg-muted/40 text-muted-foreground border-border hover:bg-muted'
                  }`}
                >
                  {m === 'epochs' ? t('training.mode_epochs') : t('training.mode_steps')}
                </button>
              ))}
            </div>
          </div>

          {trainingMode === 'epochs' ? (
            <Slider
              label={t('training.epochs')}
              value={config.num_epochs ?? 1}
              onValueChange={(v) => updateConfig({ num_epochs: v, epochs: v })}
              min={1} max={10} step={1}
            />
          ) : (
            <Slider
              label={t('training.max_steps')}
              value={config.max_steps ?? 10000}
              onValueChange={(v) => updateConfig({ max_steps: v })}
              min={stage === 'grpo' ? 10 : 100}
              max={stage === 'pretrain' ? 1000000 : 100000}
              step={stage === 'grpo' ? 10 : 100}
            />
          )}

          <Slider
            label={t('training.max_grad_norm')}
            value={config.max_grad_norm ?? 1.0}
            onValueChange={(v) => updateConfig({ max_grad_norm: v })}
            min={0} max={10} step={0.1}
            formatValue={(v) => v.toFixed(1)}
          />

          <Slider
            label={t('training.weight_decay')}
            value={config.weight_decay ?? 0.1}
            onValueChange={(v) => updateConfig({ weight_decay: v })}
            min={0} max={1} step={0.01}
            formatValue={(v) => v.toFixed(2)}
          />

          <div className="grid grid-cols-2 gap-2">
            <div className="space-y-1">
              <Label className="text-xs">{t('training.betas')}</Label>
              <Input
                value={config.betas ?? '0.9,0.95'}
                onChange={(e) => updateConfig({ betas: e.target.value })}
              />
            </div>
            <div className="space-y-1">
              <Label className="text-xs">{t('training.eps')}</Label>
              <Input
                type="number"
                step="1e-9"
                value={config.eps ?? 1e-8}
                onChange={(e) => updateConfig({ eps: parseFloat(e.target.value) })}
              />
            </div>
          </div>
        </div>

        {/* PRETRAIN / CONTINUAL-specific */}
        {(stage === 'pretrain' || stage === 'continual_pretrain') && (
          <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3">
            <Label className="text-xs font-semibold uppercase tracking-wide text-primary">
              {stage === 'pretrain' ? 'Pretrain' : 'Continual Pretrain'}
            </Label>
            <Slider
              label="Sequence length"
              value={config.seq_len ?? 2048}
              onValueChange={(v) => updateConfig({ seq_len: v })}
              min={128} max={16384} step={128}
            />
            {stage === 'continual_pretrain' && (
              <p className="text-[11px] text-muted-foreground">
                Продолжает обучение LM-головы на новых токенах. Требует путь к базовой модели выше.
              </p>
            )}
          </div>
        )}

        {/* SFT-specific */}
        {stage === 'sft' && (
          <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3">
            <Label className="text-xs font-semibold uppercase tracking-wide text-green-500">
              SFT
            </Label>
            <div className="space-y-1">
              <Label className="text-xs">Формат данных</Label>
              <Select
                options={[
                  { value: 'chat', label: '💬 Chat (список сообщений)' },
                  { value: 'instruct', label: '📝 Instruct (поля)' },
                ]}
                value={config.sft_data_format ?? 'chat'}
                onChange={(e) => updateConfig({ sft_data_format: e.target.value as any })}
              />
            </div>
            <Slider
              label="Max sequence length"
              value={config.sft_max_seq_length ?? 2048}
              onValueChange={(v) => updateConfig({ sft_max_seq_length: v })}
              min={128} max={16384} step={128}
            />
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={config.sft_packing ?? false}
                onChange={(e) => updateConfig({ sft_packing: e.target.checked })}
                className="rounded"
              />
              Packing (склейка коротких примеров)
            </label>
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={config.sft_train_on_completions_only ?? false}
                onChange={(e) => updateConfig({ sft_train_on_completions_only: e.target.checked })}
                className="rounded"
              />
              Учиться только на ответах (mask user)
            </label>
            <p className="text-[11px] text-muted-foreground">
              Chat-template настраивается во вкладке «Data».
            </p>
          </div>
        )}

        {/* GRPO-specific */}
        {stage === 'grpo' && (
          <div className="space-y-3 rounded-lg border border-border bg-muted/20 p-3">
            <Label className="text-xs font-semibold uppercase tracking-wide text-purple-500">
              {russian?'Посттрейнинг':'Post-training'}
            </Label>
            {policy?.retry
              ? <NGUPanel settings={config} change={updateConfig} groupSize={config.grpo_group_size ?? 8}
                  maxTokens={config.grpo_max_new_tokens ?? 1024} />
              : <PreferencePanel policy={policy} settings={config} change={updateConfig} />}
            {nativePolicy && policy?.prefetch && (gpuData?.gpus.length ?? 0) > 1 &&
              <details className="space-y-2 rounded-md border p-3 text-xs">
                <summary className="cursor-pointer">vLLM · {russian?'асинхронная генерация (эксперимент)':'async rollout (experimental)'}</summary>
                <p>{russian
                  ? 'Для Linux с установленным vLLM. Выберите Transformers, LoRA до 64, AMP и отключите LOOKUP и лимит токенов. На второй GPU должна помещаться базовая модель.'
                  : 'Requires Linux with vLLM installed, Transformers, LoRA rank ≤64, AMP, no LOOKUP or token cap. The base model must fit on the second GPU.'}</p>
                <Select aria-label="vLLM GPU" value={config.policy_rollout_gpu == null ? '' : config.gpu_ids?.[0] + '/' + config.policy_rollout_gpu}
                  disabled={!!(config.peft_variant && config.peft_variant!=='lora') || config.training_backend !== 'models-at-home' || tuningMethod !== 'lora' ||
                    !!config.fp16_pure || config.mixed_precision === 'no' || (config.lora_r ?? 0) > 64 ||
                    (config.policy_turns ?? 1) > 1 || !!config.policy_token_budget}
                  options={[{value:'',label:russian?'Отключено':'Off'}, ...(gpuData?.gpus ?? []).flatMap(train =>
                    (gpuData?.gpus ?? []).filter(g=>g.id!==train.id).map(g=>({
                      value:train.id+'/'+g.id, label:(russian?'Обучение':'Training')+' GPU '+train.id+' · vLLM GPU '+g.id,
                    })))]}
                  onChange={event=>{
                    const [train,rollout] = event.target.value.split('/').map(Number)
                    updateConfig(event.target.value ? {gpu_ids:[train],policy_rollout_gpu:rollout} : {policy_rollout_gpu:undefined})
                  }}/>
              </details>}
            {nativePolicy && policy?.lookup && <>
              <Slider label={russian ? 'Ходы с инструментами · 1 выключает' : 'Tool turns · 1 disables tools'}
                value={config.policy_turns ?? 1} min={1} max={32} step={1}
                onValueChange={policy_turns => updateConfig({policy_turns})}/>
              {(config.policy_turns ?? 1) > 1 && <div className="space-y-2 rounded-md border p-3 text-xs">
                <p>{russian
                  ? 'По умолчанию нужен словарь lookup. SEARCH ищет подстроку в нём и возвращает до пяти ключей. CALC вычисляет одно действие (+ − * /) без словаря. Укажите доступные инструменты в policy_tools каждой строки. Модель пишет LOOKUP ключ и завершает ход. Награду получает за финальный ответ. Оставьте место для наблюдений в лимите длины.'
                  : 'Default LOOKUP uses a lookup table. SEARCH finds up to five keys by substring. CALC handles one arithmetic operation (+ - * /) without a table. Set policy_tools on each row. The model emits LOOKUP key and ends the turn. Only the final answer is scored. Leave room for observations in the length limit.'}</p>
                <p>{russian?'ACT меняет состояние среды. Оставьте ход для итогового ответа. До достижения цели награда равна нулю.':'ACT changes the environment state. Reserve one turn for the final answer. Reward is zero until the goal is reached.'}</p>
                <code className="block break-all">{JSON.stringify({prompt:'Call ACT open and return the color.',policy_tools:['ACT'],environment:{start:'box',goal:'inside',states:{box:{observation:'Closed',actions:{open:'inside'}},inside:{observation:'red'}}},answer:'red'})}</code>
                <code className="block break-all">{JSON.stringify({prompt:'Use SEARCH blue, then LOOKUP the matching key. Return the price.',policy_tools:['SEARCH','LOOKUP'],lookup:{sku42:'blue, price 12'},answer:'12'})}</code>
                <code className="block break-all">{JSON.stringify({prompt:'Call CALC 18 * 7 and return only the number.',policy_tools:['CALC'],answer:'126'})}</code>
                <code className="block break-all">{JSON.stringify({prompt:'Reply LOOKUP sku42, wait for Observation, then give only the value.',lookup:{sku42:'blue'},answer:'blue'})}</code>
              </div>}
            </>}
            {!offline && <>
            <Slider
              label="Group size (G)"
              value={config.grpo_group_size ?? 8}
              onValueChange={(v) => updateConfig({ grpo_group_size: v })}
              min={nativePolicy ? 2 : 8} max={32} step={1}
            />
            {mode === 'rollout' && nativePolicy && <ScoringBatch value={config.grpo_scoring_batch_size ?? 1}
              onChange={size => updateConfig({ grpo_scoring_batch_size: size })} />}
            {mode === 'rollout' && <Slider
              label="Prompt batch size"
              value={config.grpo_prompt_batch_size ?? 8}
              onValueChange={(v) => updateConfig({ grpo_prompt_batch_size: v })}
              min={1} max={64} step={1}
            />}
            <Slider
              label="Max new tokens"
              value={config.grpo_max_new_tokens ?? 1024}
              onValueChange={(v) => updateConfig({ grpo_max_new_tokens: v })}
              min={128} max={16384} step={128}
            />
            <Slider
              label="Temperature"
              value={config.grpo_temperature ?? 0.7}
              onValueChange={(v) => updateConfig({ grpo_temperature: v })}
              min={0.1} max={2.0} step={0.1}
              formatValue={(v) => v.toFixed(1)}
            />
            {mode === 'rollout' && <>
            <Slider
              label="KL weight"
              value={config.grpo_kl_weight ?? 0}
              onValueChange={(v) => updateConfig({ grpo_kl_weight: v })}
              min={0} max={0.1} step={0.001}
              formatValue={(v) => v.toFixed(3)}
            />
            {policy?.clipping !== 'smooth' && (['high', 'low'] as const).map(side => {
              const key = `grpo_clip_eps_${side}` as const
              const sequence = policy?.clipping === 'sequence'
              const fallback = policy?.text_defaults?.[key] ?? 0.2
              const label = `Clip ε (${side})`
              return <Slider key={side} label={label} aria-label={label}
                value={config[key] ?? fallback}
                onValueChange={value => updateConfig({ [key]: value })}
                min={sequence ? 0.0001 : 0.05} max={sequence ? 0.005 : 0.5}
                step={sequence ? 0.0001 : 0.01}
                formatValue={value => value.toFixed(sequence ? 4 : 2)}
              />
            })}
            </>}
            <Slider
              label="Max prompts"
              value={config.grpo_max_prompts ?? 1000}
              onValueChange={(v) => updateConfig({ grpo_max_prompts: v })}
              min={10} max={100000} step={10}
            />
            <div className="space-y-1">
              <Label className="text-xs">Reward функция</Label>
              <RewardSelect kind="llm" native={nativePolicy} value={config.grpo_reward_fn ?? 'exact_match'}
                secondary={config.grpo_secondary_reward} recipe={config.grpo_reward_recipe}
                onChange={(grpo_reward_fn, grpo_secondary_reward, grpo_reward_recipe) => updateConfig({ grpo_reward_fn, grpo_secondary_reward, grpo_reward_recipe, grpo_reward_rules: [] })} />
            </div>
            </>}
          </div>
        )}

        {/* Precision & Optimizations */}
        <div className="space-y-3">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('precision.mixed')}
          </Label>
          <Select
            options={precisionOptions}
            value={config.mixed_precision ?? 'bf16'}
            onChange={(e) => updateConfig({ mixed_precision: e.target.value })}
          />

          {config.mixed_precision === 'fp16' && (
            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={config.fp16_pure ?? false}
                onChange={(e) => updateConfig({ fp16_pure: e.target.checked })}
                className="rounded"
              />
              {t('precision.fp16_pure')}
            </label>
          )}

          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={config.flash_attention ?? true}
              onChange={(e) => updateConfig({ flash_attention: e.target.checked, use_flash_attention: e.target.checked })}
              className="rounded"
            />
            {t('precision.flash_attention')}
          </label>

          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={config.gradient_checkpointing ?? true}
              onChange={(e) => updateConfig({ gradient_checkpointing: e.target.checked, grad_checkpoint: e.target.checked })}
              className="rounded"
            />
            {t('precision.grad_checkpoint')}
          </label>

          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={!nativePolicy && (config.liger_kernel ?? true)}
              disabled={nativePolicy}
              onChange={(e) => updateConfig({ liger_kernel: e.target.checked, use_liger: e.target.checked })}
              className="rounded"
            />
            {t('precision.liger_kernel')}
          </label>

          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={!nativePolicy && (config.liger_fused_ce ?? true)}
              disabled={nativePolicy || !(config.liger_kernel ?? true)}
              onChange={(e) => updateConfig({ liger_fused_ce: e.target.checked })}
              className="rounded disabled:opacity-40"
            />
            {t('precision.liger_fused_ce')}
          </label>
        </div>

        {/* Parallel */}
        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('parallel.mode')}
          </Label>
          <Select
            options={parallelOptions}
            value={config.parallel_mode ?? 'single'}
            onChange={(e) => updateConfig({ parallel_mode: e.target.value })}
          />
        </div>

        {/* Output */}
        <div className="space-y-2">
          <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            {t('save.output_dir')}
          </Label>
          <Input
            value={config.output_dir ?? 'out'}
            onChange={(e) => updateConfig({ output_dir: e.target.value })}
          />
          <Slider
            label={t('save.save_every')}
            value={config.save_every ?? 100}
            onValueChange={(v) => updateConfig({ save_every: v })}
            min={1} max={5000} step={1}
          />
          <Slider
            label={t('save.log_every')}
            value={config.log_every ?? 10}
            onValueChange={(v) => updateConfig({ log_every: v })}
            min={1} max={1000} step={1}
          />
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              disabled={config.peft_variant==='adalora'}
              checked={config.peft_variant!=='adalora' && (config.export_on_checkpoint ?? true)}
              onChange={(e) => updateConfig({ export_on_checkpoint: e.target.checked })}
              className="rounded"
            />
            {t('save.export_on_checkpoint')}
          </label>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              disabled={['dora','adalora'].includes(config.peft_variant??'')}
              checked={!['dora','adalora'].includes(config.peft_variant??'') && (config.merge_lora ?? true)}
              onChange={(e) => updateConfig({ merge_lora: e.target.checked })}
              className="rounded"
            />
            {t('save.merge_lora')}
          </label>
        </div>

        {/* GPU Info */}
        {gpuData?.gpus && gpuData.gpus.length > 0 && (
          <div className="space-y-2">
            <Label className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              {t('sidebar.gpu_memory')}
            </Label>
            {gpuData.gpus.map((gpu) => (
              <div key={gpu.id} className="rounded-lg bg-muted/50 p-2.5 space-y-1">
                <div className="flex justify-between text-xs">
                  <span>GPU {gpu.id}</span>
                  <span>{gpu.memory_used_gb.toFixed(1)} / {gpu.memory_total_gb.toFixed(1)} GB</span>
                </div>
                <Progress value={gpu.memory_percent} />
              </div>
            ))}
          </div>
        )}
      </div>
    </ConfigPanel>
  )
}
