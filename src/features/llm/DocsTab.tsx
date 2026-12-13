import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import { Tabs, TabsList, TabsTrigger, TabsContent } from '@/components/ui/tabs'
import { Card, CardContent } from '@/components/ui/card'

export function DocsTab() {
  const { t } = useTranslation()
  const [section, setSection] = useState('quickstart')
  return (
    <Tabs value={section} onValueChange={setSection}>
      <TabsList>
        <TabsTrigger value="quickstart">{t('docs.quickstart')}</TabsTrigger>
        <TabsTrigger value="stages">{t('docs.stages')}</TabsTrigger>
        <TabsTrigger value="grpo">GRPO</TabsTrigger>
        <TabsTrigger value="lora">LoRA</TabsTrigger>
        <TabsTrigger value="distributed">{t('docs.distributed')}</TabsTrigger>
        <TabsTrigger value="optim">{t('docs.optimizations')}</TabsTrigger>
        <TabsTrigger value="trouble">{t('docs.troubleshooting')}</TabsTrigger>
      </TabsList>

      <TabsContent value="quickstart">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>{t('docs.quickstart')}</h3>
          <ol>
            <li>{t('docs.qs_1')}</li>
            <li>{t('docs.qs_2')}</li>
            <li>{t('docs.qs_3')}</li>
            <li>{t('docs.qs_4')}</li>
            <li>{t('docs.qs_5')}</li>
            <li>{t('docs.qs_6')}</li>
          </ol>
        </CardContent></Card>
      </TabsContent>

      <TabsContent value="stages">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>{t('docs.stages')}</h3>
          <ul>
            <li><strong>Pretrain</strong> — {t('docs.stage_pretrain')}</li>
            <li><strong>Continual Pretrain</strong> — {t('docs.stage_continual')}</li>
            <li><strong>SFT</strong> — {t('docs.stage_sft')}</li>
            <li><strong>GRPO</strong> — {t('docs.stage_grpo')}</li>
          </ul>
          <h3>{t('docs.architectures')}</h3>
          <ul>
            <li><strong>Home</strong> — LLaMA-style (RoPE, SwiGLU, RMSNorm)</li>
            <li><strong>Home MoE</strong> — Mixture-of-Experts</li>
            <li><strong>GPT-2</strong> — classic baseline</li>
            <li><strong>HuggingFace</strong> — {t('docs.arch_hf')}</li>
          </ul>
        </CardContent></Card>
      </TabsContent>

      <TabsContent value="grpo">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>GRPO — Group Relative Policy Optimization</h3>
          <p>{t('docs.grpo_intro')}</p>
          <ul>
            <li><strong>GRPO</strong> — {t('docs.grpo_grpo')}</li>
            <li><strong>Dr.GRPO</strong> — {t('docs.grpo_dr')}</li>
            <li><strong>DAPO</strong> — {t('docs.grpo_dapo')}</li>
            <li><strong>SDPO</strong> — {t('docs.grpo_sdpo')}</li>
          </ul>
          <p>{t('docs.grpo_tips')}</p>
        </CardContent></Card>
      </TabsContent>

      <TabsContent value="lora">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>LoRA / QLoRA</h3>
          <p>{t('docs.lora_intro')}</p>
          <ul>
            <li><strong>rank (r)</strong> — {t('docs.lora_r')}</li>
            <li><strong>alpha</strong> — {t('docs.lora_alpha')}</li>
            <li><strong>dropout</strong> — {t('docs.lora_dropout')}</li>
            <li><strong>target modules</strong> — {t('docs.lora_modules')}</li>
          </ul>
          <p>{t('docs.lora_tip')}</p>
        </CardContent></Card>
      </TabsContent>

      <TabsContent value="distributed">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>{t('docs.distributed')}</h3>
          <ul>
            <li><strong>Single GPU</strong> — {t('docs.dist_single')}</li>
            <li><strong>Multi-GPU (DDP)</strong> — {t('docs.dist_ddp')}</li>
            <li><strong>FSDP</strong> — {t('docs.dist_fsdp')}</li>
            <li><strong>DeepSpeed ZeRO-2/3</strong> — {t('docs.dist_deepspeed')}</li>
          </ul>
        </CardContent></Card>
      </TabsContent>

      <TabsContent value="optim">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>{t('docs.optimizations')}</h3>
          <ul>
            <li><strong>Flash Attention</strong> — {t('docs.opt_flash')}</li>
            <li><strong>Gradient Checkpointing</strong> — {t('docs.opt_gc')}</li>
            <li><strong>Liger Kernel</strong> — {t('docs.opt_liger')}</li>
            <li><strong>Mixed Precision (bf16)</strong> — {t('docs.opt_bf16')}</li>
            <li><strong>8-bit optimizer</strong> — {t('docs.opt_8bit')}</li>
          </ul>
        </CardContent></Card>
      </TabsContent>

      <TabsContent value="trouble">
        <Card><CardContent className="prose prose-invert max-w-none text-sm p-6">
          <h3>{t('docs.troubleshooting')}</h3>
          <ul>
            <li><strong>OOM</strong> — {t('docs.tr_oom')}</li>
            <li><strong>{t('docs.tr_loss_spike_t')}</strong> — {t('docs.tr_loss_spike')}</li>
            <li><strong>{t('docs.tr_plateau_t')}</strong> — {t('docs.tr_plateau')}</li>
            <li><strong>{t('docs.tr_gibberish_t')}</strong> — {t('docs.tr_gibberish')}</li>
            <li><strong>{t('docs.tr_slow_t')}</strong> — {t('docs.tr_slow')}</li>
          </ul>
        </CardContent></Card>
      </TabsContent>
    </Tabs>
  )
}
