import {expect, it, vi} from 'vitest'
import {act, fireEvent, render, screen, waitFor} from '@testing-library/react'
import {QueryClient, QueryClientProvider} from '@tanstack/react-query'
import {api} from '@/api/client'
import {RolloutPanel} from '@/features/llm/RolloutPanel'
import {useTrainingStore} from '@/stores/trainingStore'
import i18n from '@/i18n'

it('configures async rollouts without losing multi-turn tasks or sharing a device', async () => {
  await i18n.changeLanguage('en')
  vi.spyOn(api,'rolloutEngines').mockResolvedValue({
    linux:true, installed:{transformers:true,vllm:false,sglang:false},
  })
  const saved = useTrainingStore.getState()
  const cache = new QueryClient()
  const gpus = [0,1].map(id=>({id,memory_used_gb:1,memory_total_gb:24,memory_percent:4,utilization:null}))
  try {
    saved.updateConfig({stage:'grpo',grpo_algorithm:'grpo',training_backend:'models-at-home',tuning_method:'lora',
      lora_r:8,peft_variant:undefined,fp16_pure:false,mixed_precision:'bf16',parallel_mode:'single',policy_turns:4,
      policy_token_budget:0,grpo_group_size:4,grpo_temperature:.8,policy_rollout_gpu:undefined,policy_rollout_engine:undefined})
    render(<QueryClientProvider client={cache}><RolloutPanel gpus={gpus}/></QueryClientProvider>)
    fireEvent.click(screen.getByText('Separate rollout GPU'))
    const gpu = screen.getByLabelText('Rollout GPU')
    await waitFor(()=>expect(gpu).toBeEnabled())
    fireEvent.change(gpu,{target:{value:'0/1'}})
    expect(screen.getByLabelText('Rollout engine')).toHaveValue('transformers')
    expect(screen.getByText('vLLM · missing')).toBeDisabled()
    fireEvent.change(screen.getByLabelText('Rollout mode'),{target:{value:'async'}})
    fireEvent.click(screen.getByText('Set one group per step and T = 1'))
    expect(useTrainingStore.getState().config).toMatchObject({
      policy_turns:4,gpu_ids:[0],policy_rollout_gpu:1,policy_rollout_mode:'async',grpo_temperature:1,
      grpo_train_batch_size:4,grpo_prompt_batch_size:1,gradient_accumulation:1,
    })
    act(()=>saved.updateConfig({gpu_ids:[1]}))
    expect(useTrainingStore.getState().config.policy_rollout_gpu).toBeUndefined()
    expect(useTrainingStore.getState().config.policy_rollout_mode).toBeUndefined()
  } finally {
    act(()=>useTrainingStore.setState(saved))
    vi.restoreAllMocks()
    cache.clear()
  }
})
