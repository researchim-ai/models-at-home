

export interface DatasetPreset {
  label: string
  repo: string
  subset?: string
  split?: string
}

export const DATASET_PRESETS: Record<string, DatasetPreset[]> = {
  pretrain: [
    { label: 'FineWeb-2 (Russian)', repo: 'HuggingFaceFW/fineweb-2', subset: 'rus_Cyrl', split: 'train' },
    { label: 'FineWeb-Edu', repo: 'HuggingFaceFW/fineweb-edu', subset: 'sample-10BT', split: 'train' },
    { label: 'Wikipedia (ru)', repo: 'wikimedia/wikipedia', subset: '20231101.ru', split: 'train' },
    { label: 'C4 (en)', repo: 'allenai/c4', subset: 'en', split: 'train' },
  ],
  continual_pretrain: [
    { label: 'FineWeb-2 (Russian)', repo: 'HuggingFaceFW/fineweb-2', subset: 'rus_Cyrl', split: 'train' },
    { label: 'Wikipedia (ru)', repo: 'wikimedia/wikipedia', subset: '20231101.ru', split: 'train' },
  ],
  sft: [
    { label: 'OpenOrca (ru)', repo: 'd0rj/OpenOrca-ru', split: 'train' },
    { label: 'Alpaca (cleaned)', repo: 'yahma/alpaca-cleaned', split: 'train' },
    { label: 'UltraChat 200k', repo: 'HuggingFaceH4/ultrachat_200k', split: 'train_sft' },
    { label: 'OpenHermes 2.5', repo: 'teknium/OpenHermes-2.5', split: 'train' },
  ],
  grpo: [
    { label: 'GSM8K (math)', repo: 'openai/gsm8k', subset: 'main', split: 'train' },
    { label: 'MATH', repo: 'hendrycks/competition_math', split: 'train' },
    { label: 'ru-math (reasoning)', repo: 'd0rj/gsm8k-ru', split: 'train' },
  ],
}
