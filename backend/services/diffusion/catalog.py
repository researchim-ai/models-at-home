"""Explicit capabilities: a model appearing here does not imply all tuning methods."""
from .transport import catalog as transport_catalog

MODELS = [
    dict(id='native_unet', name='Native U-Net DDPM · from scratch', kind='image', family='native_ddpm', repo_id='', revision='', methods=['full'], parameters=0,
         description='Small three-scale U-Net with timestep-conditioned residual blocks and skip connections. Nano/Tiny/Small sizes, no pretrained weights required. Unconditional image generation.', source='https://arxiv.org/abs/2006.11239', license='Project license'),
    *transport_catalog(),
    dict(id='native_ddpm', name='Native DDPM · images', kind='image', family='native_ddpm', repo_id='', revision='', methods=['full'], parameters=120000,
         description='Train a small unconditional image denoiser from scratch. CPU-friendly experiments, not pretrained text-to-image.', source='https://arxiv.org/abs/2006.11239', license='Project license'),
    dict(id='native_mdlm', name='Native masked diffusion · text', kind='text', family='native_mdlm', repo_id='', revision='', methods=['full'], parameters=150000,
         description='Bidirectional byte-level Transformer; masked-token diffusion pretraining and response-only SFT from scratch.', source='https://arxiv.org/abs/2406.07524', license='Project license'),
    dict(id='sd15', name='Stable Diffusion 1.5', kind='image', family='sd15', repo_id='stable-diffusion-v1-5/stable-diffusion-v1-5', revision='451f4fe16113bff5a5d2269ed5ad43b0592e9a14', methods=['lora','full'], parameters=1067000000,
         description='Text-to-image; train UNet weights or a UNet LoRA on image-caption pairs. VAE and text encoder remain frozen.', source='https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5', license='CreativeML OpenRAIL-M'),
    dict(id='sdxl', name='Stable Diffusion XL · Base', kind='image', family='sdxl', repo_id='stabilityai/stable-diffusion-xl-base-1.0', revision='462165984030d82259a11f4367a4eed129e94a7b', methods=[], parameters=3500000000,
         description='Pretrained text-to-image generation. Training adapter not connected in this release.', source='https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0', license='CreativeML OpenRAIL++-M'),
    dict(id='flux_schnell', name='FLUX.1 · schnell', kind='image', family='flux', repo_id='black-forest-labs/FLUX.1-schnell', revision='169573f54945f633efbe126a40a5676b4228363c', methods=[], parameters=16000000000,
         description='Distilled text-to-image generation, typically four steps and guidance 0. Large RAM requirement with CPU offload; Hugging Face access may be required.', source='https://huggingface.co/black-forest-labs/FLUX.1-schnell', license='Apache-2.0'),
    dict(id='llada', name='LLaDA · 8B Instruct', kind='text', family='llada', repo_id='GSAI-ML/LLaDA-8B-Instruct', revision='08b83a6feb34df1a6011b80c3c00c7563e963b07', methods=['lora','full'], parameters=8000000000, mask_id=126336,
         description='Masked diffusion LLM. Iterative confidence-based decoding; masked pretraining / response-only SFT. Requires explicit permission to run the downloaded model code.', source='https://github.com/ML-GSAI/LLaDA', license='MIT'),
    dict(id='illada', name='iLLaDA · 8B Instruct', kind='text', family='llada', repo_id='GSAI-ML/iLLaDA-8B-Instruct', revision='5769f049224b2cff61106ebce0429ede5deeb434', methods=['lora','full'], parameters=8000000000, mask_id=5,
         description='Improved masked diffusion LLM from the LLaDA authors. Same-position masked-token objective; custom code must be explicitly enabled.', source='https://huggingface.co/GSAI-ML/iLLaDA-8B-Instruct', license='Apache-2.0'),
]

def model_info(model_id):
    for row in MODELS:
        if row['id'] == model_id: return row.copy()
    raise ValueError('Unknown diffusion model')


def download_spec(model_id):
    info = model_info(model_id)
    if not info['repo_id']: raise ValueError('Native models train from scratch; no weights to download')
    # Avoid multiple weight formats, fp16 variants and original standalone checkpoints.
    patterns = ['*.json', '*.py', '*.safetensors', '*.model', 'tokenizer*', 'vocab.*', 'merges.txt', 'special_tokens_map.json'] if info['kind']=='text' else [
        'model_index.json', 'unet/config.json', 'unet/diffusion_pytorch_model.safetensors',
        'transformer/config.json', 'transformer/diffusion_pytorch_model.safetensors', 'transformer/diffusion_pytorch_model-*.safetensors', 'transformer/*.json',
        'vae/config.json', 'vae/diffusion_pytorch_model.safetensors', 'scheduler/*',
        'text_encoder/config.json', 'text_encoder/model.safetensors', 'text_encoder_2/config.json',
        'text_encoder_2/model.safetensors', 'text_encoder_2/model-*.safetensors', 'text_encoder_2/*.json', 'tokenizer/*', 'tokenizer_2/*',
        'safety_checker/config.json', 'safety_checker/model.safetensors', 'feature_extractor/*']
    return dict(repo_id=info['repo_id'], revision=info['revision'], patterns=patterns)
