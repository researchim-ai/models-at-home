# Diffusion Studio

Open **Diffusion** in the sidebar. The page separates image generation from diffusion language models, with Launch, Generate, Data and History tabs. Jobs run locally in owned Python processes; downloading a checkpoint does not occupy GPU memory.

![Native masked diffusion: completed two-step mechanics run](screenshots/diffusion-studio.jpg)

## Supported paths

- **Native DDPM:** small RGB image denoiser trained from scratch, unconditional generation. Image sizes 16–128; JSONL or an image folder. DDPM epsilon-prediction objective, DDIM sampling. This is an educational model, not a replacement for a pretrained image generator.
- **Native masked diffusion text:** bidirectional byte-level Transformer trained from scratch. Plain-text pretraining or prompt/response SFT; inverse-corruption-probability weighted cross-entropy on corrupted target tokens only. Prompt and padding are excluded. Inference repeatedly reveals confident tokens; it does not call causal `generate()`.
- **Stable Diffusion 1.5:** text-to-image generation; full UNet or UNet LoRA training on image-caption pairs. VAE and text encoder remain frozen. SDXL/FLUX training is not silently routed through the SD1.5 trainer.
- **Stable Diffusion XL Base and FLUX.1-schnell:** pretrained generation, optional CPU offload. Their training adapters are not connected. FLUX normally uses four steps and guidance 0. Access to its Hugging Face repository may require approval.
- **LLaDA-8B-Instruct and iLLaDA-8B-Instruct:** separate same-position masked diffusion training (full/LoRA) and iterative sampling. Pretrained custom model code is executed only after enabling the explicit permission checkbox. Weight/code download revisions are pinned in the catalog. Full 8B optimization needs substantially more memory than LoRA.

Sources: [DDPM](https://arxiv.org/abs/2006.11239), [MDLM](https://arxiv.org/abs/2406.07524), [official LLaDA code and sampler](https://github.com/ML-GSAI/LLaDA), [iLLaDA weights](https://huggingface.co/GSAI-ML/iLLaDA-8B-Instruct), [Diffusers training](https://huggingface.co/docs/diffusers/en/training/text2image).

## Compare objectives on one U-Net

Choose **Images** and start with **Nano** at 32 × 32. Use a folder of RGB images or an image JSONL file. The native image models learn an unconditional distribution and ignore captions. Train each model before generating samples.

| Objective | What the network learns | Experiment |
| --- | --- | --- |
| [Flow Matching](https://arxiv.org/abs/2210.02747) | Velocity along a sine/cosine path from Gaussian noise to an image | Compare 8 and 32 Euler steps with the same seed. |
| [Rectified Flow](https://arxiv.org/abs/2209.03003) | Velocity along a straight path between independent noise and image samples | Compare with the curved path at equal sampling cost. This implements the first round only, without repeated reflow. |
| [Consistency Training](https://arxiv.org/abs/2310.14189) | Agreement between neighboring noise levels with a shared noise draw and a detached target | Compare 1, 2 and 4 passes. This teacher-free variant uses a fixed grid of 64 noise levels. |

Switching native image objectives keeps the dataset, validation split, size, seed and optimizer settings. It clears the previous weights and resume path. Repeat the settings check before training. Compare generated samples across multiple seeds. The two flow objectives report `velocity_mse` against different targets. Consistency Training reports `consistency_pseudo_huber`. Use each curve to track its own run.

### Run the experiment outside Studio

On **Launch**, choose a native image or masked text model and a dataset, then select **Download .ipynb**. The notebook includes source code, settings and local paths. Copy your data and any resume checkpoint separately when moving machines. Review the paths and run the checks before setting `START_TRAINING = True`. Image runs also save a PNG preview.

To exercise all six native notebook exports from the repository, run `.venv/bin/python scripts/smoke-diffusion-notebook.py --steps 3`. Add `--gpu 0` for the first CUDA device. The script runs in a temporary directory and discards its outputs.

## First experiment

1. Choose Native DDPM or Native masked diffusion text.
2. In Data, press **Prepare synthetic example**. This writes a small dataset in the workspace and opens Launch.
3. For a quick mechanics check, choose CPU and 2–10 optimizer steps. Run **Check settings**, then **Start Training**.
4. Inspect loss and the export path. **Use for generation** selects the export; check the new settings and generate.
5. History contains completed/failed jobs and checkpoint resume. Resume restores optimizer and Torch RNG; changing the dataset or architectural/training settings is rejected. Increasing max steps is allowed.

Synthetic demonstrations verify mechanics only. Training loss and generated demo images are not evidence of useful generalization. Evaluate quality on separate data and compare seeds and denoising budgets.

## Local datasets

Image-caption JSONL (paths relative to the JSONL):

```json
{"image":"images/0001.png","caption":"a red cube on a wooden table"}
```

Native DDPM also accepts a folder containing PNG/JPEG/WebP. It ignores captions. Native/model image loaders convert to RGB and center-crop/resize.

Text pretraining:

```json
{"text":"A diffusion model learns to remove corruption."}
```

Response-only supervised training:

```json
{"prompt":"Explain denoising: ","response":"A model reconstructs clean data from a corrupted input."}
```

For pretrained text models, the tokenizer's chat template formats the instruction when present. Truncation that removes every response target is rejected. The current bounded loader supports 100 MB / 50,000 examples; shard larger datasets. There is no automatic validation-set metric in this initial trainer.

## Runtime and storage

New Native installations include Diffusers 0.35.2 alongside the pinned Transformers 4.57.3 stack. Existing environments can install the matching dependencies with their own interpreter:

```bash
/path/to/python -m pip install -r requirements-diffusion.txt
```

Set `MAH_DIFFUSION_PYTHON=/absolute/path/to/python` to use a dedicated environment. Otherwise native text/DDPM jobs use the API Python; pretrained images use it when Diffusers is installed, or the configured foundation-model runtime as fallback. Native DDPM/MDLM require Torch, Pillow and safetensors, not Diffusers. In Docker the requirements file is copied to `/app/requirements-diffusion.txt`; dependency installation/rebuilding is separate. A cold Docker image build was not tested here.

Image workers use Torch SDPA and do not depend on an optional xformers wheel. Generation preserves each downloaded pipeline's safety components. Jobs use local-files-only/offline loading; Hugging Face downloads are separate and report gated access failures. Do not enable model-code permission for an untrusted checkpoint.

Use the base model directory plus **LoRA directory** to generate with an adapter. Full image exports include their pipeline; LoRA exports contain adapter files. Native exports contain `diffusion.json` and safetensors. Checkpoints also store optimizer and RNG state. Output is in `<workspace>/out/diffusion_*`; job records/logs are in `.runs/diffusion_*`.

Preflight validates settings, data, interpreter dependencies and an approximate RAM/VRAM/disk budget. It does not load every large checkpoint or guarantee the absence of OOM. ETA is derived from actual completed optimizer steps, not an invented fixed model speed. Current pretrained training is single-device full/LoRA, without QLoRA, distributed training, GRPO or Unsloth.

## Validation of this implementation

- Real native DDPM and text train → checkpoint resume → export → generation passed on CPU. Resumed versus uninterrupted step-4 weights were bitwise identical.
- Real tiny Stable Diffusion pipeline: full and LoRA training, optimizer resume, pipeline/adapter export reload and image generation passed on both Native Diffusers 0.35.2 and the separate Diffusers 0.43.0 runtime.
- Actual upstream LLaDA/iLLaDA classes, instantiated with small random configurations, passed full and LoRA masked loss/backward and iterative sampling. An additional round-trip with the real tokenizers passed full/LoRA training, export reload, generation and optimizer resume; tokenizer IDs were checked across export. This does not certify complete 8B checkpoint training or generation quality.
- Full SDXL, FLUX and 8B pretrained weights were not downloaded/trained as part of this implementation. These paths remain hardware/checkpoint-dependent and require real model-scale validation.
- Reproducible mechanics scripts: `scripts/smoke-diffusion.py` (tiny SD full/LoRA, offline) and `scripts/smoke-diffusion-llm.py` (pinned upstream class code, tiny configurations, no 8B weights). Use `--roundtrip` with the LLM script to include real tokenizer/export checks. Native/API checks: `backend/tests/test_diffusion.py`.

## Very small models from scratch and RTX 3090 validation

The native families have an explicit **From scratch · random weights** mode and Nano/Tiny/Small presets. They require no Hub checkpoint or pretrained tokenizer:

- Native CNN DDPM: **6,387 / 22,499 / 83,907** parameters.
- Native three-scale residual U-Net DDPM: **198,803 / 786,211 / 3,126,851** parameters.
- Native bidirectional byte masked Transformer: **46,052 / 166,404 / 925,700** parameters.

Native U-Net is the default new image experiment. Its timestep-conditioned residual blocks, multiscale down/up paths and skip connections provide a stronger architectural baseline than the minimal CNN. Linear and cosine noise schedules are supported and restored from exports. These are compact experimental architectures, not a claim of state-of-the-art image or language quality. Standard from-scratch U-Net diffusion training is also described in the [Diffusers guide](https://huggingface.co/docs/diffusers/en/training/unconditional_training); the cosine schedule follows [Improved DDPM](https://github.com/openai/improved-diffusion).

All seven configurations below were actually trained from random initialization on **NVIDIA GeForce RTX 3090**, physical GPU 1, Torch 2.7.0+cu126. No pretrained weights were used; outbound Python socket connections were blocked and zero network attempts occurred.

- CNN Nano, 32×32, batch 8: 100 steps; peak allocated **0.0684 GiB**; held-out synthetic denoising MSE **1.309 → 0.157**.
- U-Net Nano, 32×32, batch 8: 150 steps; peak allocated **0.0825 GiB**; held-out synthetic denoising MSE **1.098 → 0.111**.
- U-Net Tiny, 64×64, batch 4: 100 steps; peak allocated **0.1408 GiB**; held-out synthetic denoising MSE **1.102 → 0.079**.
- U-Net Small, 128×128, batch 2: 20 steps; peak allocated **0.3744 GiB**, peak reserved **0.4688 GiB**; held-out synthetic denoising MSE **1.249 → 0.701**.
- Masked text Nano, batch 8, 64-token budget: 200 steps; peak allocated **0.0643 GiB**; fully masked response CE **5.630 → 0.0067**; generated `red` for `Color: `.
- Masked text Tiny, batch 8, 64-token budget: 100 steps; peak allocated **0.0663 GiB**; fully masked response CE **5.931 → 0.0035**; generated `red`.
- Masked text Small, batch 4, 64-token budget: 50 steps; peak allocated **0.0798 GiB**; fully masked response CE **5.978 → 0.0013**; generated `red`.

Image evaluation used eight held-out synthetic images and a fixed noise/timestep draw. The text check intentionally tests memorizing one repeated response, not generalization. All exports reloaded and generated successfully. Nano U-Net and Nano text resumed on CUDA with bitwise equality to uninterrupted training under deterministic settings.

**Memory figures are PyTorch tensor allocator peaks**, not total device usage: CUDA contexts, driver/library allocations and other processes consume additional VRAM. These short synthetic runs and timings do not predict a real dataset's total training time or prove photorealistic image generation. [Raw measured results](diffusion-3090-validation-2026-11-26.json) include timings, batches and peak reserved memory.

To repeat on your selected GPU (use 0 on a machine with one GPU):

```bash
.venv/bin/python scripts/validate-diffusion-cuda.py --gpu 0 --output /tmp/diffusion-cuda.json
```

In the UI: choose Native U-Net or Native masked diffusion → **Nano** → Data / Prepare synthetic example → Train → CUDA and the desired GPU index → Check data and resources → Start training. Preflight shows the actual architecture's parameter count. The training card reports measured GPU name, peak allocated VRAM and steps/s. A trained export restores its own architecture size, including older Tiny exports.

Full AdamW training of an 8B model needs about **119 GiB just for FP32 weights, gradients and optimizer states**, before activations; it is not a 24 GB path. These native micro models are fully trainable from scratch on a 3090. The 8B pretrained LoRA path still needs its own model-scale validation and is not certified by the tiny CUDA tests.

A separate long-context stress check used **Small text, 925,700 parameters, batch 16 and 512 actual input tokens**, not just a 512-token budget: 20 CUDA optimizer steps completed, peak allocated **0.3758 GiB**, peak reserved **0.4219 GiB**, fully masked synthetic-text CE **5.861 → 1.290**. [Raw results](diffusion-3090-context512-2026-11-26.json). The short repeated-response benchmark above actually tokenizes to 12 tokens within its 64-token budget; it is a memorization sanity check. The longer check verifies the full supported sequence length fits on the tested GPU. Native text resource estimates now use width, layer count, actual generation budget and a conservative quadratic attention term.


### Independent validation during native training

All native image and masked text models accept an optional **Held-out validation dataset** in the Launch tab. Use the same formats as training, but supply an independent file/folder. The synthetic-example button prepares separate teaching splits automatically. `validation_path` and `eval_every` configure this through the API.

Evaluation runs every N optimizer steps and at the final step, on the first **64 examples at most**, in dataset order. Images use a fixed seeded noise/timestep sample and report the selected objective. DDPM reports noise-prediction MSE. Text masks all eligible target tokens, preserves conditioning/padding, and reports target-token-weighted cross entropy. These validation metrics have their own graph: they are not directly comparable to stochastic training loss and do not measure image aesthetics or general language ability.

Exact duplicate image-file bytes or token sequences across train/validation are rejected. This detects exact overlap, not near duplicates, re-encoded images, or semantic leakage; curate splits accordingly. Evaluation does not consume training RNG, perform optimizer updates, or alter the training mode. Checkpoints retain validation history and a fingerprint of the complete validation dataset; changing its contents blocks resume. Existing checkpoints without validation remain compatible when validation is left empty. Held-out evaluation for pretrained SD/LLaDA training is not yet connected and is explicitly rejected rather than silently ignored.

Verified on an ordinary RTX 3090 with `scripts/validate-diffusion-cuda.py --gpu 1 --case native_unet-nano --heldout --output /tmp/heldout-image.json` (and `native_mdlm-nano` for text). Both trained, generated and resumed with bitwise-equivalent weights. Image held-out MSE fell from 0.620 at step 10 to 0.082 at step 150. In the toy text test, held-out CE reached about 1.90 and later rose to 2.11 even while training memorization improved: this illustrates why a separate validation graph matters. These are synthetic mechanics checks, not quality benchmarks.

Raw CUDA validation records: [image run](diffusion-3090-heldout-image-2026-11-26.json), [text run](diffusion-3090-heldout-text-2026-11-26.json).

![Separate held-out and training curves after an actual RTX 3090 training job](screenshots/diffusion-validation.jpg)
