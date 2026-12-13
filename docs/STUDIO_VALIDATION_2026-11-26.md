# Studio validation — 2026-11-26

This audit used the Linux Native runtime and a separate disposable workspace. It combined automated tests, a real browser against the built frontend and API, and short real training runs. It is not certification of every model, hardware profile, or installer.

## Automated checks

- `.venv/bin/python -m pytest backend/tests -q`: **341 passed**, no skips; 39 dependency deprecation warnings.
- `npm test`: **95 passed, 1 skipped**. The skipped test is the opt-in full Native environment installation smoke.
- `npm run typecheck`: passed.
- `npx vite build`: passed, including Electron main/preload bundles. This does not build or validate OS installers.

## Real execution

- Home LLM: pretraining, checkpoint resume, inference and SFT.
- Looped Transformer: shared-core training, resume and inference.
- Native VLA hybrid actions: training, validation, bitwise resume, export and prediction.
- Tiny random Qwen3-VL, Transformers: full SFT and native homellm GRPO with LoRA; finite losses, changed trainable weights, frozen weights preserved, resume from step 2 to 4 and export reload with image inference. Native GRPO resumed/uninterrupted weights were bitwise identical. Random tiny weights verify mechanics, not useful image understanding or answer quality.
- Browser VLA: synthetic robotics demonstrations → preflight → 2 optimizer steps → final export → history and preview form.
- Browser world models: 2 real PushT episodes → 16 decoded frames → preview → train/validation paths and dimensions transferred to training → preflight → 2 optimizer steps → export and history. Observed loss 1.380901 and validation MSE 0.23188 are smoke values, not quality benchmarks.
- Browser DIAMOND Atari: model selection → verified local Hugging Face cache → CUDA initialization → next-frame calculation. Step 1 displayed at about 3.4 model FPS; the model was then released.
- Research Lab: saved small shared-core architecture, analysis and cold subprocess CPU forward/backward. Two optimizer steps, update norm 0.386, causality check passed.
- Notebooks: shipped lesson opened in an empty writable workspace, Run all completed in a real local Python kernel, printed validation MSE 0.0220201, rendered a plot, and saved a workspace copy.
- Study Center: shipped catalog, formatted article, tables and relative link from Transformer to LLM opened inside Studio.
- Agent Studio: session creation, all tabs, capabilities, tool catalog and Studio run history loaded. Agent inference was not started.

## Bugs corrected

- Bundled `homellm` code was resolved from writable data paths, breaking imports in a separate workspace and training/notebook workers.
- Cold custom-model/Transformers imports broke architecture analysis and its separate probe worker. ML bases now initialize before those imports; optional inference engine compatibility checks run in isolated subprocesses.
- VLM adapters expected helper functions and dataset constructor arguments absent in the bundled runtime. Added compatible attention selection, CUDA checks and dataset field mapping.
- VLM SFT's default `adamw` optimizer was not a valid Transformers optimizer name; the Studio adapter maps it to `adamw_torch`.
- The offline VLM smoke's tokenizer, rotary config and token budget were incompatible with the installed Qwen3-VL processor; corrected the fixture.
- Shipped notebooks and articles disappeared in an empty workspace. Reads now fall back to bundled materials; notebook edits save into the writable workspace with revision checks.
- Study articles lacked their formatting and relative Markdown links navigated outside the app. They now use the safe lesson renderer and internal document navigation.
- Agent tools read a different run/data directory. They now use Studio's workspace.

## Explicit limits

- Unsloth is absent in the selected `.venv`; an actual Unsloth smoke stops with `ModuleNotFoundError`. Its real training path is **not verified by this audit**.
- OpenVLA, SmolVLA, standalone ACT and π0 production checkpoints were not each downloaded/trained in this audit. Native VLA success does not prove all standalone policies work.
- Full Cosmos video inference remains blocked by Hugging Face access to NVIDIA Cosmos Guardrail. Earlier tiny CUDA and real Edge denoising-forward checks are documented separately in `WORLD_FOUNDATION_MODELS.md`; they do not prove full guarded video generation.
- DIAMOND and Cosmos pretrained fine-tuning adapters are not implemented; the UI states this. Native GRU/RSSM world models are the trainable path.
- No complete Windows/macOS installer, cold Docker install, distributed training, every large checkpoint, or long training quality evaluation was performed here.
- UI unit tests include mocked API responses. Only the browser and real execution paths above count as end-to-end evidence. Individual destructive controls and every possible parameter combination were not clicked.
