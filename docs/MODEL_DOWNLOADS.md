# Downloading models inside Studio

Selecting a pretrained model starts a background download in VLA, VLM, the LLM
model presets and World Models. Custom Hugging Face IDs start when the input
loses focus; the Download / retry button is also available. Merely opening a
page does not download its default large model. World Models starts with an
empty model selection so the first explicit choice also triggers downloading.
Local directories are reused without contacting Hugging Face. Native VLA,
blueprint models and ACT from scratch have no pretrained weights to download.

The download card shows queue state, current file, completed files and bytes,
errors, cancellation and the final local snapshot path. Bytes update after each
complete file; this is not a network bandwidth meter. Cancellation takes effect
after the current file. Two background workers run at a time, with a bounded
queue. Switching pages does not cancel downloads; selecting the same source
reattaches to its existing job. A backend restart interrupts active jobs; retry
uses the Hugging Face file cache. Completed receipts survive restarts and are
rechecked against file sizes before being reported ready.

Files use the backend's standard Hugging Face cache (`HF_HOME` / `HF_HUB_CACHE`
when configured). Receipts live in `<ML workspace>/.downloads/`, excluded from
Git and Vite watching. Completed snapshots appear in the local model library;
cache snapshots cannot be deleted through the ordinary workspace-model delete
button because Hugging Face may share their blobs between snapshots.

DIAMOND downloads only the selected Atari game's checkpoint,
using the catalog's pinned revision. Cosmos downloads the same pipeline
components as the existing foundation adapter. Required external tokenizers or
Cosmos guardrails may still request their own assets when the runtime starts.
For gated repositories, grant your account access on Hugging Face and configure
`HF_TOKEN` in the backend environment before restarting Studio. Tokens are not
returned by download status endpoints. Model code is never executed by the
loader; it downloads files only.

Disk space is checked against uncached metadata sizes. A ready download means
files are present, not that GPU memory, training data, a LeRobot/OpenVLA runtime
or a model's license/access prerequisites have passed. Run the existing model
preflight before training/inference. No automatic full-model GPU loading occurs
on selection.

Validation:

```bash
python -m pytest backend/tests/test_model_downloads.py -q
npm test -- src/test/model-download.test.tsx src/test/pages.smoke.test.tsx
npm run typecheck
```

Backend tests cover deduplication, persisted receipts, missing/corrupt files,
file filtering, authentication errors, retry, cancellation and disk capacity.
Frontend tests cover progress, stale responses and actual VLA selector actions.

A real smoke check downloaded `hf-internal-testing/tiny-random-gpt2` through the
service and loaded it with `local_files_only=True` (111,968 parameters). Another
check selected DIAMOND Atari/Breakout in the built UI, downloaded its 51.8 MiB
checkpoint, loaded it on CUDA and generated the next frame on a RTX 3090 Ti.
These checks do not validate full-size VLA-policy training or every Cosmos release.
