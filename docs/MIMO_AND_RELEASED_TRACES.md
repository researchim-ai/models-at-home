# MiMo RL tasks and additional agent trajectories

Find these sources in **Environments → Agents, LLM & VLM**. Search `MiMo`, `SWE-Zero`, `SWE-Hero` or `OpenResearcher`, choose **Prepare sample**, then browse completed results in **Library & combine**.

## MiMo V2.6 RL

[XiaomiMiMo/MiMo-V2.6-RL-oss](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) is a release of agent **RL tasks and environment/verifier specifications**. It does not provide assistant completions for SFT. Studio exposes all five configurations separately:

- `code`: 2,602 software-engineering tasks at the checked revision.
- `cyber`: 1,000 vulnerability-reproduction tasks.
- `general`: 989 knowledge-work/terminal tasks.
- `webdev`: 2,093 web-development tasks with visual-grading references.
- `music`: 1,000 symbolic music tasks.

Each prepared record has `target=tasks` at the dataset level, its original source row in `task_spec`, a readable `prompt`, source prompt messages, a stable domain-qualified `task_id`, and `task_metadata`. Original `reward_model`, `extra_info`, Docker image names and serialized `instance_json` remain available. The importer neither fabricates assistant answers nor treats an empty ground truth as a response. The normal SFT handoff is absent for these task pools.

The importer reads only the selected pinned Parquet file. Downloading a sample does **not** download all `general/envs` assets, pull task images, execute embedded tests/scripts, start verifiers or perform RL. The record explicitly reports `assets_downloaded=false`, `runtime_connected=false`, and `completion_available=false`. Some tasks contain embedded file/test specifications; those are retained as data, not executed.

Use the **RL tasks · no completions** category to find these cards. Task pools can be viewed, searched, downloaded and combined with other task pools. They cannot be mixed into an LLM/VLM/preference SFT dataset. Merge identity includes the full task specification: two tasks with the same prompt but different verifiers remain distinct.

### Collect responses to tasks

From a prepared MiMo result, choose **Configure trajectory collection from these tasks**. Studio selects the installed-collector bridge and records the source task run. Configure your upstream runner/adapter once, include `{task_file}` and `{output_dir}` in its JSON argument array, and save the connection. At launch, Studio resolves `{task_file}` from that completed, owned task pool and records its source revision/provenance.

`{task_file}` is the Studio JSONL task export; each row contains the original source row in `task_spec`. An upstream adapter must consume that schema or convert it to the runner's expected input (for example, the original verl Parquet schema). This does not automatically install or run MiMo's distributed training framework. The prepared task file and the output conversations have different roles; collected assistant trajectories can subsequently be imported as LLM SFT data.

Follow [MiMo's training code](https://github.com/XiaomiMiMo/verl), [mimoagent](https://github.com/XiaomiMiMo/mimoagent), the [dataset card](https://huggingface.co/datasets/XiaomiMiMo/MiMo-V2.6-RL-oss) and its linked task images for domain-specific setup. The source card instructs Code runs to retain `anti_hack_cleanup: true`. Source container references are retained verbatim; Studio does not guess registry rewrites or claim these verifiers fit a particular GPU.

## SWE-Zero and SWE-Hero

Connected sources:

- [SWE-Zero](https://huggingface.co/datasets/nvidia/SWE-Zero-openhands-trajectories): 318,115 OpenHands trajectories declared upstream, generated with Qwen3-Coder-480B-A35B-Instruct. These are execution-free demonstrations; they must not be described as locally test-verified solutions.
- [SWE-Hero](https://huggingface.co/datasets/nvidia/SWE-Hero-openhands-trajectories): 34,269 upstream OpenHands trajectories from the execution-based collection. The released schema lacks a per-row `resolved` flag, so Studio does not invent success labels or expose a misleading resolved filter.

The converter retains repository/task/trajectory identifiers and license metadata, reads the pinned `tools.json` sidecar, and preserves the conversation's tool calls/results. The large `model_patch` column is excluded from Parquet reads. Both adapters record `per_response_verified=false`; importing a dataset does not re-run repository tests. See [the technical report](https://arxiv.org/abs/2604.01496).

## OpenResearcher

[OpenResearcher-Dataset](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Dataset) releases long-horizon GPT-OSS-120B research demonstrations. The connected card selects `seed_42/train` from the upstream 96K collection; it does not silently concatenate all 16 seed configurations.

This source uses structured content and Harmony-style channels/recipients. Studio retains developer instructions and system/tool descriptions, turns assistant `analysis` text into explicit think blocks, converts tool-directed `recipient` messages to tool-call targets, and keeps tool observations after their actions. **Answer only** removes reasoning targets/context while retaining tool actions and final assistant messages.

Chunks and seed variants with the same `qid` have one source task group. Metadata retains `qid`, `chunk_idx`, `num_chunks`, source run status and the source reference answer. The reference answer is not injected into the training prompt or substituted for the recorded response. Source `status=success` describes collection status, not answer correctness. Actual checked rows can disagree with their reference answers; the adapter records `per_response_verified=false` and does not claim automatic grading or benchmark decontamination. Referenced external files are not downloaded by a trace import. See [the paper](https://arxiv.org/abs/2603.20278).

## Verification

The live check reads two source rows per card, records the resolved Hub commit SHA, and checks conversion invariants. All five MiMo task configurations and all three new trace sources passed; no invalid rows were reported. This is a bounded download/conversion check, not a full-corpus review, training-quality measurement or live execution of MiMo environments.

MiMo samples produced 10 task records. The trace samples produced 47 SWE-Zero, 143 SWE-Hero and 286 OpenResearcher assistant examples. Counts expand because a source conversation can have many assistant turns. Long examples still need an appropriate tokenizer/context configuration in the selected trainer.

[Machine-readable live report](mimo-and-traces-validation-2026-11-27.json). General collection, browsing and merge instructions are in [Data workflows](DATA_WORKFLOWS.md).


Regression checks: **405 backend tests passed**, **126 frontend tests passed**, one existing optional installer smoke skipped; types and production build passed. A real Studio preparation job downloaded two MiMo Code tasks with zero invalid rows, recorded the source SHA and offered trajectory-collection setup instead of SFT. [Check summary](mimo-source-checks-2026-11-27.json).

![MiMo RL task pools in the Studio catalog](screenshots/mimo-rl-catalog.jpg)

![MiMo tasks prepared without a misleading SFT handoff](screenshots/mimo-rl-prepared.jpg)
