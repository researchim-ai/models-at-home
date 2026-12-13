# Training a terminal agent

Open **Environments → Agents, LLM & VLM** and choose the **Terminal · commands and
trajectories** category. Download a small training sample, inspect the actions and
feedback in the dataset library, combine compatible sources, and use the LLM SFT
handoff. Importing a trajectory never executes its shell commands.

## Dedicated training sources

- [NVIDIA Nemotron-Terminal-Corpus](https://huggingface.co/datasets/nvidia/Nemotron-Terminal-Corpus):
  four separate `train` presets: `skill_based_easy`, `skill_based_medium`,
  `skill_based_mixed`, and `dataset_adapters`. These contain command batches and
  terminal output across multiple turns. Teacher, task, agent and attempt
  metadata are retained. Start with a skill-based preset.
- [OpenThoughts-Agent-v1-SFT](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-SFT):
  official terminal-agent demonstrations, imported from the published train
  Parquet. Source teacher metadata is retained per trajectory.
- [Nemotron-RL-Agentic-Terminal-Pivot-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1):
  context plus an expected next terminal action. The SFT converter trains only
  that next action; previous assistant turns remain context. Upstream uses these
  records with NeMo Gym `terminus_judge`, but importing them into Studio does not
  connect the live judge or create online GRPO rewards.

The four Corpus presets plus SFT and Pivot give six catalog entries. Records are
pinned to the downloaded revision. Attempts/decision points for the same source
task stay together in train/validation. Portable SFT stores terminal actions as
text, preserving their JSON structure and command strings; it does not install a
terminal execution harness into the resulting model.

Adjacent sources already in the coding/agent catalog include SWE-Zero/Hero,
Open-SWE, SWE-rebench, SWE-Gym, SWE-smith and CodeActInstruct. These are useful for
software-agent behavior but do not replace broad terminal skills such as file
operations, dependencies and data processing. MiMo `general` supplies task
specifications rather than finished terminal demonstrations.

## Live environments: what is actually connected

**Harbor** is the local container-task route. The Studio card offers an installed
collector command and an external compatible OpenEnv wrapper. Prepare task assets,
container runtime and model configuration upstream. Studio imports supported ATIF
v1 job folders and manages the configured collector process. The existing bridge
is not an automatic installer for arbitrary Harbor task packs.

**Terminus** needs an explicit qualification. The official
[OpenEnv Terminus Space](https://huggingface.co/spaces/openenv/terminus_env) checked
on 2026-11-27 is paused, pins OpenEnv 0.15.0 and uses E2B sandboxes. It requires
`E2B_API_KEY` on an independently deployed server. It was incorrectly present in
the managed, keyless Docker list; that option has been removed and old requests
now return a concrete setup error. There is a separate external-connection card.
Check protocol/schema compatibility against the installed Studio client before
collecting. This external service has not been live-tested here, and its remote
sandbox lifecycle is not certified by a successful local dependency check.

For fresh local rollouts, use prepared Harbor training tasks and an installed
collector. For initial SFT, the five smaller dataset presets above work without
running any terminal environment.

[Terminal-Bench](https://www.tbench.ai/) is an evaluation benchmark. Its official
site explicitly excludes benchmark tasks from training corpora. Studio's new
terminal category selects published training releases; Terminal-Bench itself is
not added as a supervised training source. Inspect provenance when mixing other
sources; semantic overlap is not automatically detected.

## Download size and verification

Selecting one source row does not guarantee a tiny transfer. Parquet requires
reading column chunks, and the checked `dataset_adapters` release has very large
first row groups: code ~855 MB, math ~3.04 GB, SWE ~1.16 GB compressed. Schema
inspection succeeded for all three files. A payload download was stopped rather
than fetching hundreds of megabytes just to validate one row; this preset has
schema-only live validation. Its card displays the large-block warning.

Real source records were downloaded and converted from `skill_based_easy`,
`skill_based_medium`, `skill_based_mixed`, OpenThoughts-Agent SFT and Terminal
Pivot. Those five records produced 21 assistant targets with no invalid rows.
This checks acquisition and conversion, not task correctness or model learning.
No dataset commands were executed and no per-action verification score was
invented. See `terminal-data-validation-2026-11-27.json` for revision hashes and
which sources received live sample versus schema-only checks.

Backend checks cover action/feedback preservation, stable task grouping,
next-action-only Pivot targets, invalid-record rejection and Terminus capability
validation. UI checks cover selecting the terminal category and handing the
selected training preset to preparation.
