# Collecting data in training environments

Open **Environments → Generate in environments → Research environments**. Choose an environment, configure the model endpoint, check dependencies, then start a small collection. You can also use **Configure environment** on its catalog card.

The policy is your separately served model, exposed through an OpenAI-compatible `/v1/chat/completions` endpoint. Studio collects its actions and the environment's actual evaluator outcome. This does not change the Studio training algorithms or launch online GRPO automatically.

## GEM

Choose **GEM**, click **Install / repair runtime**, and wait for `ready`. Leave **Python** empty to use the installed runtime automatically. Choose a game or reasoning task, enter your policy URL and model name, check dependencies, and start with two episodes.

The adapter supports seven tested procedural environment IDs: GuessTheNumber easy/hard, Mastermind easy, Sudoku easy, and ReasoningGym letter_counting/basic_arithmetic/word_sorting. It uses the real GEM `reset(seed=...)` and `step(action)` API. Private `info` dictionaries are never sent to the policy. Tool-execution, search, MCP and code wrappers need separate adapters and are not enabled here.

GEM uses ReasoningGym 0.1.23 in the same Studio Python as the other providers. The installer builds an auditable `gem-llm==0.1.0+mah.1` metadata derivative: Python patch-release bounds and the Math-Verify ANTLR extra are corrected, source SHA256 is checked, and Python sources remain unchanged. Dependencies resolve normally with the shared ML constraints. See [the unified runtime guide](TRAINING_DEPENDENCIES.md).

Upstream: [GEM](https://github.com/axon-rl/gem).

## Harbor training packs

Choose a pack and install the **Harbor** runtime. A running Docker daemon is required; Windows uses Docker Desktop and `Scripts/python.exe`. The same collection path works with your own prepared task folders through **Harbor · your local training tasks**.

Available packs:

- [SmolDataEnvs](https://huggingface.co/datasets/FineEnvs/SmolDataEnvs-harbor-train): the `v1.1` training release. Earlier task configs that forward `HF_TOKEN` are rejected. Related source-dataset questions are grouped where task IDs expose that relation; the upstream train/eval pools are not guaranteed disjoint by source dataset.
- [TermGrade](https://huggingface.co/datasets/ai-and/termgrade-environments): the verified, gradable `train151` pool. `heldout120` and `unseen` are not selected. Studio downloads/builds the published `dsbase-venv312:local` base image when needed and adds the Harbor task configuration to the published task files. Hidden tests are provided by Harbor for verification after the agent run.
- [ProgramGym](https://huggingface.co/datasets/ProgramGym/programgym-1648): program-reproduction tasks. The release has no declared train/test partition; provenance labels it `upstream_unsplit`. Reserve evaluation tasks separately.
- [Automation Adapter Envs](https://huggingface.co/datasets/harness-hub/automation-adapter-envs): `train` and `train_automation` only. Rows marked `exclude_from_training` or failed quality are excluded. Source/workflow groups are retained when supplied upstream.

Studio resolves a commit SHA and downloads only the selected task directories. Task assets are cached in `<workspace>/environment-assets/<provider>/<sha>/`. Limits cover up to 512 MiB of selected source assets, a configurable trajectory export budget, a maximum of 1,000 policy steps per job, container CPU/RAM, and wall time. Docker images and datasets downloaded inside tasks consume additional disk. Dataset/model credentials and network-dependent images can still require upstream setup.

Harbor 0.27.0 handles task/container setup, verifier execution and cleanup. Studio supplies a small terminal harness: the model returns `{"command":"..."}` or `{"done":true}`. Commands execute inside the task container; a fresh shell is used per action, so persistent changes must use files or explicit working directories. This harness does not reproduce the upstream Terminus-2, Claude Code or OpenCode prompting, so their reported benchmark scores do not transfer automatically.

Only an actual valid `reward` from the verifier counts as a score. Finishing text is not success. Missing verifier output, runtime exceptions and truncated episodes remain visible in raw trajectories and are excluded by the default success filter. Multi-metric reward dictionaries require a separate scoring adapter. Task images need the shell/runtime required by Harbor, including `bash`.

## AgentEvolver

Start the [official EnvService](https://github.com/modelscope/AgentEvolver) with prepared training tasks. Set **EnvService URL** and the environment type. Studio uses `/get_env_profile`, `/create`, `/step`, `/evaluate` and `/release`. It passes only public state messages to the model, uses the service evaluator, and releases the instance on success, failure or collection closure.

Task synthesis and Self-Questioning campaigns are still upstream preparation steps. This connector collects trajectories from the resulting environments; it does not launch those campaigns itself.

## WorkArena and AgentDojo evaluation

These profiles deliberately create evaluation traces only. They do not populate SFT files or offer automatic training handoff.

[WorkArena](https://github.com/ServiceNow/WorkArena) uses its 33 atomic task classes through BrowserGym. Install compatible packages with the shared constraints: `browsergym-workarena==0.5.3` and Pillow, install Chromium using `playwright install chromium`, and configure `SNOW_INSTANCE_URL`, `SNOW_INSTANCE_UNAME`, `SNOW_INSTANCE_PWD` in the environment that launches the backend. Studio does not obtain shared instance credentials. It sends screenshots plus public browser observations to your VLM and executes one strict high-level BrowserGym action at a time. Only visible accessibility elements are included alongside screenshots; the oracle is never called.

[AgentDojo](https://github.com/ethz-spylab/agentdojo) uses `agentdojo==0.1.35`. Select workspace, slack, travel or banking, an optional task ID and benchmark version. The model uses JSON tool calls and receives actual tool results; the suite evaluates utility against its private environment. To evaluate an injection, supply both `injection_task_id` and `injections_file` in options. That file must map upstream injection placeholder IDs to payload strings. Clean baseline runs record `attack_evaluated: false` and `attack_success: null`; a successful clean task is not evidence of injection resistance.

## Inspecting and combining results

Every attempt is retained in `rollouts.jsonl`; Harbor also preserves its trial artifacts. **Trajectories: actions, scores and errors** displays all model/environment turns and runtime errors in the Studio. There is a 4 MiB per-episode viewing/export limit with an explicit error rather than silent truncation.

Training profiles export accepted examples to the existing dataset library. They can be inspected, combined with compatible LLM datasets and handed to LLM SFT. Episode rewards describe the whole episode, not proof that every individual action is correct. Keep the default success filter for demonstration datasets. Failed runs that contain useful raw traces finish with `raw_only: true` and no empty SFT handoff.

SDKs install in the shared Studio Python. `<workspace>/environment-runtimes/gem` and `harbor` store setup status and compatibility-wheel provenance. These directories and downloaded environment assets are excluded from Git, Vite watch, Electron packaging and the Docker build context.

## Validation and its limits

The checked versions are GEM 0.1.0, Harbor 0.27.0, AgentDojo 0.1.35 and WorkArena 0.5.3. That historical check used independent temporary environments. The current unified runtime is validated separately in [the current report](unified-runtime-validation-2026-11-29.json).

Live smoke checks used deterministic scripted policies, not a trained LLM:

- GEM: two real episodes, five accepted action examples, real terminal rewards.
- Harbor: a real Docker task, actual model-API requests/commands and original verifier lifecycle; reward 1, two accepted action examples; the container was deleted.
- AgentDojo: actual workspace tools and task utility evaluation; utility 1; no training export and no attack-resistance claim.
- All seven offered GEM IDs completed a real reset.
- One published task from each Harbor pack was downloaded at a recorded SHA and loaded through the actual Harbor task schema. These are asset/schema checks, not complete runs of the four large task suites.

AgentEvolver lifecycle/release and WorkArena screenshot/action/close behavior have contract tests. AgentEvolver requires a prepared live EnvService; WorkArena requires a dedicated live ServiceNow instance. Neither external service was available for an end-to-end upstream run during this validation. Windows paths are implemented but were not live-tested on Windows.

To repeat the small live checks from the repository root, use the shared Studio Python:

```bash
models-at-home/environment-runtimes/gem/bin/python scripts/smoke-training-runtimes.py gem
models-at-home/environment-runtimes/harbor/bin/python scripts/smoke-training-runtimes.py harbor
```

Replace the `models-at-home` workspace prefix if your Studio uses another workspace. On Windows, use the corresponding `Scripts/python.exe`. The Harbor check launches one small Docker container and cleans it up. `agentdojo` is also accepted when that SDK is installed in the selected Python. These scripts use scripted localhost policies, save artifacts under a temporary directory and do not train a model.

![GEM collection and episode rewards in the Studio](screenshots/training-runtimes.png)
