# Environments and training data

[Live training environments](TRAINING_ENVIRONMENTS.md): GEM, Harbor training packs, AgentEvolver, and separate WorkArena/AgentDojo evaluation profiles.

[RL datasets and generation](RL_DATASETS.md) covers the 49 task presets, built-in model candidates/answer checks, visual pools and the external-verifier collection path.

[Terminal agents](TERMINAL_AGENTS.md): dedicated training trajectories, local Harbor collections and the external E2B requirements of current Terminus.

[Research environments](RESEARCH_ENVIRONMENTS.md) covers AppWorld, Agent-World, EnvScaler, WebArena-Infinity, OSWorld, AndroidWorld and installed TheAgentCompany/BIRD collectors, with setup requirements and validation limits.

[MiMo RL tasks, SWE-Zero/Hero and OpenResearcher](MIMO_AND_RELEASED_TRACES.md) explains their schemas, intended uses and live checks.

For the current generate → inspect → combine workflow, see [Data workflows](DATA_WORKFLOWS.md).

Open **Environments** in the Workbench sidebar. The default tab is **Agents, LLM & VLM**. The separate **Generate in environments** tab exposes live generators and their runtime status. The data tab is a workspace for training sources, procedural task generation and trajectory preparation. Numeric-action simulators live in a separate **Simulators · VLA / World** tab.

## Agent, coding and visual sources

The built-in catalog downloads bounded streaming samples and converts them into local training files:

- [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk): instruction/chat SFT for small LLMs.
- [OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct): coding instructions and solutions. Uses the upstream `train` subset.
- [SWE-Gym OpenHands SFT trajectories](https://huggingface.co/datasets/SWE-Gym/OpenHands-SFT-Trajectories): the official `train.success.oss` split of successful software-engineering trajectories.
- [Hermes function calling](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1): function schemas and conversations from `func_calling_singleturn`.
- [OpenR1 Math](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k): problems and solutions for reasoning SFT.
- [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA): chart images, questions and answers, exported for VLM SFT.
- [UltraFeedback](https://huggingface.co/datasets/HuggingFaceH4/ultrafeedback_binarized): chosen/rejected pairs retained as preference data. This export has no automatic preference-training button.

Choose a category or search by name, select **Prepare sample**, set the number of source rows, then start preparation. Defaults use 100 source rows, with a maximum of 50,000. A multi-turn source trajectory can produce multiple assistant-target examples, so exported example counts can exceed source-row counts. Streaming may fetch Parquet metadata/row groups larger than the requested sample. Dataset licenses and source links appear on each card; mixtures may inherit multiple upstream licenses.

Jobs run in supervised subprocesses and have a stop button. Completed jobs retain counts, rejected-row diagnostics, a short preview, train/validation paths and a manifest. Hugging Face jobs resolve and record a commit SHA before streaming, so the exact upstream revision is visible.

### Export semantics

LLM SFT rows have `messages`, plus `prompt` and `response`. Tool schemas, calls and results are rendered explicitly into the text context. This portable representation works with the current text trainers; it is not a model-specific native tool-call tokenizer or an online environment rollout. Imported code and tool calls are data and are never executed by preparation.

One source trajectory stays within a single split. Matching task/episode identifiers are grouped when present; otherwise the initial prompt/context is the group key. VLM questions about the same resized RGB image are grouped by pixel content. A seed-controlled hash assigns groups to train/validation; exact converted duplicates are removed. This does not detect semantic or near-duplicate leakage. Tiny samples can have no validation group; no empty validation path is passed off as useful evaluation data. A sample with no train examples asks the user to increase the sample or set validation fraction to zero.

VLM images are saved locally as PNG, downscaled to at most 1024×1024 while preserving aspect ratio. Oversized or invalid images and unsupported rows are rejected with diagnostics. The default export budget is 512 MiB, configurable up to 2048 MiB; disk space is checked against that budget. Validation JSONL is saved separately. **Use for LLM SFT / VLM SFT passes the train path and selects the matching SFT page; it does not automatically wire the separate validation file into those trainers.** Configure evaluation in the destination trainer. No training starts automatically.

## Generate verifiable tasks

- **Arithmetic**: seeded integer-addition questions with computed exact answers, without network/model dependencies.
- **Tool-call tasks**: seeded calculator calls, JSON tool schemas and verified numeric results. These are teaching examples, not a general coding/agent benchmark.
- **Reasoning Gym**: fourteen procedural tasks covering arithmetic, strings, sorting, ciphers, number bases, counting and relational reasoning via the real upstream `create_dataset` API. Every generated reference answer is checked with `score_answer` before export. The installed package version and seed are recorded. Reference answers alone are SFT targets; this page does not create reasoning traces or connect the scorer to online GRPO automatically.

Optional providers install into the backend Python:

```bash
.venv/bin/python -m pip install -r requirements-environments.txt
```

On Windows use `.venv\Scripts\python.exe`. The file pins `reasoning-gym==0.1.23` and includes Gymnasium classic-control extras. The normal catalog, JSONL importer and built-in generators need no extra provider packages.

[Reasoning Gym upstream API](https://github.com/open-thought/reasoning-gym) describes its task creation and verifier interface.

## Import external agent trajectories

Select **Import JSONL / trajectories**, provide a local file, choose LLM or VLM, and map fields. Dot paths and numeric array indexes are supported, for example `response.output.0.content.0.text`. A mapped messages array is used first; otherwise prompt/response fields are used. Conversations support standard roles plus `human`/`gpt` and tool/function messages. For VLM imports, the mapped image field must point to a local image; relative paths resolve against the source JSONL.

The page links to [NeMo Gym](https://docs.nvidia.com/nemo/gym/get-started/quickstart/), [BrowserGym](https://github.com/ServiceNow/BrowserGym), [SWE-Gym](https://github.com/SWE-Gym/SWE-Gym), and [AgentGym-RL](https://github.com/WooooDyy/AgentGym-RL), with buttons opening the importer. **Their native runners are not embedded or automatically installed.** Export their trajectories to a supported JSONL schema and map the fields. Merely selecting a framework does not claim a working live server connection, verifier or online RL integration.

## Simulators and action datasets

The second tab provides a CPU Grid environment with random/shortest-path actions, installed Gymnasium environments, and an external numeric-action HTTP adapter. Gymnasium uses its [reset/step/render/close API](https://gymnasium.farama.org/api/env/). CartPole and Pendulum were tested with actual RGB rendering and discrete/continuous actions.

Collections retain `T+1` frames for `T` actions, states, rewards, and distinct terminated/truncated flags. The collector caps a run at 10,000 transitions, checks disk space, validates finite values/dimensions/bounds, and marks time-limit/stop boundaries. Splits contain separate episodes. Outputs include World Models episode JSONL and VLA observation→one-action JSONL. The corresponding training buttons fill paths, action/state dimensions, frame size and a one-step horizon/window; the normal training preflight remains required. Random actions are exploration data rather than expert demonstrations.

External numeric-action HTTP adapters implement `POST /reset`, `/step` and `/close`. A working reference server is included:

```bash
.venv/bin/python scripts/environment-http-demo.py --port 9001
```

Enter `http://127.0.0.1:9001` on the simulation tab. Reset returns `session_id`, `action_space` (`discrete` with `n`, or `continuous` with finite `low/high`) and `observation` (`image_base64`, `state`, optional `expert_action`). Step accepts `session_id`/`action`, returns observation/reward/terminated/truncated. Close accepts session_id. The demo binds locally and expires sessions after five minutes. Authentication is not implemented in this reference adapter. Stop attempts cleanup; a forced process termination cannot guarantee remote session closure, so external servers should expire orphaned sessions.

## Verification

Run the focused tests with:

```bash
.venv/bin/python -m pytest backend/tests/test_environments.py backend/tests/test_agent_data.py -q
npm test
npm run typecheck
```

These cover real local HTTP collection, Grid, installed CartPole/Pendulum, simulator export→actual short VLA/world-model training, native LLM/VLM dataset loading, all catalog schema converters, split grouping, cancellation, and API workers. UI tests cover the default agent tab, filtering, generation/import, LLM/VLM handoff and preference-mode restrictions.

For a small live test of all public sources:

```bash
.venv/bin/python scripts/validate-agent-data.py --output /tmp/agent-data-validation.json
```

Reasoning Gym 0.1.25 was tested in an isolated temporary dependency directory, including reference scoring and export for the initially offered three tasks. This did not modify the user's ML environment.

Live public-source results, including resolved upstream SHAs: [agent-data-live-validation-2026-11-26.json](agent-data-live-validation-2026-11-26.json). Procedural-provider results: [reasoning-gym-validation-2026-11-26.json](reasoning-gym-validation-2026-11-26.json).

![Agent/coding/tool/reasoning/VLM source catalog in the studio](screenshots/environments.jpg)


## Generate in environments: connected providers

Open **Environments → Generate in environments**. Cards show task counts, upstream GitHub links, installed versions and import errors for the selected runtime. **Check runtime** refreshes provider detection after dependencies change. Sources were researched against the upstream projects and papers; these adapters actually invoke the libraries rather than merely importing previously saved trajectories.

### Reasoning Core 0.5.0

[Reasoning Core](https://github.com/sileod/reasoning-core) ([paper, 2026](https://arxiv.org/abs/2608.05148)) is connected through its `get_task`, `generate_example` and `score_answer` APIs. Available tasks are `arithmetics`, `graph_pathfinding`, `code_analysis`, `string_transduction`, `set_expression` and `table_qa`, at difficulty levels 0, 1 and 2. Every reference answer is checked before export; its score and generator metadata remain in JSONL. Generated references are canonical answer targets, not guaranteed reasoning traces.

The adapter seeds Python, NumPy, Faker and grammar generation. Upstream gramforge calls default to `seed=None`, which resets RNG from system entropy; the isolated worker supplies explicit seeds through the grammar API and restores patched aliases after generation. Provider versions, task, level, seed and generation date are retained. Table generators use relative calendar dates, so a seed alone does not promise identical output across dates or dependency versions. Job workers also set PYTHONHASHSEED. Library execution happens in a separate process, not a security sandbox.

### TextArena 0.7.4

[TextArena](https://github.com/TextArena/TextArena) ([paper](https://arxiv.org/abs/2504.11442)) is connected as a live two-player environment for `TicTacToe-v0`, `Nim-v0` and `ConnectFour-v0`. It calls upstream reset/get_observation/step/close and saves per-player observations/actions with actual final rewards and termination/truncation metadata.

Choose the visible-legal-move **TicTacToe teaching baseline** for a run without a model endpoint. It is deliberately not labelled expert play. For all three games, **Model policy** calls an OpenAI-compatible chat-completions server: enter a base URL such as `http://127.0.0.1:8080/v1` and the model name served there. Both players use that policy. If authentication is needed, the worker reads MAH_ENV_POLICY_TOKEN from its environment; it is not saved in the job config. The policy receives only its visible observation. The collector does not load or train model weights and does not start an inference server.

Each request has a 30-second timeout, a token cap and a bounded response. Truncated completions are rejected before submitting an incomplete action. Jobs are capped at 1,000 total turns (`episodes × turn_limit`). Both random baseline play and a model can make mistakes; outcomes are not assumed to be correct. **Winners only** exports SFT targets for players whose game completed with reward ≥ 1. All players and outcomes, including losses and cut-off episodes, remain in `rollouts.jsonl`. If nothing passes the filter, the job reports that no compatible samples were produced; increase episodes/turn limits or retain all outcomes for inspection. Both players from one episode share a split group. Exact game states can recur across episodes; this is not a benchmark decontamination guarantee.

Raw trajectory and prepared SFT paths appear in the result card. Winners-only filtering is not online RL: model weights do not update while collecting episodes. SFT export uses the existing LLM training handoff. NeMo Gym multi-server setup remains upstream; BrowserGym can use the managed OpenEnv image or an upstream wrapper. Installed-collector presets can supervise configured upstream exporters.

### Shared Studio Python

All procedural providers use the backend Python. `requirements-environments.txt` is an alias of the unified profile; Reasoning Gym 0.1.23 is shared with GEM. No `.venv-environments` is created. `MAH_ENVIRONMENTS_PYTHON` remains an explicit advanced override. Workers hide CUDA because policy inference uses the configured model endpoint. See [the runtime guide](TRAINING_DEPENDENCIES.md).


### Provider verification

Run the complete live smoke with a Python containing the optional packages:

```bash
.venv/bin/python scripts/validate-environment-providers.py --output /tmp/provider-validation.json
```

The check generates and reference-scores three examples from each of the 14 Reasoning Gym tasks and nine Reasoning Core tasks, checks repeated output, and collects actual TextArena episodes. Its model-policy test uses a scripted local HTTP completion server, not a real neural model or a paid API. Nim/ConnectFour tests retain unsuccessful outcomes intentionally; they verify recording and export, not expert performance. Difficulty levels 1 and 2 were separately checked for the six original Core tasks, with the three new tasks checked separately. Interactive policy quality and live-model performance require your model-specific evaluation. These checks ran on Linux; they do not certify every optional provider on Windows/macOS.


Live provider results: [24 provider scenarios](environment-providers-validation-2026-11-27.json), [12 additional difficulty checks](reasoning-core-levels-validation-2026-11-27.json).

![Connected generation providers in the Studio](screenshots/generation-environments.jpg)

![Actual TextArena collection with completed status and raw trajectory export](screenshots/textarena-generated.jpg)


## Public reasoning and large-model agent traces

The catalog now includes these additional train sources, with teacher/provenance and source-scale labels:

- [OpenThoughts3-1.2M](https://huggingface.co/datasets/open-thoughts/OpenThoughts3-1.2M): 1.2M conversations annotated with QwQ-32B, spanning mathematics, coding and science. Uses `conversations` with human/gpt roles. See the [OpenThoughts paper](https://arxiv.org/abs/2506.04178).
- [OpenCodeReasoning](https://huggingface.co/datasets/nvidia/OpenCodeReasoning): long coding reasoning responses. The connected `split_0` config uses its `split_0` training split; code solutions and reasoning are distinct source fields. See [the paper](https://arxiv.org/abs/2504.01943).
- [Nebius SWE-rebench OpenHands trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories): source trajectories generated with Qwen3-Coder-480B-A35B-Instruct. The resolved filter accepts the upstream integer `resolved=1`; no local test execution is implied. Tool calls/results and task/trajectory identifiers remain in the export.
- [Nemotron SFT Agentic v4](https://huggingface.co/datasets/nvidia/Nemotron-SFT-Agentic-v4): separate `tool_calling` and `knowledge_agent` cards. The source card attributes generation to Qwen3.5-397B-A17B and GLM-5.2. Its `reasoning_content`, tool calls and tool results are preserved. The knowledge split contains exported interactions, not a runnable document backend. See upstream OpenMDW-1.1 terms.
- [SYNTHETIC-2](https://huggingface.co/datasets/PrimeIntellect/SYNTHETIC-2): multiple response columns from Qwen3 and DeepSeek-R1-family models. Each exported response records its source model, source model-average reward and `per_response_verified=false`. The optional minimum reward is applied to that model/task average, not a fabricated individual score. All responses to a problem share its split group. Bulky `verification_info` is excluded from the Parquet projection; downloaded tests/tools are never executed.
- [DeepCoder Preview](https://huggingface.co/datasets/agentica-org/DeepCoder-Preview-Dataset): the `primeintellect/train` problems and solution lists. This is labelled training solutions, **not** assumed to contain reasoning traces. The benchmark/test subsets are not used.

Large-model teacher weights are not needed to import their released data. Card sizes describe upstream sources, not a promise that the entire corpus is downloaded by a sample job. Counts and model attributions come from the linked source cards/Hub metadata and may differ by revision; each job records its resolved SHA. These are public, released annotations, not private model traces or independent proofs of correctness.

### Reasoning export policy

**Preserve reasoning + answer** retains existing think blocks. Separate assistant `reasoning_content`/`reasoning` is placed in an explicit `<think>...</think>` block, followed by final content and any tool-call JSON. JSON-encoded message objects are decoded before conversion. Reasoning remains in prior assistant context for later targets in the same trajectory.

**Answer only** removes separate reasoning fields and a leading, closed `<think>...</think>` block. It keeps tool calls, results and final answers. It does not guess boundaries in unmarked prose or delete arbitrary think-like text inside code. Changing this option does not execute or re-verify imported answers. Preference-pair exports retain their original chosen/rejected structures.

Preview strings are shortened for display; stored assistant targets are preserved, subject to the explicit 2 MB/example limit. Long traces can greatly exceed a small model's context. Configure tokenizer/context length in the chosen trainer; a successful import is not a GPU-fit or training-quality guarantee.

### Larger bounded samples and reproducibility

Jobs accept up to 50,000 source rows and an export budget from 16 to 2048 MiB. `source_offset` skips source records before the requested sample; it is not an offset in the expanded assistant-turn output. Supply a 40-character `source_revision` commit SHA to repeat a slice from the same revision. A skip may still read preceding row groups; it is not guaranteed random access. Group hashing keeps repeated task/problem identifiers together within a job, including multi-model responses. Separate jobs with different seeds, task IDs or source versions can still overlap; review combined training/evaluation corpora independently.

Pinned Parquet file manifests use only the selected source split. The reader explicitly iterates bounded batches with `use_threads=False` and closes both iterators and files after a partial sample. This avoids an observed PyArrow 23 background-scanner shutdown crash. Nemotron's new JSON feature schema is read directly as bounded, pinned JSONL, avoiding a datasets-version-specific decoder error without replacing the application's ML dependencies.

### Additional procedural code/planning tasks

Reasoning Core now also offers `planning`, `dynamic_programming` and `finite_automaton_execution`, bringing its connected task count to nine. Levels 0, 1 and 2 are exposed and reference-scored. `code_runnability` was investigated but is not offered because the checked upstream version did not meet the repeatability test. SQL `table_qa` currently samples **scalar** questions only: unordered CSV results could change row order between equivalent runs, and the adapter does not rewrite gold answers to hide that ambiguity.


### Checked samples (27 November 2026)

[Seven live source imports](trace-sources-validation-2026-11-27.json) passed using pinned upstream revisions and two source rows each. One SYNTHETIC-2 target retained 117,435 characters; UI previews remain shortened. This checks download/conversion and preservation on samples, not full-corpus correctness or model training quality. The bounded OpenThoughts import also exited normally after the Parquet reader fix.

[27 provider scenarios](expanded-environments-validation-2026-11-27.json) and [six additional difficulty checks](additional-core-levels-validation-2026-11-27.json) passed. Backend regression tests: 383 passed; frontend: 119 passed, one optional installer smoke skipped. TypeScript checks and production build passed. A real preparation job launched from the Studio converted two Nemotron tool-calling records into six training examples, with zero invalid records and a recorded source revision.

![Reasoning and agent trace catalog](screenshots/trace-catalog.jpg)

![Completed Nemotron trace preparation in the Studio](screenshots/trace-export.jpg)


## More coding and cross-domain agent demonstrations

The next set adds seven downloadable source cards:

- [Open-SWE-Traces](https://huggingface.co/datasets/nvidia/Open-SWE-Traces), `v2.0/openhands`: recent Qwen3.8-Flash-Next trajectories. Only the selected harness/version is read. Teacher settings, repository identity/license, task ID and source `resolved` flag are retained. Other harnesses and older releases are not silently mixed into this card.
- [SWE-smith trajectories](https://huggingface.co/datasets/SWE-bench/SWE-smith-trajectories), `default/tool`: SWE-agent demonstrations generated with Claude 3.7 Sonnet. See [SWE-smith](https://arxiv.org/abs/2504.21798). The JSON-string `messages` field is decoded, source model attribution is retained, and the potentially enormous `patch` column is excluded from the Parquet projection.
- [R2E-Gym SFT trajectories](https://huggingface.co/datasets/R2E-Gym/R2EGym-SFT-Trajectories), `default/train`: 3,231 released multi-turn coding demonstrations at the checked revision. The Hub card does not declare a dataset license; check the upstream terms before reuse.
- [ADP collection](https://huggingface.co/datasets/neulab/agent-data-collection): four separate cards for AgentInstruct WebShop, ALFWorld, database/SQL, and CodeActInstruct. These use the explicit `full_sft/full_sft_openhands.jsonl` file in each subset, not a mixture of raw/std/SFT schemas. See [Agent Data Protocol](https://arxiv.org/abs/2510.24702). Each subset's included README/LICENSE identifies its source and Apache-2.0 terms.

ADP conversion preserves its separate `system` instruction and trajectory ID, as well as intermediate failures and observations. These are text conversations, not materialized browser screenshots or freshly executed simulator episodes. The adapter records the ADP conversion instead of inventing an individual teacher or success score. Repeated ADP trajectory IDs stay in one split within a job.

Open-SWE and SWE-smith expose the same **Only source trajectories marked resolved=1** filter as Nebius. Disabling it retains unsuccessful/unscored source runs and their flags. A source success label does not imply local execution or a fresh verification of a patch. Existing teacher/system text is imported as dataset content, not executed.

[Live import report](additional-trace-sources-validation-2026-11-27.json): two records per new source, seven imports passed with zero invalid records and recorded commit SHAs. Conversion checks confirmed assistant targets, ADP system context and source success metadata where available. These are small download/conversion checks, not full-corpus validation or training-quality measurements.

### Further environment projects

The external-environment list now also links to [OpenEnv](https://github.com/openenv/OpenEnv), [Verifiers / Environments Hub](https://github.com/PrimeIntellect-ai/verifiers), [Harbor](https://github.com/harbor-framework/harbor), [τ²-bench](https://github.com/sierra-research/tau2-bench), and [R2E-Gym](https://github.com/R2E-Gym/R2E-Gym). Their status labels explicitly distinguish downloadable demonstrations from externally run environments. OpenEnv now has a managed connector and selected official Docker profiles. The other projects can use installed-collector presets, compatible upstream OpenEnv wrappers, or direct trace import; upstream task/runtime configuration is still required. See [Data workflows](DATA_WORKFLOWS.md).

Use the existing JSONL importer after converting selected external rollouts to `messages`, `conversations`, or prompt/response rows. Harbor ATIF v1 folders now import directly. Native Verifiers trace graphs require upstream SFT export, and arbitrary OpenEnv event dumps are not parsed automatically; the Studio OpenEnv collector writes compatible records. Preserve tools, observations and outcomes in that conversion. Keep benchmark evaluation tasks separate from training data; τ²-bench is listed for environment research, not as a default SFT corpus.


Regression checks after this extension: **386 backend tests passed**, **120 frontend tests passed**, one optional installer smoke skipped. TypeScript checks and production build passed. The Studio catalog and Open-SWE success filter were also checked in the browser.

![Additional agent trace sources in the Studio](screenshots/additional-trace-sources.jpg)
