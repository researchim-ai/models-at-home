# Research environments in Studio

Open **Environments → Generate in environments → Research environments**. The same
profiles appear under **External agent environments → Configure environment**.

Studio can collect direct SDK trajectories from **AppWorld, EnvScaler,
WebArena-Infinity, OSWorld and AndroidWorld**, run **Agent-World reference-task
synthesis**, and manage an installed **TheAgentCompany or BIRD-Interact collector**.
The last two still need an upstream runner that exports the contract below. A
catalog entry or successful dependency check does not mean the external services
have been deployed or that a real task has passed.

## Collect, inspect, combine and train

1. Prepare the upstream SDK, task assets and services in their own environment.
   They are deliberately separate from the Python used for model training.
2. Choose a profile. Set **Isolated environment Python** to its executable:
   `/path/to/venv/bin/python` on Linux, or `C:\path\venv\Scripts\python.exe` on
   Windows when that upstream project supports Windows. Empty uses
   `MAH_ENVIRONMENTS_PYTHON`, then the backend Python. This field does not install
   upstream projects or operating-system services automatically.
3. Select the upstream repository and edit its JSON options. Use absolute paths
   for VM, task and dataset files. Do not put tokens into options or argv.
4. Run **Check environment dependencies**. Studio checks actual SDK imports and
   profile-specific paths in the selected Python and shows available RAM/disk.
   The backend repeats this check at launch. An installed SDK is not proof that
   its VM, emulator, evaluator or policy endpoint works.
5. For SDK rollouts and Agent-World synthesis, choose a running OpenAI-compatible
   policy endpoint, including `/v1`, and its model ID. The endpoint must accept
   `image_url` input for visual profiles. SDK-policy authentication uses the
   backend environment variable `MAH_ENV_POLICY_TOKEN`; it is not exported.
6. Start with a few episodes and validation fraction `0` (the profile default).
   Budget episodes × steps to at most 1,000. Set the token, time and export-byte
   limits. Runtime is checked between SDK operations; one policy request has a
   60-second timeout and upstream operations may have their own timeouts.
7. Inspect status, logs, raw rollouts and prepared examples. Save a named
   connection to reuse the full configuration.
8. In **Dataset library**, inspect individual actions/screenshots and evaluator
   metadata, select compatible LLM or VLM datasets and combine them. Use the
   existing **Use for LLM SFT / Use for VLM SFT** handoff to open the trainer.

Model inference runs at the configured policy server, not inside the collection
worker. Its GPU memory is separate from environment CPU/RAM/disk. These checks do
not estimate training time or certify that a policy fits an RTX 3090. An
exported offline SFT dataset is also not an online GRPO training environment.

## Profiles and preparation

### AppWorld — application APIs and code

[Official setup and SDK](https://github.com/StonyBrookNLP/appworld).
Use the Python version supported by upstream (the documented setup uses Python
3.11), install `appworld`, then use `appworld install` and `appworld download data`
in the prepared data directory. Follow upstream's platform/dependency guide.

```json
{"split":"train","appworld_root":"/absolute/path/to/appworld-data"}
```

`APPWORLD_ROOT` can supply the data root instead. Studio requires an explicit
prepared root; it does not download task data implicitly into the source repo.
Experiment outputs use the collection folder. The adapter exposes public task,
supervisor and app information, lets the policy inspect app API docs, and executes
its code through `AppWorld.execute`. `evaluate().success` supplies the final
score; the policy saying “done” is not a success criterion. `train` and `dev` are
supported; keep `dev` for evaluation if you rely on the original benchmark split.

### EnvScaler — stateful tool environments

[Official interaction SDK](https://github.com/RUC-NLPIR/EnvScaler/tree/main/interact_with_env).
Prepare the upstream dependencies and actual environment/task JSON assets.
The RL SDK's default `your_*.json` filenames are placeholders, so select files:

```json
{"mode":"train","env_items_path":"/data/env-items.json","task_items_path":"/data/train-tasks.json"}
```

Studio uses `EnvScalerNonConvRLEnv`, adapts policy tool actions into the upstream
`tool_calls` envelope, and records its numeric final-state checklist score.
Reference checklists, initial/final hidden state and verifier code are excluded
from the policy context. Conversation variants/user simulators are not driven by
this adapter; use a configured external collector for those variants. The JSON
assets contain executable environment/checker code: use a trusted upstream
release in a disposable runtime. An isolated venv is not a security sandbox.

### WebArena-Infinity — local VLM browser rollouts

[Official repository](https://github.com/web-arena-x/webarena-infinity).
Prepare Python 3.12+, upstream application dependencies, Playwright and Chromium.

```json
{"web_app":"apps/gmail","difficulty":"easy","task_id":""}
```

Studio uses the upstream `VisionAgentBase` browser/action SDK with the policy
endpoint chosen in Studio. It starts one selected app server on a free local
port, captures the initial seed state, resets and reloads the app, and executes
coordinate actions. The app's own verifier checks the final state. Task IDs and
task offset bound the selected task set; parallel benchmarks and full application
synthesis are not started. Only the process Studio created is terminated; it
does not use upstream's helper that kills arbitrary port listeners.

This path needs no built-in cloud model preset. Pre-action images are saved
explicitly with actions. Imported legacy browser histories are supported only
when the schema and image/action alignment are unambiguous. Browser-use
index-action histories require an upstream export rather than conversion into
invented coordinate actions.

### OSWorld — a configured desktop VM

[Official setup and environment SDK](https://github.com/xlang-ai/OSWorld).
Prepare a supported provider, VM image/snapshot and JSON task objects first.

```json
{"provider_name":"docker","path_to_vm":"/absolute/path/to/prepared-vm","task_file":"/data/custom-training-tasks.json","snapshot_name":"init_state"}
```

Supported local providers are `docker`, `vmware` and `virtualbox`, subject to the
host and upstream requirements. An existing `path_to_vm` is mandatory; implicit
upstream VM downloads are disabled. Choose a task object or array with `id`,
`instruction`, `config` and `evaluator` following OSWorld's schema. Studio uses
`DesktopEnv`, screenshots, `pyautogui` actions and `evaluate()`. Cache artifacts
stay in the collection folder. The task's declared `split` is retained; absent
split information is marked `unspecified`, not silently called training data.

### AndroidWorld — a dedicated initialized emulator

[Official setup and task API](https://github.com/google-research/android_world).
Install upstream and initialize a dedicated Android emulator using its guide.

```json
{"task":"ContactsAddContact","adb_path":"/absolute/path/to/android-sdk/platform-tools/adb","console_port":5554}
```

Studio always uses `emulator_setup=False`: it does not repeat upstream setup over
an existing device. It initializes parameterized tasks, sends screenshots to the
VLM, accepts coordinate-based `JSONAction` actions and calls `task.is_successful`.
The task and emulator are cleaned up on normal completion/errors. Python/NumPy
seeds and task parameters are recorded; this does not promise determinism of all
external apps. Different parameterizations have distinct task groups. This is
mobile GUI agent data, not a robot action-vector VLA dataset.

### Agent-World — synthesized references and executed chains

[Official graph synthesis](https://github.com/RUC-NLPIR/Agent-World).
Clone the prepared repository with `environment_mix` and use its standard-library
synthesis script with a compatible model server.

```json
{"workers":1,"chains":4,"attempts":10}
```

Studio recognizes both `graph_synth.py` and the released `graph_syth.py`, passes
model URL/ID, target count, seed and a job-owned output path, and bounds the
process. The upstream pipeline executes tools on copied databases and replays
chains. Its output `question/final_answer/rubrics/tool_chain` becomes reference
SFT demonstrations with environment provenance. This is **not** a measured agent
policy rollout: no success reward is invented. Upstream synthesis currently does
not consume Studio's SDK-policy bearer token; use a compatible accessible local
endpoint or configure authentication upstream. The distributed checkpoint code
must be trusted and run in an appropriate isolated environment.

### TheAgentCompany and BIRD-Interact — installed collectors

[TheAgentCompany](https://github.com/TheAgentCompany/TheAgentCompany) needs its
simulated company services/task images and agent/NPC configurations. Upstream
requests Docker Compose and 30+ GB free disk, before additional images and data.

[BIRD-Interact](https://github.com/bird-bench/BIRD-Interact) needs database assets,
user simulation and evaluator files. Some ground-truth/test files are distributed
separately by upstream. Mini-interact's documented SQLite variant is SELECT-only;
its planned CRUD/personalization features are not assumed to exist.

For either profile, prepare the upstream installation and configure its export
wrapper as an argv JSON array, for example:

```json
["/path/to/isolated/python","/path/to/your/export_collector.py","--output-dir","{output_dir}","--episodes","{episodes}"]
```

This illustrates the wrapper contract, not a CLI shipped by those repositories.
The configured command must actually exist and write `traces.jsonl` (or the
selected relative export path). There is no shell interpolation or automatic
installation of privileged services. Studio manages the process, timeout,
cancellation, logs and import; the upstream environment, policy and evaluator are
still the wrapper's responsibility. These two integrations are not turnkey
native SDK adapters.

## Export contract and data integrity

A text export has one JSON object per episode:

```json
{"task_id":"sql-task-1","split":"train","messages":[{"role":"user","content":"Find the customer"},{"role":"assistant","content":"SELECT name FROM customers"}],"reward":1.0,"terminated":true,"truncated":false}
```

Rewards must come from the actual upstream evaluator. Omit the reward or use
`null` when unavailable. With the reward filter enabled, unknown scores are
excluded; raw attempts remain available. An episode reward is not a guarantee
that every intermediate action is correct.

For visual exports, give the pre-action image for each step:

```json
{"task_id":"desktop-task-1","split":"train","instruction":"Open the document","steps":[{"observation":"Current desktop","action":{"code":"pyautogui.click(120,80)"},"image":"screenshots/before-click.png"}],"reward":1.0,"terminated":true,"truncated":false}
```

Paths must stay within the export directory. Native raw SDK exports include this
step/image association and can be re-imported with **Research** format. Images
retain their original resolution so coordinate labels remain meaningful.
Actions in one task stay in one split, including multiple screenshots/attempts.
The existing merge workflow preserves groups and source metadata. This does not
automatically detect benchmark membership, semantic near-duplicates or all forms
of contamination; choose source training tasks deliberately.

SDK raw files, screenshots and selected upstream process exports live under the
workspace's `datasets/agent-data/<run_id>/`. AppWorld outputs and OSWorld caches
also stay there. Prepared files use the same portable LLM/VLM schemas as the
existing library and trainer handoff.

## Validation and limits of the evidence

`backend/tests/test_research_environments.py` covers request validation, missing
runtime handling, SDK contracts/cleanup, evaluator-based filtering, hidden
checklist exclusion, image/action alignment, original coordinate resolution,
raw re-import and installed collector execution. SDK contract doubles are not
live external-environment tests. `src/test/research-controls.test.tsx` covers the
preflight gate, changing runtimes, profile selection and saved connections.

Two additional live smoke checks ran against real upstream Python code:

- **EnvScaler:** API → isolated probe → subprocess SDK → executable counter-state
  checks → four SFT examples and library preview.
- **WebArena-Infinity:** actual `VisionAgentBase` and Chromium → coordinate click
  in a small test app → state verifier → two VLM examples at 1440×900.

Both checks used synthetic fixture tasks and a deterministic local HTTP policy,
not a trained LLM/VLM, production task corpus or GPU training. Their records are
in `research-environments-validation-2026-11-27.json`. AppWorld's full task
installation, OSWorld VM, Android emulator, full Agent-World synthesis and the
TheAgentCompany/BIRD service stacks were not live-validated in this environment.
The UI deliberately distinguishes dependency discovery from successful task
execution.


To repeat the two live SDK smoke checks after preparing the corresponding
upstream checkout and Python dependencies:

```bash
python scripts/smoke-envscaler-sdk.py --checkout /path/to/EnvScaler --report /tmp/envscaler-smoke.json
python scripts/smoke-webarena-sdk.py --checkout /path/to/webarena-infinity --report /tmp/webarena-smoke.json
```

The browser check copies only SDK files into a temporary fixture directory and
never modifies the selected upstream application's data. Both scripts create
temporary ML workspaces and stop the processes they launch. Run them with a
Python that has Studio's API/test-client dependencies plus the relevant SDK.
