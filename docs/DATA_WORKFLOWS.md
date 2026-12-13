# Generate, inspect and combine training data

The Environments page has a collection workflow and a dataset library. A prepared dataset can come from a public Hub source, a built-in generator, an OpenEnv episode collection, an installed upstream collector or an existing trace export. Completed agent-data jobs appear in **Library & combine**.

## Generate with OpenEnv

1. Open **Generate in environments → OpenEnv → Configure generation**.
2. Click **Install / repair OpenEnv runtime** if needed. Studio installs `openenv==0.15.0` into its shared Python, with ML/API constraints and an import check. The `environment-runtimes/openenv` folder stores setup status, not another virtual environment. Installation can be cancelled.
3. Try **Local teaching environment** first. This starts a real OpenEnv server and runs a visible-integer addition task; its baseline is a protocol demonstration, not an expert policy for other environments.
4. For actual tasks, turn off the teaching environment and choose a running simulation-server URL or **Automatically pull and run an official Docker image**. Docker must already be installed/running. Managed profiles are the official Echo, Coding, BrowserGym, Grid World and Chess Spaces. Current Terminus uses E2B and needs a separately configured server/key; see [Terminal agents](TERMINAL_AGENTS.md). Task-specific services/assets may still need upstream configuration.
5. Choose an OpenAI-compatible policy endpoint and model name, an instruction, optional reset/task/split JSON, episodes and steps. The policy must return one complete JSON action. Authentication can use `MAH_ENV_POLICY_TOKEN`; a private URL-based environment can use `MAH_OPENENV_TOKEN`. Tokens are read from the worker environment, not saved in presets.
6. Save the connection. Subsequent collections can select it and click **Start preparation**.

Studio retrieves `/schema`, uses the official generic WebSocket client in simulation mode, and validates actions against the schema. MCP-style action environments additionally publish their tools through `list_tools`; those tool definitions are shown to the policy and tool arguments are validated. Previous visible interaction is included in the policy context. This is not a direct production-MCP connector.

The automatic Docker runner binds the published port to `127.0.0.1`, adds CPU/RAM/PID limits and owns a uniquely labelled container. It passes no host mounts, Docker socket, privileged flag or host-network flag. Normal completion/startup failure removes that container; the downloaded image remains cached for future jobs. The image digest is recorded. These constraints apply to this OpenEnv runner, not to commands an upstream collector itself chooses to execute.

All episode outcomes are stored in `rollouts.jsonl`. The SFT filter optionally keeps only terminated episodes whose summed reward reaches a chosen threshold. Choose that threshold for the environment. Echo is an ongoing tool service and does not automatically terminate after an echo: retain unfinished episodes if collecting it. A source reward or successful transport is not an independent correctness guarantee.

The policy context has a 200 KB bound, messages a 2 MiB transport bound, and collection has at most 1,000 policy steps. This connector currently prepares **text** SFT from structured observations; it does not automatically turn image-heavy simulator observations into VLM/VLA training examples.

Official references: [OpenEnv core/client API](https://huggingface.co/docs/openenv/main/reference/core), [task and split discovery](https://huggingface.co/docs/openenv/main/guides/task-api), [official Echo example](https://huggingface.co/spaces/openenv/echo_env), [OpenEnv repository](https://github.com/openenv/OpenEnv).

## Other installed environment collectors

Every external-framework card has **Connect installed collector**. This is a managed process-and-import bridge for NeMo Gym, Verifiers, Harbor, τ²-bench, BrowserGym, SWE-Gym, R2E-Gym and AgentGym-RL; it is not an automatic installer or a universal native implementation of those frameworks.

Configure these once:

- An installed collector's command as a JSON argument array, e.g. an executable followed by individual arguments. Commands are passed directly without a shell. Inline interpreter commands and shell entrypoints are rejected.
- Its working directory, if needed.
- A job-owned export location using `{output_dir}` in the command, and the relative export path in the form. Optional substitutions are `{episodes}`, `{seed}`, `{policy_url}` and `{policy_model}`.
- A supported export format and a time/byte budget.

Save that connection. Studio then starts the collector, captures logs, waits for it, imports its output automatically and publishes a completed prepared dataset. Nonzero exits, missing exports, timeout and unsupported formats are reported. The collector must actually honor the selected row/task limits via its command/config; Studio does not invent upstream CLI flags. Commands run with the permissions of the installed runtime, not an extra Studio container sandbox. They may start upstream services which require their own lifecycle configuration.

The Harbor card includes a template for its documented `run --path … --agent terminus-2 --model … --jobs-dir … --n-tasks …` workflow. Replace the training-task path, configure the upstream model/provider and verify the flags for your installed version. [Official Harbor CLI](https://github.com/harbor-framework/docs/blob/main/cli/run.mdx). No benchmark evaluation task set is automatically selected for training.

BrowserGym has an official OpenEnv Docker profile. Harbor and τ² can instead use their upstream OpenEnv wrappers, configured with training tasks and any simulated-user/verifier requirements. A plain framework server URL is not necessarily an OpenEnv protocol endpoint.

## Import existing traces

Select **Import JSONL / trajectories** and the format:

- **Auto**: messages/conversations, ADP OpenHands SFT, ATIF v1 documents, or Verifiers prompt/completion rows where recognizable.
- **ADP**: retains the separate system instruction and trajectory ID.
- **Harbor**: a JSON trajectory or a job folder containing `trajectory.json` files. ATIF v1 tool results appear after the matching action; reasoning remains with the assistant target. This is a text adapter. ATIF v2 event streams and automatic subagent graph reconstruction are not implemented.
- **τ²**: a simulation JSON object/list or a `simulations` container with message conversations.
- **Verifiers**: a training export with prompt/completion message lists. Native v1 trace graphs require upstream SFT export.
- **Messages / custom fields**: exported NeMo/SWE/BrowserGym dialogs or explicitly mapped prompt/response fields. Pickle/browser state archives and arbitrary event logs are not executed or silently interpreted.

JSON documents/JSONL lines are bounded to 8 MB; converted examples are bounded separately. Import does not run the code, tools or SQL inside a trajectory. Source intermediate mistakes remain in the data unless you explicitly filter them upstream.

## Browse the library

**Library & combine** lists completed datasets. Choose a dataset and train/validation split; search its text and metadata, page through matches, and open **Full record** to see the complete stored JSON and provenance. Previews are shortened explicitly; stored examples are not shortened by the viewer. VLM observations can be viewed as images. Searches advance through bounded slices (up to 10,000 records or about 16 MiB per request), so a sparse search may need **Next page** even when a slice contains no matches.

Download train, validation or manifest using the buttons, or pass the chosen train file to LLM/VLM SFT. Configure validation/evaluation separately in the trainer; the handoff does not silently change trainer evaluation settings.

## Build a combined dataset

Select two or more completed sources (or **Select all LLM/VLM/preferences**), name the result and choose a split policy. LLM, VLM and preference formats are combined separately. A merge is a background job with progress, cancellation and a byte budget. It leaves the sources untouched.

- Exact training-content duplicates are removed. Per-record origins and source teacher/reward metadata are retained, including metadata from duplicate occurrences.
- Existing task groups and identical prompt/image groups are linked before assigning splits. A duplicate that links two groups links the entire groups, not only that row.
- **Preserve splits** gives validation priority: if any member of a connected group came from validation, the entire group goes to validation. This can legitimately reduce train size or leave no train rows; Studio reports that case.
- **Create a new grouped split** explicitly replaces source split assignments using the chosen seed/fraction. It does not preserve the meaning of an external benchmark test set.
- VLM images are copied into the result; original source manifest snapshots are saved in `sources/`. Chained merges retain those snapshots and record-level lineage. This is not semantic deduplication or benchmark decontamination.

The current merge limit is 50 sources, 200,000 input examples and 16–2048 MiB of exported data. Staging needs three times the selected budget free. SQLite stores intermediate rows; source metadata and output records are bounded. Exact source files and images remain in the workspace; downloads of individual JSONL/manifest files are not a complete portable archive of every asset.

## Verification

Run the real protocol smoke with an OpenEnv runtime:

```bash
<openenv-python> scripts/validate-openenv.py --output /tmp/openenv-validation.json
```

It uses an actual OpenEnv server/client with a teaching baseline and a scripted local completion endpoint. It does not test a neural model's competence or call a paid model API. A separate live Docker check pulled the official Echo image, discovered tools, successfully called `echo_message`, and verified cleanup. The isolated runtime installer was executed to readiness. Other Docker profiles and arbitrary upstream collectors are not thereby certified end-to-end.

Browser verification generated three OpenEnv examples and combined them with arithmetic/tool-call exports into a 39-example dataset, then searched and opened its full records. Backend tests cover split overlap, transitive grouping, deduplication, VLM image copying, direct formats, controlled collector execution and API-worker preparation.


[Live workflow validation report](data-workflow-validation-2026-11-27.json). The optional Docker check is reproducible with `scripts/validate-openenv.py --docker --output /tmp/openenv-validation.json`. Checks were run on Linux; Windows paths are implemented, but Windows/Docker Desktop integration was not exercised here.

![A combined dataset built from generated sources](screenshots/dataset-library.jpg)

![Searching collected episodes inside the combined dataset](screenshots/dataset-browser.jpg)

![A saved installed-collector connection completing collection and SFT preparation](screenshots/managed-collector.jpg)

Final regression checks: **399 backend tests passed**, **124 frontend tests passed**, one existing optional installer smoke skipped. TypeScript checks and production build passed. The live checks above are separate from the skipped optional smoke.

## RL task pools

See [RL datasets and generation](RL_DATASETS.md) for the catalog and prepare → combine → generate → inspect workflow. Task pools are not assistant targets. Built-in checking is limited to declared answer/arithmetic contracts; use an upstream environment/verifier collector for full coding or agent RL rewards.
