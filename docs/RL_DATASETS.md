# RL datasets and model-generated candidates

Open **Environments → Agents, LLM & VLM** and select **RL datasets · generation and
checks**. Studio includes **49 task presets from 26 Hugging Face repositories**.
Presets include separate MATH subjects, INTELLECT-3 domains and AgentGym task
families; they are not 49 independent research releases. Existing MiMo task pools,
terminal trajectories and procedural environments remain available separately.

## What is connected

### Mathematics and arithmetic

- [DAPO Math 17K](https://huggingface.co/datasets/BytedTsinghua-SIA/DAPO-Math-17k)
- [DeepMath 103K](https://huggingface.co/datasets/zwhe99/DeepMath-103K)
- [DeepScaleR Preview](https://huggingface.co/datasets/agentica-org/DeepScaleR-Preview-Dataset)
- [Big-Math RL Verified](https://huggingface.co/datasets/SynthLabsAI/Big-Math-RL-Verified)
  — gated; obtain upstream approval and authenticate the backend's Hugging Face
  client. Access was unavailable during validation, so payload/schema conversion
  has not been live-validated for this source.
- [Polaris 53K](https://huggingface.co/datasets/POLARIS-Project/Polaris-Dataset-53K)
- [NuminaMath](https://huggingface.co/datasets/AI-MO/NuminaMath-CoT), training split;
  final boxed answers are extracted from the reference solution, which is never
  used as a generated assistant completion.
- [GSM8K](https://huggingface.co/datasets/openai/gsm8k), `main/train`
- [MATH](https://huggingface.co/datasets/DigitalLearningGmbH/MATH-lighteval), `train`:
  all subjects plus seven subject-specific presets.
- [Countdown](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4)
- [INTELLECT-3-RL](https://huggingface.co/datasets/PrimeIntellect/INTELLECT-3-RL),
  separate math, science, logic and code training pools.

### Programming tasks and checks

- [Prime Intellect verifiable coding problems](https://huggingface.co/datasets/PrimeIntellect/verifiable-coding-problems)
- [TACO](https://huggingface.co/datasets/BAAI/TACO), `ALL/train`
- [APPS](https://huggingface.co/datasets/codeparrot/apps), `train.jsonl`
- [CodeContests](https://huggingface.co/datasets/deepmind/code_contests), train files
- [Open R1 Codeforces](https://huggingface.co/datasets/open-r1/codeforces),
  `verifiable/train`

Task inputs, starter code, tests, source checker code, expected-state definitions
and resource limits are retained when provided by the selected schema. They are
imported as data. Studio does not run downloaded checkers or execute generated
code in the native answer-generation path. Choose an upstream collector with a
suitable execution sandbox/verifier for actual coding RL rewards. One-shot code
candidates can still be generated and inspected, with `reward: null`.

### Reading, science, text and images

- [ARC](https://huggingface.co/datasets/allenai/ai2_arc), Easy and Challenge train
- [BoolQ](https://huggingface.co/datasets/google/boolq), train
- [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), grounded
  `distractor/train` questions with provided documents; no live search environment
  is implied.
- [Reverse Text RL](https://huggingface.co/datasets/PrimeIntellect/Reverse-Text-RL)
- [Geometry3K](https://huggingface.co/datasets/hiyouga/geometry3k), train
- [ChartQA](https://huggingface.co/datasets/HuggingFaceM4/ChartQA), train

Geometry3K and ChartQA copy the actual input image into the owned task pool. The
VLM request receives that image; it is not treated as a text-only placeholder.
Current adapters support one image per task. Text and visual generation pools
are kept separate. Visual pools can be combined with other visual pools; merge
copies their images and preserves task groups.

### Agent task contracts and environment IDs

- [Nemotron instruction following](https://huggingface.co/datasets/nvidia/Nemotron-RL-instruction_following)
- [Nemotron calendar scheduling](https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-calendar_scheduling)
- [Nemotron ReasoningGym](https://huggingface.co/datasets/nvidia/Nemotron-RL-ReasoningGym-v1)
- [OpenThoughts-Agent RL](https://huggingface.co/datasets/open-thoughts/OpenThoughts-Agent-v1-RL)
- [AgentGym RL training IDs](https://huggingface.co/datasets/AgentGym/AgentGym-RL-Data-ID):
  ALFWorld, BabyAI, maze, Wordle, ScienceWorld, SearchQA, SQLGym, TextCraft,
  movie/todo/weather tools, WebArena and WebShop.

The Nemotron sources preserve public conversation context and private instruction
constraints/expected state separately. Historical assistant/tool turns in an
input context do not become supervised targets. ReasoningGym references support
strict text checking; full instruction-following/calendar/resource-server
verification still needs its upstream implementation.

OpenThoughts task bundles are read only to obtain bounded instruction members;
archives are not extracted or executed. The original compressed bundle is retained
as base64 for an upstream task collector. Large/malformed bundles are rejected.

AgentGym ID files contain neither an initial observation nor an assistant answer.
Studio preserves their `item_id` and environment family. Native model generation
is disabled for these pools; configure the environment server/collector to obtain
real observations and trajectories. Their license is CC-BY-NC-4.0. Other sources'
licenses and inherited component terms are shown on their cards; do not assume a
single license applies to a combined pool.

## Prepare a pool and generate data

1. Select a dataset and **Prepare sample**. Start with a small limit and validation
   fraction `0`; one task with all its attempts must remain in one split. The
   source revision is pinned and recorded.
2. Inspect the result in **Library & combine**. A task record has public `messages`
   and `prompt`, a stable task ID, a private `task_spec`, capability metadata and
   an owned image when applicable. It contains no fabricated assistant response. Scalar reference labels are also exported as top-level `answer` for explicit RL field mapping (`prompt` → prompt, `answer` → reference). This field is a private target, not a generated completion. Configure the trainer’s reward for the actual task; an answer column alone does not make code or agent environments compatible with a mathematical reward.
3. Click **Generate model responses** on a compatible pool, or **Generate from this
   task pool** in the library. This works for merged pools too.
4. Set an OpenAI-compatible policy URL and model ID, responses per task (1–8),
   temperature, token limit and time/export budgets. VLM pools need an endpoint
   that accepts image input. `MAH_ENV_POLICY_TOKEN` supplies authentication without
   storing the token in datasets.
5. Choose **Require built-in answer check** or **Candidates · score may be
   unavailable**. Native generation makes up to 1,000 model requests per job and
   reads only the selected pool's training file. Validation tasks are not silently
   fed back into training generation.
6. Inspect **All candidates: responses and scores**. Raw JSONL retains successful,
   failed and unscored received responses. The SFT filter optionally keeps only
   responses meeting the selected reward threshold. If none passes, the job
   completes as `raw_only` and the empty SFT file is not offered for training.
7. Inspect/combine the prepared LLM or VLM examples and use the existing SFT handoff.
   Candidate groups and source metadata are retained for analysis. A generated
   SFT file is not itself an online RL environment or proof of learning.

The native path sends only public prompt/context and input images. It never sends
`task_spec.reference`, private tests, checkers or expected states to the policy.
It can generate answer/code proposals where a public prompt exists, but proposals
are not represented as actual multi-turn environment trajectories.

## Built-in scores and their limitations

- **Countdown:** bounded arithmetic AST, exact target and multiset matching of
  operands. Each source number must be used exactly once. No `eval` is used.
- **Final answer:** explicit `<answer>`, boxed/answer-line or JSON answer extraction,
  strict normalized string matching and bounded rational arithmetic equivalence.
  It does not prove arbitrary symbolic identities or judge mathematical proofs.
- **Labels/text:** the declared strict comparison, not a guessed environment
  reward. Exact text differs from ChartQA's relaxed benchmark metric and from
  semantic QA scoring.
- **External verifier:** `null` reward in candidate mode; verified mode rejects the
  pool before launch. Correct-looking code or an agent's assertion of success
  never creates a fabricated score.

A zero from a strict answer matcher can reflect formatting or an equivalent
expression it cannot recognize. Reward method and scope are recorded with every
candidate. Use the appropriate upstream verifier before relying on broader
mathematical, coding or agent correctness. These are one-shot candidate scores;
no GPU RL/GRPO training run was performed to validate the new catalog.

## Generate with an environment/verifier

Every task pool can be handed to the installed-collector bridge. In the generation
form, choose **Configure environment collector and verifier**, then load or save
an installed collector command. Loading a saved collector preserves the currently
selected task pool. The argv must contain `{task_file}` and `{output_dir}`:

```json
["/path/to/python","/path/to/installed_collector.py","--tasks","{task_file}","--output-dir","{output_dir}","--episodes","{episodes}","--model","{policy_model}"]
```

This illustrates the Studio contract, not a universal CLI shipped by all
frameworks. The collector adapts the preserved source record/task contract to its
real runtime, performs environment interactions and records its actual evaluator
results. Configure its upstream services/task assets separately. Studio manages
processes, logs, time limits, cancellation and supported export import; it does
not install every external environment or grant access to gated assets.

## Transfer size and validation evidence

Task limits bound exported examples, not necessarily network transfer. The checked
first selected Parquet row groups for DAPO, TACO and Codeforces were approximately
175, 125 and 319 MB compressed. Their cards show this cost. Reference-solution
columns are projected out where possible, and JSON-array sources are streamed
incrementally rather than loaded as a complete file.

`rl-datasets-validation-2026-11-27.json` distinguishes real source-record checks,
viewer samples, schema-only checks and the inaccessible gated source. The
end-to-end API check used real GSM8K, Geometry3K and APPS imports plus a deterministic
local HTTP policy. It covered task-pool creation, candidate requests, VLM images,
strict answer scores, unscored code proposals and raw inspection. It did not test
an actual model's quality, external AgentGym/NeMo task execution or GPU training.

Regression tests cover private-answer exclusion, context preservation, arithmetic
parser bounds, task grouping, ID-only pools, merged image ownership, unknown
rewards, raw-only results and the UI generation handoff.


Repeat the source and end-to-end fixture checks after installing Studio's backend
and test-client dependencies:

```bash
python scripts/validate-rl-datasets.py --report /tmp/rl-sources.json
python scripts/smoke-rl-datasets.py --report /tmp/rl-workflow.json
```

The source validator defaults to a 100 MB first-row-group budget and can target a
single preset using `--source rl-gsm8k`. Schema-only or access-required results are
reported separately. The workflow smoke check uses synthetic model replies with
known targets on real imported tasks; it measures plumbing, not model capability.
