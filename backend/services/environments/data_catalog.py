"""Curated training sources; upstream links, schemas and intended uses are explicit."""
from .training_sources import SOURCES as CORE_SOURCES
from .terminal_data import SOURCES as TERMINAL_SOURCES
from .rl_catalog import SOURCES as RL_SOURCES
DATASETS = [*CORE_SOURCES, *TERMINAL_SOURCES, *RL_SOURCES]
for row in DATASETS:row['source']='https://huggingface.co/datasets/'+row['repo']
GENERATORS=[
 dict(id='external',name='Installed collector · managed bridge',category='agents',source='',description='Run an installed upstream collector from a saved argv preset. Studio owns its output folder, shows logs, limits runtime and imports the exported traces automatically. Requires a compatible upstream installation and an export-producing command.'),
 dict(id='openenv',name='OpenEnv · connected environments',category='agents',source='https://huggingface.co/docs/openenv/main',description='Connect an OpenEnv simulation server, discover its action schema and collect model-driven episodes. Includes a real local teaching server for testing; SDK installs in the shared Studio environment.'),
 dict(id='reasoning-core',name='Reasoning Core · code, logic & planning',category='reasoning',source='https://github.com/sileod/reasoning-core',description='Procedural code analysis, graph paths, strings, sets, SQL and arithmetic. Upstream reference scoring, adjustable level; separate Python runtime recommended.'),
 dict(id='textarena',name='TextArena · interactive agent rollouts',category='agents',source='https://github.com/TextArena/TextArena',description='TicTacToe, Nim and ConnectFour. Collect actual multi-turn self-play with an OpenAI-compatible model endpoint, or a visible-move TicTacToe baseline. Preserves rewards and raw trajectories.'),
 dict(id='arithmetic',name='Arithmetic · built in',category='reasoning',source='',description='Seeded arithmetic questions with exact computed answers. No model or network required.'),
 dict(id='tool-calls',name='Tool-call tasks · built in',category='tools',source='',description='Seeded calculator-tool examples with schemas and verified numeric results. Teaching data, not a general agent benchmark.'),
 dict(id='reasoning-gym',name='Reasoning Gym',category='reasoning',source='https://github.com/open-thought/reasoning-gym',description='Procedural reasoning tasks, verified with the upstream score_answer API. Requires reasoning-gym in the backend Python.'),
]
FRAMEWORKS=[
 dict(id='openenv',name='OpenEnv',category='agents',source='https://github.com/openenv/OpenEnv',description='Common reset/step interface and a catalog of coding, browser, tool-use and game environments. Run the upstream service separately; import a normalized JSONL rollout.',integration='External runtime; JSONL import only, no native OpenEnv client'),
 dict(id='verifiers',name='Verifiers · Environments Hub',category='agents',source='https://github.com/PrimeIntellect-ai/verifiers',description='Environment/taskset, rollout and reward infrastructure for agent evaluation and synthetic-data collection. Export normalized assistant conversations for this importer.',integration='External generation; JSONL conversation import, no native Verifiers runner'),
 dict(id='harbor',name='Harbor · terminal / coding tasks',category='coding',source='https://github.com/harbor-framework/harbor',description='Containerized agent tasks with verifiers and trajectory artifacts. Convert selected training-run conversations to JSONL before importing; raw Harbor folders are not supported.',integration='External container runtime; normalized JSONL import only'),
 dict(id='tau2',name='τ²-bench · tool-agent-user interaction',category='tools',source='https://github.com/sierra-research/tau2-bench',description='Conversational tool-use tasks with user simulation and domain policies. Keep benchmark evaluation tasks separate from training; only explicitly selected exported training dialogs should be imported.',integration='External simulator; normalized JSONL import only, no native τ² runner'),
 dict(id='r2egym',name='R2E-Gym · executable SWE tasks',category='coding',source='https://github.com/R2E-Gym/R2E-Gym',description='Procedurally curated software-engineering environments and verifiers. Released SFT trajectories are downloadable above; running the tasks requires the upstream container setup.',integration='Public trajectory download + JSONL import; task execution is external'),

 dict(id='nemo-gym',name='NeMo Gym',category='agents',source='https://docs.nvidia.com/nemo/gym/get-started/quickstart/',description='Agent environments, rollouts and verifiers. Run the upstream environment separately; import exported JSONL using the field mapping below.',integration='Import exported JSONL; native server runner is not connected'),
 dict(id='browsergym',name='BrowserGym',category='browser',source='https://github.com/ServiceNow/BrowserGym',description='Browser automation tasks with structured observations. Import text/screenshot demonstrations after exporting them to JSONL.',integration='Import exported JSONL; browser task runner is not connected'),
 dict(id='swe-gym-framework',name='SWE-Gym',category='coding',source='https://github.com/SWE-Gym/SWE-Gym',description='Executable software-engineering tasks. Its public OpenHands training trajectories can be downloaded directly above.',integration='Public trajectory download + JSONL import; task execution is external'),
 dict(id='agentgym-rl',name='AgentGym-RL',category='agents',source='https://github.com/WooooDyy/AgentGym-RL',description='Multi-turn agent training environments. Import exported conversations/trajectories using a matching schema.',integration='Import exported JSONL; live RL runner is not connected'),
]

from .research_profiles import framework_cards

# A shared OpenEnv connector can drive upstream OpenEnv-wrapped services. It does
# not pretend every source framework exposes this protocol natively.
for entry in FRAMEWORKS:
    entry['import_format']={'harbor':'harbor','tau2':'tau2','verifiers':'verifiers'}.get(entry['id'],'auto')
    entry['openenv_wrapper']=entry['id'] in ('openenv','browsergym','harbor','tau2')
    if entry['openenv_wrapper']:
        entry['integration']='OpenEnv simulation connector for an upstream-wrapped service + direct trace import'
    elif entry['id']=='verifiers':entry['integration']='Direct prompt/completion JSONL import; use upstream SFT export for v1 trace graphs'

for entry in FRAMEWORKS:
    if entry['id']=='browsergym':entry['docker_repo']='openenv/browsergym_env'
    entry['setup_note']={
        'openenv':'Install the client SDK in the shared Studio Python. Choose an official Docker profile for automatic startup, or save the URL of your own simulation server.',
        'browsergym':'The official OpenEnv BrowserGym image can start automatically. Choose the upstream training task/split in reset options; website-specific assets may need setup.',
        'harbor':'Run the official OpenEnv Harbor wrapper with your training task configuration, then save its URL here. Alternatively import a Harbor job folder directly as ATIF v1.',
        'tau2':'Run the official OpenEnv tau2 wrapper with task data and simulated-user model configured upstream, then save its URL. Existing simulation JSON imports directly.',
        'verifiers':'Generate with upstream Verifiers in its own environment. Import its prompt/completion JSONL training export directly. Native v1 trace graphs require an upstream SFT export.',
        'nemo-gym':'Run NeMo Gym and its verifier/resource servers upstream. Import exported message conversations; the native multi-server lifecycle is not managed by Studio.',
        'swe-gym-framework':'Download the released training trajectories above, or run the upstream container/task collector and import exported conversations.',
        'r2egym':'Download the released training trajectories above. Fresh collections require the upstream Docker/task setup; import messages from its collector.',
        'agentgym-rl':'Run AgentGym environment servers and the upstream collector. Import JSONL conversations using auto detection or custom field mapping.'
    }.get(entry['id'],'Select an exported JSON or JSONL trace file.')

for entry in FRAMEWORKS:
    entry['collector_bridge']=not entry.get('research_profile',False)
    if entry['id']=='harbor':entry['description']='Containerized agent tasks with verifiers. Import existing ATIF v1 job folders directly, connect an OpenEnv wrapper, or save an installed collector command for automatic collection and import.'
    elif entry['id']=='openenv':entry['description']='Generate via a saved OpenEnv simulation URL or automatically launch a selected official Docker image. Studio discovers action and tool schemas and records episode outcomes.'

for entry in FRAMEWORKS:
    if entry['id']=='harbor':
        entry['collector_argv_template']='["harbor", "run", "--path", "<training-task-path>", "--agent", "terminus-2", "--model", "{policy_model}", "--jobs-dir", "{output_dir}/jobs", "--n-tasks", "{episodes}"]'

FRAMEWORKS.append(dict(id='mimo-agentic-rl',name='MiMo V2.6 · agentic RL task environments',category='agents',source='https://github.com/XiaomiMiMo/verl',description='Five released task pools: code, cyber, general, webdev and music. Prepare tasks above, then configure an installed upstream collector; released tasks do not contain supervised assistant answers.',integration='RL task preparation + installed-collector bridge; MiMo verifier/runtime execution requires upstream setup',collector_bridge=True,import_format='auto',setup_note='Install the appropriate MiMo agent/runner, task assets and verifier/Docker configuration upstream. Keep anti_hack_cleanup: true in the provided Code configs. The task-preparation result can pass its JSONL task pool as {task_file}; adapt the collector input to its expected schema. Source Docker references are preserved, not automatically executed.'))

FRAMEWORKS.extend(framework_cards())
GENERATORS.append(dict(id='research',name='Research environments · SDK & upstream runners',category='agents',source='',description='GEM, Harbor training packs, AgentEvolver, WorkArena, AgentDojo and existing research environments. Check setup, collect model trajectories, inspect outcomes and prepare data in the shared library.'))

FRAMEWORKS.append(dict(id='terminus-terminal',name='Terminus · external E2B terminal',category='terminal',source='https://huggingface.co/spaces/openenv/terminus_env',description='Single-tool shell environment with per-episode E2B sandboxes and task-authored setup/verify commands. Current upstream requires E2B credentials; this is not a fully local Docker terminal.',integration='Externally configured compatible OpenEnv simulation server; not managed Docker',openenv_wrapper=True,collector_bridge=False,import_format='auto',setup_note='The current Space is paused and pins OpenEnv 0.15.0. Deploy your own server with E2B_API_KEY, choose its URL and check schema/protocol compatibility with the installed Studio client before collection. Studio does not create an E2B account, forward keys, or claim cleanup of remote sandboxes. Use Harbor for locally configured container task collections.'))

GENERATORS.append(dict(id='rl-tasks',name='RL task pools · model candidates & answer checks',category='tasks',source='',description='Generate multiple answers per prepared training task with your policy model. Built-in answer/countdown checks where available; environment/code verifiers use the installed collector. Unscored candidate mode never claims a live environment reward.'))


def index_catalog(rows):
    by_id = {}
    for entry in rows:
        key = entry['id']
        if key in by_id:
            raise ValueError(f'Duplicate catalog entry: {key}')
        by_id[key] = entry
    return by_id


_BY_ID = index_catalog(DATASETS)
index_catalog(FRAMEWORKS)
index_catalog(GENERATORS)


def dataset(identifier):
    if identifier not in _BY_ID:
        raise ValueError('Unknown curated dataset')
    return _BY_ID[identifier]
