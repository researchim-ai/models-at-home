"""Explicit capabilities of research environments, not claims of installed runtimes."""
from copy import deepcopy

PROFILES = [
    dict(id='appworld', name='AppWorld', category='tools', source='https://github.com/StonyBrookNLP/appworld',
         description='Multi-application coding and API tasks with task-state evaluation.',
         runner='sdk', target='llm', module='appworld', markers=[], options={'split':'train','appworld_root':''},
         setup_note='Upstream AppWorld requires Python 3.11 and is not certified in the shared Python 3.12 profile; use a prepared external collector/service instead. Set appworld_root to the prepared data directory (or APPWORLD_ROOT in the backend environment). Experiment outputs are kept in the collection folder. Studio runs AppWorld.execute and evaluates the final state; completion alone is not success.',
         resources='App databases and Python execute on CPU; policy inference is separate. Assets must be downloaded before collection.'),
    dict(id='agent-world', name='Agent-World', category='tools', source='https://github.com/RUC-NLPIR/Agent-World',
         description='Official graph-based synthesis of tasks, reference answers and executed tool chains on copied databases.',
         runner='synthesis', target='llm', module=None, markers=['environment_mix'], options={'workers':1,'chains':4,'attempts':10},
         setup_note='Clone the official repository. Studio supports graph_synth.py and the actual released graph_syth.py entrypoint. Configure an OpenAI-compatible policy server. Upstream executes checkpoint Python in temporary database copies. This generates reference demonstrations, not policy-rollout success scores.',
         resources='CPU database/tool execution plus policy inference; start with one worker. Repository corpus size and output disk usage are separate from policy VRAM.'),
    dict(id='envscaler', name='EnvScaler', category='tools', source='https://github.com/RUC-NLPIR/EnvScaler',
         description='Stateful synthesized tool environments with reset/step and executable final-state checklists.',
         runner='sdk', target='llm', module='envscaler_env', markers=['interact_with_env/envscaler_env'], options={'mode':'train','env_items_path':'','task_items_path':''},
         setup_note='Clone upstream and resolve interact_with_env dependencies against the shared Studio constraints. Provide the released environment/task assets. Studio uses EnvScalerNonConvRLEnv, never exposes reference checklists to the policy, and records upstream rewards. Conversation/user-simulator variants require a custom collector.',
         resources='Tool execution on CPU; policy inference is separate. Use trusted upstream environment code and a disposable runtime.'),
    dict(id='webarena-infinity', name='WebArena-Infinity', category='vision', source='https://github.com/web-arena-x/webarena-infinity',
         description='Generated browser applications with local screenshot-based VLM rollouts and upstream state verifiers.',
         runner='sdk', target='vlm', module='vision_agents', markers=['evaluation/vision_agents.py','evaluation/agents.py'], options={'web_app':'apps/gmail','difficulty':'easy','task_id':''},
         setup_note='Install upstream Python 3.12+, Playwright/Chromium and the selected application assets. Studio uses VisionAgentBase with your local OpenAI-compatible VLM, launches one app server on a free port, resets app state and executes the upstream task verifier. No cloud-model preset is required. Full application synthesis is not launched automatically.',
         resources='Chromium and one app server consume CPU/RAM; VLM inference runs at your policy endpoint. Pre-action screenshots are saved with explicit action alignment.'),
    dict(id='osworld', name='OSWorld', category='vision', source='https://github.com/xlang-ai/OSWorld',
         description='Screenshot-based desktop trajectories inside an independently configured virtual machine.',
         runner='sdk', target='vlm', module='desktop_env', markers=['desktop_env/desktop_env.py'], options={'provider_name':'docker','path_to_vm':'','task_file':'','snapshot_name':'init_state'},
         setup_note='Install OSWorld and configure a supported VM provider/snapshot. An explicit existing path_to_vm is required; Studio does not trigger upstream VM downloads. Select a JSON task or task array. Studio sends screenshots to your OpenAI-compatible VLM, executes pyautogui actions inside DesktopEnv, and calls evaluate. Benchmark tasks retain their declared split; select custom training tasks when creating training data.',
         resources='Requires VM virtualization, RAM and disk independently of GPU VRAM. Docker alone is not proof that a usable VM/snapshot exists.'),
    dict(id='androidworld', name='AndroidWorld', category='vision', source='https://github.com/google-research/android_world',
         description='Android emulator tasks with screenshot observations, JSON actions and task-state evaluation.',
         runner='sdk', target='vlm', module='android_world', markers=['android_world/env/json_action.py'], options={'task':'ContactsAddContact','adb_path':'','console_port':5554},
         setup_note='Install upstream and initialize its Android emulator once using the official setup. Set adb_path to the Android SDK adb executable. Studio does not repeat destructive emulator setup; it creates parameterized tasks, uses coordinate JSON actions and calls task.is_successful. Device must be a dedicated emulator.',
         resources='A running Android emulator and ADB are required. Emulator CPU/RAM and policy GPU memory must be budgeted separately.'),
    dict(id='theagentcompany', name='TheAgentCompany', category='agents', source='https://github.com/TheAgentCompany/TheAgentCompany',
         description='Long workflows across a simulated company. Studio manages an installed collector and imports its exported conversations.',
         runner='collector', target='llm', module=None, markers=['evaluation'], options={},
         setup_note='Deploy upstream GitLab/Plane/ownCloud/RocketChat services and task images. Configure an installed collector command that writes conversations JSONL into {output_dir}. The upstream baseline also needs agent and NPC model configuration. Studio does not change Docker permissions or run privileged setup scripts.',
         resources='Upstream asks for Docker Compose and 30+ GB free disk; allow additional room for task images, services and trajectories. Service readiness is not inferred from Docker installation.'),
    dict(id='bird-interact', name='BIRD-Interact / mini-interact', category='tools', source='https://github.com/bird-bench/BIRD-Interact',
         description='Interactive database tasks with user clarification; mini-interact uses SQLite.',
         runner='collector', target='llm', module=None, markers=['mini_interact'], options={},
         setup_note='Prepare upstream database assets, user simulator and required ground truth/test cases; some releases distribute them separately. Configure an installed collector that exports messages and actual evaluator scores into {output_dir}. Mini-interact currently documents SELECT-only tasks; do not assume its roadmap features exist.',
         resources='SQLite mini-interact can avoid Docker. Full PostgreSQL/service variants need their own runtime; user simulation may require another model.'),
]


from .training_profiles import PROFILES as TRAINING_PROFILES
PROFILES.extend(TRAINING_PROFILES)
from .extra_profiles import PROFILES as EXTRA_PROFILES
PROFILES.extend(EXTRA_PROFILES)

def profile(identifier):
    for item in PROFILES:
        if item['id'] == identifier:
            return deepcopy(item)
    raise ValueError('Unknown research environment profile')


def framework_cards():
    return [dict(**{k:deepcopy(p[k]) for k in ('id','name','category','source','description','setup_note','resources','runner','target','options')},
                 integration={'sdk':'Direct SDK rollout adapter', 'synthesis':'Official reference-task synthesis runner',
                              'browser':'Official browser collector + history import', 'collector':'Installed upstream collector + conversation import'}[p['runner']],
                 research_profile=True, needs_repository=bool(p['markers']), collector_bridge=False, import_format='research') for p in PROFILES]
