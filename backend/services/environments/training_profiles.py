"""Executable training environments; no benchmark/test splits selected implicitly."""
GEM_ENVS = ['game:GuessTheNumber-v0-easy', 'game:GuessTheNumber-v0-hard',
            'game:Mastermind-v0-easy', 'game:Sudoku-v0-easy',
            'rg:letter_counting', 'rg:basic_arithmetic', 'rg:word_sorting']
PACKS = {
    'smoldata': dict(repo='FineEnvs/SmolDataEnvs-harbor-train', revision='v1.1', splits=['train']),
    'termgrade': dict(repo='ai-and/termgrade-environments', revision='main', splits=['train151']),
    'programgym': dict(repo='ProgramGym/programgym-1648', revision='main', splits=['upstream_unsplit']),
    'automation-envs': dict(repo='harness-hub/automation-adapter-envs', revision='main', splits=['train','train_automation']),
}
PROFILES = [dict(id='gem', name='GEM · interactive reasoning & games', category='agents',
    source='https://github.com/axon-rl/gem', description='Live model actions through GEM reset/step; real terminal rewards and complete episode traces.',
    runner='sdk', target='llm', module='gem', markers=[], options={'env_id':GEM_ENVS[0]},
    setup_note='Install GEM into the shared Studio Python using the runtime button. Choose a supported procedural game/reasoning environment. Private reset/step info is never sent to the policy. Code execution, search and MCP wrappers are not enabled by this adapter.',
    resources='Procedural tasks run on CPU. Policy inference is at your endpoint; step and wall-time budgets are enforced.')]
for identifier,name,description in [
    ('smoldata','SmolDataEnvs · Harbor training','Data-analysis tasks with files and executable graders. Uses the v1.1 training release.'),
    ('termgrade','TermGrade · terminal training','Linux terminal tasks with hidden pytest checks. Only the upstream train151 pool is selected.'),
    ('programgym','ProgramGym · program reproduction','Reproduce observable program behavior using a reference executable and documentation. Upstream is unsplit; reserve separate evaluation tasks yourself.'),
    ('automation-envs','Automation · documents & workflows','Create documents, spreadsheets and workflow artifacts; grade them with the task verifier. Only approved training splits are offered.'),
    ('harbor-local','Harbor · your local training tasks','Run your own prepared Harbor tasks with a local model and the original task verifier.'),
]:
    pack=PACKS.get(identifier)
    PROFILES.append(dict(id=identifier,name=name,description=description,category='coding' if identifier in ('termgrade','programgym') else 'tools',
        source='https://huggingface.co/datasets/'+pack['repo'] if pack else 'https://harborframework.com/docs',
        runner='sdk',target='llm',module='harbor',markers=[],options={'split':pack['splits'][0]} if pack else {'task_root':''},
        setup_note='Install the dedicated Harbor runtime and a working Docker daemon (Docker Desktop on Windows). Studio downloads only selected task directories at a recorded commit, then runs one container at a time using its own bounded terminal policy and the upstream verifier. TermGrade additionally builds its published base image on first use. Model completion is not verifier success. SmolData tasks can require dataset network access; runtime images/data may consume substantial disk. Local tasks must have instruction.md, task.toml, environment/ and tests/.',
        resources='Docker CPU/RAM limits are configurable. Container images and input data use additional disk outside the export budget. Model inference runs separately; start with one task.'))
