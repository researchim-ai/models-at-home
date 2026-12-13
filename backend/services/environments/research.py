"""Dispatch SDK rollouts or a bounded upstream process into the shared data library."""
import json
from pathlib import Path
import sys
from .research_profiles import profile
from .research_runtime import options


def command(c):
    spec=profile(c['environment_profile']);opts=options(spec['id'],c['research_options'])
    root=Path(c.get('collector_cwd','')).expanduser().resolve()
    python=sys.executable
    if spec['runner']=='synthesis':
        script=next((root/name for name in ('graph_synth.py','graph_syth.py') if (root/name).is_file()),None)
        if script is None:raise ValueError('Agent-World graph synthesis script is missing from the selected repository')
        return [python,str(script),'--env_dir',str(root/'environment_mix'),'--out','{output_dir}/references.json',
                '--api_base','{policy_url}','--model','{policy_model}','--target','{episodes}',
                '--workers',str(opts['workers']),'--chains',str(opts['chains']),'--attempts',str(opts['attempts']),
                '--min_steps','2','--max_steps',str(min(8,c['rollout_steps'])),'--seed','{seed}'], 'references.json'
    return json.loads(c['collector_argv']), c['collector_export']


def rows(c, output, cancelled=lambda:False):
    spec=profile(c['environment_profile'])
    if spec['runner']=='sdk':
        from .research_rollouts import rollouts
        yield from rollouts(c,output,cancelled)
        return
    from .external_collector import rows as collector_rows
    argv,export=command(c)
    config={**c,'collector_argv':json.dumps(argv),'collector_export':export,'import_format':'research'}
    yield from collector_rows(config,output,cancelled)
