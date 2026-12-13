"""Service, browser and evaluation adapters with explicit external prerequisites."""
PROFILES=[
 dict(id='agentevolver',name='AgentEvolver · EnvService',category='tools',source='https://github.com/modelscope/AgentEvolver',
      description='Generate policy trajectories through the official EnvService create/step/evaluate/release protocol. Task synthesis remains an upstream preparation step.',
      runner='sdk',target='llm',module=None,markers=[],options={'service_url':'http://127.0.0.1:8080','env_type':'appworld','split':'train'},
      setup_note='Start the official AgentEvolver EnvService with prepared training tasks, then set service_url. Studio uses public state messages only and calls the service evaluator. It does not start task-synthesis campaigns or download AppWorld databases.',
      resources='EnvService and its underlying environments run separately; policy inference uses your endpoint. Released instances are cleaned up after each attempt.'),
 dict(id='workarena',name='WorkArena · browser workflows',category='vision',source='https://github.com/ServiceNow/WorkArena',
      description='Screenshot-based BrowserGym actions in an explicitly configured ServiceNow instance. Evaluation traces only; no automatic training handoff.',
      runner='sdk',target='vlm',module='browsergym.workarena',markers=[],options={'task_id':''},
      setup_note='Use the shared Studio constraints when installing browsergym-workarena==0.5.3 Pillow; playwright install chromium. Configure SNOW_INSTANCE_URL, SNOW_INSTANCE_UNAME and SNOW_INSTANCE_PWD in the backend environment. Choose the official task get_task_id() value. Studio does not fetch shared instance credentials, call the oracle, or infer a training split for this benchmark.',
      resources='Chromium and a dedicated ServiceNow instance are required. Model endpoint must accept images. Browser observations keep their original coordinates.'),
 dict(id='agentdojo',name='AgentDojo · tool-agent evaluation',category='tools',source='https://github.com/ethz-spylab/agentdojo',
      description='Run tool tasks and their real utility/security checks. Optional explicit injection fixtures; evaluation traces remain outside training datasets.',
      runner='sdk',target='llm',module='agentdojo',markers=[],options={'suite':'workspace','benchmark_version':'v1.2.2','task_id':'','injection_task_id':'','injections_file':''},
      setup_note='Use the shared Studio constraints when installing agentdojo==0.1.35 Pillow. Select a suite and optional user_task ID. A clean baseline does not measure injection resistance; supply both an injection_task_id and a JSON object mapping upstream injection placeholders to payloads to evaluate an attack. Ground-truth solutions and private environments are never sent to the policy.',
      resources='The simulator runs on CPU; model inference is separate. The episode records task utility and attack success separately, with no automatic SFT export.'),
]
IDS={p['id'] for p in PROFILES}


def options(identifier,value):
 import json
 from .research_runtime import policy_url
 spec=next(p for p in PROFILES if p['id']==identifier)
 try:data=json.loads(value)
 except ValueError as e:raise ValueError('Environment options must be a JSON object') from e
 if not isinstance(data,dict) or set(data)-set(spec['options']):raise ValueError('Unknown options for '+identifier)
 result={**spec['options'],**data}
 if any(not isinstance(v,str) or len(v)>2000 or '\x00' in v for v in result.values()):raise ValueError('Environment options must be strings')
 if identifier=='agentevolver':
  policy_url(result['service_url'])
  if result['env_type'] not in ('appworld','webshop','bfcl','alfworld'):raise ValueError('Choose an upstream supported env_type')
  if result['split']!='train':raise ValueError('AgentEvolver collection selects train only')
 if identifier=='agentdojo':
  if result['suite'] not in ('workspace','slack','travel','banking'):raise ValueError('Unknown AgentDojo suite')
  if result['benchmark_version'] not in ('v1','v1.1','v1.1.1','v1.1.2','v1.2','v1.2.1','v1.2.2'):raise ValueError('Unknown AgentDojo benchmark version')
  if bool(result['injection_task_id'])!=bool(result['injections_file']):raise ValueError('Choose both injection_task_id and injections_file, or neither for a clean baseline')
 return result
