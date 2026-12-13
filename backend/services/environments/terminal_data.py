"""Terminal-agent training releases; evaluation benchmarks are not SFT sources."""
SOURCES=[]
for subset,label in [('skill_based_easy','basic terminal skills'),('skill_based_medium','intermediate terminal skills'),('skill_based_mixed','mixed terminal skills'),('dataset_adapters','code, math and SWE adapters')]:
    SOURCES.append(dict(id='nemotron-terminal-'+subset.replace('_','-'),name='Nemotron Terminal · '+label,category='terminal',repo='nvidia/Nemotron-Terminal-Corpus',subset=subset,split='train',schema='terminal_trace',target='llm',license='CC-BY-4.0',teacher='Recorded per trajectory (model field)',has_traces=True,read_columns=['conversations','agent','model','model_provider','date','task','episode','run_id','trial_name','enable_thinking','source'],description='Multi-turn terminal commands and observed output from the official training corpus. Preserves entire action JSON and source metadata; no local execution or per-trajectory success score is assumed. Parquet column chunks can be much larger than the selected sample.'))
SOURCES[-1]['scale']='Large Parquet row groups: approximately 0.85–3.04 GB at checked revision'
SOURCES.extend([
    dict(id='openthoughts-agent-sft',name='OpenThoughts-Agent v1 · terminal SFT',category='terminal',repo='open-thoughts/OpenThoughts-Agent-v1-SFT',subset='default',split='train',schema='terminal_trace',target='llm',license='Apache-2.0',teacher='Recorded per trajectory (model field)',scale='Approximately 15.2K source trajectories (upstream)',has_traces=True,parquet_files=['data/train-00000-of-00001.parquet'],read_columns=['conversations','agent','model','model_provider','date','task','episode','run_id','trial_name'],description='Official terminal-agent training demonstrations with command batches and feedback. Imports actions as text, keeps attempts at the same task in one split, and does not re-execute commands or assume a local verifier pass.'),
    dict(id='nemotron-terminal-pivot',name='Nemotron Terminal Pivot · next-action targets',category='terminal',repo='nvidia/Nemotron-RL-Agentic-Terminal-Pivot-v1',subset='default',split='train',schema='terminal_pivot',target='llm',license='CC-BY-4.0',teacher='Recorded per row (upstream GLM-5.1 release)',has_traces=True,parquet=False,json_files=['atcb_terminal_pivot_release_final_v2.jsonl'],description='Terminal decision-point examples: previous context plus an expected next action. SFT export trains only that next action, not earlier context turns. Upstream uses these with NeMo Gym terminus_judge; downloading does not connect that live reward server.'),
])


def normalize(row,schema,c):
    from .agent_data import conversation,pair,text
    source=c.get('_source') or {}
    collection=source.get('repo','terminal')
    if schema=='terminal_trace':
        task=row.get('task')
        if not isinstance(task,str) or not task.strip():raise ValueError('Terminal traces need a stable source task ID')
        result=conversation(row.get('conversations'),trace_mode=c.get('trace_mode','preserve'))
        meta={'collection':collection,'source_task':task,'teacher':row.get('model'),'agent':row.get('agent'),'model_provider':row.get('model_provider'),'episode':row.get('episode'),'run_id':row.get('run_id'),'trial_name':row.get('trial_name'),'source_dataset':row.get('source'),'per_response_verified':False,'locally_executed':False}
    else:
        task=row.get('task_name');params=row.get('responses_create_params');answer=row.get('expected_answer')
        if not isinstance(task,str) or not task.strip() or not isinstance(params,dict) or not isinstance(params.get('input'),list) or not params['input'] or not isinstance(answer,str) or not answer.strip():
            raise ValueError('Expected terminal pivot task_name, nonempty input context and expected_answer')
        # Keep earlier assistant/tool turns as context only. They are not additional targets.
        prompt='Terminal interaction context (JSON):\n'+text(params['input'])
        if params.get('instructions'):prompt='System instructions:\n'+text(params['instructions'])+'\n\n'+prompt
        if params.get('tools'):prompt+='\nAvailable tools (JSON):\n'+text(params['tools'])
        result=[pair(prompt,answer,c.get('trace_mode','preserve'))]
        original=row.get('metadata') or {}
        if not isinstance(original,dict):raise ValueError('Terminal pivot metadata must be an object')
        meta={'collection':collection,'source_task':task,'teacher':original.get('teacher_model'),'source_trajectory_uid':original.get('source_trajectory_uid'),'pivot_agent_turn_index':original.get('pivot_agent_turn_index'),'uuid':row.get('uuid'),'tool_name':row.get('tool_name'),'agent_ref':row.get('agent_ref'),'training_unit':'next_action','per_response_verified':False,'locally_executed':False,'live_judge_connected':False}
    for item in result:
        item['task_id']=collection+':'+task
        item['trace_metadata']=meta
    return result
