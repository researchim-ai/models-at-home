"""Training task pools. Recipe/verifier capabilities are explicit, not inferred from titles."""
SOURCES=[]
def add(id,name,repo,recipe,domain,subset='default',verifier='external',columns=None,**extra):
    SOURCES.append(dict(id=id,name=name,repo=repo,recipe=recipe,domain=domain,category='tasks',subset=subset,split='train',schema='rl_tasks',target='tasks',license=extra.pop('license','Review upstream card and constituent licenses'),has_traces=False,rl_source=True,native_verifier=verifier!='external',verifier=verifier,description='RL training tasks: '+domain+'. Preserves source targets/checks as task specifications, without copying reference solutions into assistant completions. '+('Built-in conservative final-answer checking; it is not a general semantic proof checker.' if verifier!='external' else 'Generate unscored answer candidates or connect an upstream environment/verifier collector for scored trajectories.'),**({'read_columns':columns} if columns else {}),**extra))
add('rl-dapo','DAPO Math 17K','BytedTsinghua-SIA/DAPO-Math-17k','dapo','math',verifier='final_answer',parquet_files=['data/dapo-math-17k.parquet'],license='Apache-2.0')
add('rl-deepmath','DeepMath 103K','zwhe99/DeepMath-103K','qa','math',verifier='final_answer',columns=['question','final_answer','difficulty','topic'],license='MIT')
add('rl-deepscaler','DeepScaleR Preview','agentica-org/DeepScaleR-Preview-Dataset','problem_answer','math',verifier='final_answer',parquet=False,json_array_files=['deepscaler.json'],license='MIT')
add('rl-bigmath','Big-Math RL Verified','SynthLabsAI/Big-Math-RL-Verified','bigmath','math',verifier='final_answer',license='Apache-2.0',requires_access=True)
add('rl-polaris','Polaris 53K','POLARIS-Project/Polaris-Dataset-53K','problem_answer','math',verifier='final_answer',parquet=False,json_files=['polaris-data-53K.jsonl'],license='Apache-2.0')
add('rl-numina','NuminaMath · train prompts','AI-MO/NuminaMath-CoT','numina','math',verifier='final_answer',columns=['problem','solution','source'],license='Apache-2.0')
add('rl-gsm8k','GSM8K · train','openai/gsm8k','gsm8k','math',subset='main',verifier='final_answer',license='MIT')
for subset,label in [('default','all'),('algebra','algebra'),('geometry','geometry'),('number_theory','number theory'),('counting_and_probability','counting and probability'),('prealgebra','prealgebra'),('precalculus','precalculus'),('intermediate_algebra','intermediate algebra')]:
    add('rl-math-'+subset.replace('_','-'),'MATH · train · '+label,'DigitalLearningGmbH/MATH-lighteval','math_solution','math',subset=subset,verifier='final_answer',license='MIT')
add('rl-countdown','Countdown · use each number once','Jiayi-Pan/Countdown-Tasks-3to4','countdown','arithmetic',verifier='countdown')
for subset in ['math','science','logic','code']:
    add('rl-intellect3-'+subset,'INTELLECT-3 RL · '+subset,'PrimeIntellect/INTELLECT-3-RL','intellect','coding' if subset=='code' else subset,subset=subset,verifier='final_answer' if subset in ('math','science') else 'external')
add('rl-prime-code','Prime Intellect · verifiable coding','PrimeIntellect/verifiable-coding-problems','prime_code','coding',columns=['prompt','verification_info','metadata','problem_id','source','task_type'])
add('rl-taco','TACO · train','BAAI/TACO','apps','coding',subset='ALL',columns=['question','input_output','starter_code','difficulty','name'],license='Apache-2.0')
add('rl-apps','APPS · train','codeparrot/apps','apps','coding',subset='all',parquet=False,json_files=['train.jsonl'],license='MIT')
add('rl-codecontests','CodeContests · train','deepmind/code_contests','codecontests','coding',columns=['name','description','public_tests','private_tests','generated_tests','time_limit','memory_limit_bytes'],file_pattern='data/train-*.parquet',license='CC-BY-4.0')
add('rl-codeforces','Open R1 Codeforces · verifiable train','open-r1/codeforces','codeforces','coding',subset='verifiable',columns=['id','title','description','input_format','output_format','examples','official_tests','official_tests_complete','input_mode','generated_checker','time_limit','memory_limit'],license='CC-BY-4.0')
for subset in ['ARC-Challenge','ARC-Easy']:
    add('rl-'+subset.lower(),'ARC · '+subset+' · train','allenai/ai2_arc','arc','science',subset=subset,verifier='exact_label',license='CC-BY-SA-4.0')
add('rl-boolq','BoolQ · train','google/boolq','boolq','reading',verifier='exact_label',license='CC-BY-SA-3.0')
add('rl-hotpotqa','HotpotQA · grounded train questions','hotpotqa/hotpot_qa','hotpot','reading',subset='distractor',verifier='exact_text',columns=['id','question','answer','context','type','level'],license='CC-BY-SA-4.0')
add('rl-reverse-text','Reverse Text RL','PrimeIntellect/Reverse-Text-RL','reverse','text',verifier='exact_text',license='MIT')
add('rl-geometry3k','Geometry3K · visual train tasks','hiyouga/geometry3k','geometry','vision',verifier='final_answer',modality='vlm',license='MIT')
add('rl-chartqa','ChartQA · visual train tasks','HuggingFaceM4/ChartQA','chartqa','vision',verifier='exact_text',modality='vlm',license='GPL-3.0')
for id,label,repo,file in [('rl-nemotron-instructions','instruction following','nvidia/Nemotron-RL-instruction_following','instruction_following.jsonl'),('rl-nemotron-calendar','calendar scheduling','nvidia/Nemotron-RL-agent-calendar_scheduling','train.jsonl'),('rl-nemotron-reasoninggym','ReasoningGym','nvidia/Nemotron-RL-ReasoningGym-v1','data/train.jsonl')]:
    add(id,'Nemotron RL · '+label,repo,'responses','agents',parquet=False,json_files=[file])
add('rl-openthoughts-envs','OpenThoughts-Agent RL · task bundles','open-thoughts/OpenThoughts-Agent-v1-RL','task_bundle','terminal',parquet_files=['tasks.parquet'])
for env in ['alfworld','babyai','lmrlgym_maze','lmrlgym_wordle','sciworld','searchqa','sqlgym','textcraft','tool_movie','tool_todo','tool_weather','webarena','webshop']:
    add('rl-agentgym-'+env,'AgentGym RL · '+env,'AgentGym/AgentGym-RL-Data-ID','agentgym','agents',subset=env,parquet=False,json_array_files=['train/'+env+'_train.json'],row_kind='task_id',license='CC-BY-NC-4.0',native_candidates=False)

# Observed compressed first selected row-group costs, not estimates of one JSONL task.
for source in SOURCES:
    cost={'rl-dapo':175169436,'rl-taco':125472965,'rl-codeforces':319072445}.get(source['id'])
    if cost:source['scale']=f'Large Parquet first row group: about {cost/1000000:.0f} MB at checked revision; small exports may still read this much'
