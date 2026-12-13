"""Explicit generation protocols, overflow checks, and uncertainty for binary metrics."""
import hashlib
import json
import math
from .catalog import TASKS,VERSION,IFBENCH_COMMIT,LCB_COMMIT


def generation(c,task,upstream=None):
    kwargs=dict((upstream or {}).get('generation_kwargs') or {})
    if c.get('generation_policy','controlled')=='task':
        budget=kwargs.get('max_gen_toks') or TASKS[task]['recommended_generation_tokens'] or c['max_new_tokens']
    else:budget=c['max_new_tokens']
    kwargs['max_gen_toks']=budget
    if c.get('sampling','greedy')=='sample':kwargs.update(do_sample=True,temperature=c.get('temperature',.6),top_p=c.get('top_p',.95))
    else:kwargs.update(do_sample=False,temperature=0.0)
    return kwargs


def violations(c):
    issues=[]
    for key in c['tasks']:
        task=TASKS[key];budget=generation(c,key)['max_gen_toks'] if task['generation'] else 0
        if task['generation'] and budget>=c['context_tokens']:issues.append(f"{task['name']}: generation budget {budget} leaves no prompt room in context {c['context_tokens']}. Use a larger context or controlled budget.")
        if task['zero_shot_only'] and (c.get('num_fewshot') or 0)>0:issues.append(task['name']+': zero-shot is required; using test examples for few-shot would leak evaluation data.')
    return issues


def fingerprint(protocol,task_configs=None):
    return hashlib.sha256(json.dumps({'schema':2,'lm_eval':VERSION,'evalplus':'0.3.1','ifbench_commit':IFBENCH_COMMIT,'lcb_commit':LCB_COMMIT,'protocol':protocol,'task_configs':task_configs or {}},sort_keys=True,default=str).encode()).hexdigest()


def interval(value,n):
    if not n or not 0<=value<=1:return None
    z=1.95996398454;d=1+z*z/n;center=(value+z*z/(2*n))/d;half=z*math.sqrt(value*(1-value)/n+z*z/(4*n*n))/d
    return [max(0,center-half),min(1,center+half)]


def check_prompt(lm,text,kwargs,c,counters,generating=False,continuation=''):
    # Uses the actual tokenizer after chat formatting. Endpoint tokenizers require a separate adapter.
    count=len(lm.tok_encode(text+continuation))
    if continuation and hasattr(lm,'_encode_pair'):
        left,right=lm._encode_pair(text,continuation);count=max(0,len(left)+len(right)-1)
    budget=kwargs.get('max_gen_toks',0) if generating else 0
    if count+budget>c['context_tokens']:
        counters['context_overflows']+=1
        if c.get('overflow_policy','error')=='error':raise ValueError(f"Prompt ({count} tokens) + generation ({budget}) exceeds context ({c['context_tokens']}); no silent truncation allowed. Select a fitting protocol or explicitly allow truncation.")
