"""Bounded evaluation: model generation, teacher-forced NLL, and paired predictions."""
import base64
from collections import Counter,defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import re
import time
import unicodedata
from PIL import Image
from .inventory import read


def text_score(prediction,reference):
    def norm(text):return ' '.join(unicodedata.normalize('NFKC',text).casefold().split())
    p,r=norm(prediction),norm(reference)
    # Unicode words; punctuation cannot turn a substring into a correct answer.
    left,right=Counter(re.findall(r'\w+',p)),Counter(re.findall(r'\w+',r))
    common=sum((left&right).values());a,b=sum(left.values()),sum(right.values())
    f1=2*common/(a+b) if a+b else float(p==r)
    return {'exact_match':float(p==r),'token_f1':f1}


def rows(path,limit):
    path=Path(path).expanduser().resolve()
    if not path.is_file() or path.suffix.lower()!='.jsonl':raise ValueError('Choose an existing JSONL evaluation file')
    with path.open(encoding='utf-8') as handle:
        for index in range(limit):
            line=handle.readline(2_000_001)
            if not line:break
            if len(line)>2_000_000:raise ValueError('Evaluation row exceeds 2 MB')
            row=json.loads(line)
            if not isinstance(row,dict):raise ValueError('Evaluation rows must be objects')
            yield index,row


def image_path(dataset,value):
    if not isinstance(value,str) or not value:raise ValueError('Image path is required')
    root=Path(dataset).expanduser().resolve().parent;p=Path(value).expanduser()
    if not p.is_absolute():p=root/p
    if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(root):raise ValueError('Evaluation images must be regular files inside the JSONL directory; bundle referenced assets with the evaluation file')
    # Dataset rows cannot cause reads outside their selected asset directory; URLs are not fetched.
    if p.stat().st_size>32*2**20:raise ValueError('Image file exceeds 32 MiB')
    with Image.open(p) as im:
        if im.width*im.height>16_000_000:raise ValueError('Image exceeds 16 megapixels')
        return im.convert('RGB').copy()


def paired_image(row,dataset):
    import numpy as np
    a=image_path(dataset,row.get('prediction_image'));b=image_path(dataset,row.get('reference_image'))
    if a.size!=b.size:raise ValueError('Paired images must have identical dimensions; no automatic resize is applied')
    if row.get('prediction_seed') is not None and row.get('reference_seed') is not None and row['prediction_seed']!=row['reference_seed']:
        raise ValueError('Paired generation seeds differ')
    delta=(np.asarray(a,dtype=np.float32)-np.asarray(b,dtype=np.float32))/255
    mse=float(np.mean(delta**2));mae=float(np.mean(np.abs(delta)))
    return {'pixel_mse':mse,'pixel_mae':mae,'psnr_db':10*math.log10(1/mse) if mse else None,'identical':mse==0}


def paired_action(row):
    import numpy as np
    a=np.asarray(row['prediction'],dtype=float);b=np.asarray(row['reference'],dtype=float)
    if a.shape!=b.shape or a.ndim not in (1,2) or a.size==0:raise ValueError('Action arrays must have matching nonempty [dimensions] or [horizon, dimensions] shapes')
    if a.size>65536 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Action arrays must be finite and bounded in size')
    if a.ndim==1:a=a[None,:];b=b[None,:]
    mask=np.asarray(row.get('action_mask',[1]*a.shape[0]))
    if mask.shape!=(a.shape[0],) or not np.isin(mask,[0,1]).all() or not mask.any():raise ValueError('Action mask must select at least one horizon step')
    d=a[mask.astype(bool)]-b[mask.astype(bool)]
    return {'action_mae':float(np.abs(d).mean()),'action_rmse':float(np.sqrt(np.square(d).mean())),
            'mae_per_dimension':np.abs(d).mean(0).tolist(),'mae_per_horizon':[float(np.abs(a[i]-b[i]).mean()) if mask[i] else None for i in range(a.shape[0])]}


def public_prompt(row):
    prompt=row.get('prompt') or row.get('instruction')
    if isinstance(prompt,str) and prompt.strip():return prompt
    messages=row.get('messages')
    if isinstance(messages,list):
        # Drop the reference assistant response, retaining prior dialogue context.
        last=max((i for i,m in enumerate(messages) if m.get('role')=='user'),default=-1)
        if last>=0:return '\n\n'.join(str(m.get('role','user')).upper()+': '+str(m.get('content','')) for m in messages[:last+1])
    raise ValueError('A public prompt/instruction is required')


def reference(row):
    value=row.get('reference',row.get('answer',row.get('response')))
    if value is None and isinstance(row.get('messages'),list) and row['messages'] and row['messages'][-1].get('role')=='assistant':value=row['messages'][-1].get('content')
    if isinstance(value,str):return [value]
    if isinstance(value,list) and value and all(isinstance(v,str) for v in value):return value
    raise ValueError('Supply a text reference, answer, response or a list of accepted references')


def evaluate(c,output,progress,cancelled):
    mode=c['mode'];models={};report=[];aggregate=defaultdict(list);paired_diffs=defaultdict(list);horizon=defaultdict(list);total_nll=0.;total_tokens=0;started=time.monotonic()
    if mode in ('local','perplexity'):
        from .model_io import load
        models['local']=load(c)
    source=Path(c['dataset_path']).expanduser().resolve()
    source_hash=hashlib.sha256()
    with source.open('rb') as handle:
        for part in iter(lambda:handle.read(1024*1024),b''):source_hash.update(part)
    path=output/'records.jsonl'
    with path.open('x',encoding='utf-8') as handle:
        for index,row in rows(source,c['limit']):
            if cancelled():break
            if time.monotonic()-started>c['timeout_seconds']:raise ValueError('Evaluation exceeded its wall-time budget')
            record={'index':index,'id':str(row.get('id',row.get('task_id',index))),'scores':{},'outputs':{}}
            if mode=='perplexity':
                import torch
                from .model_io import encode
                model,tok,device=models['local'];text=row.get('text')
                if not isinstance(text,str):raise ValueError('Perplexity evaluation requires an explicit text column')
                ids=encode(tok,text,c['context_tokens'])
                if len(ids)<2:raise ValueError('Perplexity needs at least two tokens')
                tensor=torch.tensor([ids],device=device)
                with torch.inference_mode():
                    logits=model(input_ids=tensor).logits[:,:-1].float()
                    loss=torch.nn.functional.cross_entropy(logits.reshape(-1,logits.shape[-1]),tensor[:,1:].reshape(-1),reduction='sum')
                nll=float(loss);count=len(ids)-1;total_nll+=nll;total_tokens+=count
                record['scores']['local']={'mean_nll':nll/count,'predicted_tokens':count}
            elif c['modality'] in ('image','world'):
                record['scores']['paired']=paired_image(row,str(source))
                if index<20:
                    previews=output/'previews';previews.mkdir(exist_ok=True)
                    for side in ('prediction','reference'):
                        preview=image_path(str(source),row[side+'_image']);preview.thumbnail((512,512));preview.save(previews/(str(index)+'-'+side+'.png'))
                    record['has_image_preview']=True
                if c['modality']=='world':
                    step=row.get('step')
                    if type(step) is not int or step<0:raise ValueError('World-model pairs need a nonnegative integer step')
                    record['step']=step;record['episode_id']=str(row.get('episode_id','unspecified'));horizon[step].append(record['scores']['paired']['pixel_mse'])
            elif c['modality']=='action':record['scores']['paired']=paired_action(row)
            else:
                refs=reference(row)
                if mode=='predictions':candidates={'prediction':row.get('prediction')}
                else:
                    prompt=public_prompt(row);record['prompt']=prompt
                    candidates={}
                    if mode=='endpoint':
                        from backend.services.environments.research_rollouts import policy
                        image=image_path(str(source),row['image']) if c['modality']=='vlm' else None
                        for name,server in [('A',c['endpoint_a']),('B',c.get('endpoint_b'))]:
                            if not server:continue
                            if cancelled():break
                            start=time.monotonic()
                            answer=policy({'policy_url':server['url'],'policy_model':server['model'],'policy_tokens':c['max_new_tokens']},[{'role':'user','content':prompt}],image=image,temperature=0,seed=c['seed'])
                            candidates[name]=answer;record.setdefault('latency_seconds',{})[name]=time.monotonic()-start
                    else:
                        if c['modality']=='vlm':raise ValueError('Local text models cannot evaluate VLM inputs; choose an image-capable endpoint')
                        import torch
                        from .model_io import encode
                        model,tok,device=models['local'];ids=encode(tok,prompt,c['context_tokens']);tensor=torch.tensor([ids],device=device)
                        with torch.inference_mode():
                            for _ in range(c['max_new_tokens']):
                                if cancelled():break
                                if time.monotonic()-started>c['timeout_seconds']:raise ValueError('Evaluation exceeded its wall-time budget')
                                if tensor.shape[1]>=c['context_tokens']:break
                                next_id=model(input_ids=tensor).logits[:,-1].argmax(-1,keepdim=True)
                                tensor=torch.cat([tensor,next_id],dim=1)
                                if getattr(tok,'eos_token_id',None) is not None and int(next_id)==tok.eos_token_id:break
                        candidates['local']=tok.decode(tensor[0,len(ids):].tolist(),skip_special_tokens=True)
                record['references']=refs
                for name,answer in candidates.items():
                    if not isinstance(answer,str):raise ValueError('Text predictions must be strings')
                    score=max((text_score(answer,ref) for ref in refs),key=lambda x:(x['exact_match'],x['token_f1']))
                    record['outputs'][name]=answer;record['scores'][name]=score
            if mode=='endpoint' and c.get('endpoint_b') and 'A' in record['scores'] and 'B' in record['scores']:
                for metric in ('exact_match','token_f1'):paired_diffs[metric].append(record['scores']['B'][metric]-record['scores']['A'][metric])
            for name,scores in record['scores'].items():
                for metric,value in scores.items():
                    if isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value):aggregate[name+':'+metric].append(value)
            serialized=json.dumps(record,ensure_ascii=False,allow_nan=False)
            if len(serialized.encode())>4*2**20:raise ValueError('Evaluation record exceeds 4 MiB')
            handle.write(serialized+'\n');handle.flush()
            if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>c['max_export_mb']*2**20:raise ValueError('Evaluation output exceeds the selected budget')
            if len(report)<100:report.append(record)
            progress({'status':'running','completed_rows':index+1})
    if not aggregate and not cancelled():raise ValueError('No scored evaluation records')
    metrics={key:sum(values)/len(values) for key,values in aggregate.items()}
    if total_tokens:
        mean=total_nll/total_tokens;metrics={'local:mean_nll':mean,'local:perplexity':math.exp(mean) if mean<700 else None,'local:predicted_tokens':total_tokens}
    paired={}
    import random
    rng=random.Random(c['seed'])
    for metric,diffs in paired_diffs.items():
        if diffs:
            samples=sorted(sum(rng.choice(diffs) for _ in diffs)/len(diffs) for _ in range(500))
            paired[metric]={'delta_b_minus_a':sum(diffs)/len(diffs),'paired_rows':len(diffs),
                            'bootstrap_95_percent_interval':[samples[12],samples[487]],'bootstrap_resamples':500,'scope':'all evaluated pairs'}
    return {'metrics':metrics,'metric_sample_counts':{key:len(value) for key,value in aggregate.items()},'horizon_summary':[{'step':step,'pixel_mse':sum(values)/len(values),'pairs':len(values)} for step,values in sorted(horizon.items())],'paired_comparison':paired,'preview':report,'records_path':str(path),'dataset_sha256':source_hash.hexdigest(),
            'mode':mode,'modality':c['modality'],'evaluated_rows':sum(1 for _ in path.open()),'elapsed_seconds':time.monotonic()-started,
            'note':'Exact match/F1 are reference text checks, not semantic or code-execution graders. Image/world metrics measure paired reconstruction, not general perceptual quality or FID. Action errors do not establish environment task success. PSNR is null for identical images (infinite PSNR); finite PSNR means exclude those pairs and report their sample count. Perplexity is token-weighted and only comparable with the same tokenizer and evaluation corpus.'}
