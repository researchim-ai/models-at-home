"""Owned dataset browsing and a bounded merge with global split isolation."""
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from PIL import Image
from backend.paths import safe_id,atomic_json


def owned_dataset(root,identifier):
    root=Path(root).resolve();run=safe_id(root/'.runs',identifier)
    config=json.loads((run/'config.json').read_text())
    metrics=json.loads((run/'metrics.json').read_text())
    if config.get('stage')!='environment_data' or metrics.get('status')!='completed':raise ValueError('Select a completed agent dataset')
    folder=safe_id(root/'datasets/agent-data',identifier)
    result=json.loads((folder/'result.json').read_text())
    return folder,result


def split_file(folder,result,split):
    path=Path(result.get(split+'_path') or folder/(split+'.jsonl')).resolve()
    if not path.is_relative_to(folder.resolve()) or path.suffix!='.jsonl':raise ValueError('Dataset file escapes its owned directory')
    return path


def records(path):
    if not path.is_file():return
    with path.open(encoding='utf-8') as handle:
        for index,line in enumerate(iter(lambda:handle.readline(4_000_001),'')):
            if len(line)>4_000_000:raise ValueError('Dataset line exceeds 4 MB')
            if line.strip():
                row=json.loads(line)
                if not isinstance(row,dict):raise ValueError('Expected a dataset record object')
                yield index,row


def browse(folder,result,split='train',offset=0,limit=10,search=''):
    found=[];next_offset=offset;scanned=0;scanned_bytes=0;has_more=False
    for index,row in records(split_file(folder,result,split)):
        if index<offset:continue
        if len(found)>=limit or scanned>=10000 or scanned_bytes>=16*2**20:
            has_more=True;break
        scanned+=1;next_offset=index+1
        haystack=json.dumps(row,ensure_ascii=False);scanned_bytes+=len(haystack.encode())
        if search.casefold() not in haystack.casefold():continue
        preview={key:row[key] for key in ('trace_metadata','environment_metadata','dataset_lineage','verification','source_group','task_metadata') if key in row}
        for key,value in list(preview.items()):
            encoded=json.dumps(value,ensure_ascii=False)
            if len(encoded)>8192:preview[key]={'preview':encoded[:8192],'shortened':True}
        for key in ('prompt','response'):
            value=row.get(key,'');preview[key]=value[:4000] if isinstance(value,str) else str(value)[:4000]
        preview['has_task']='task_spec' in row
        if preview['has_task']:preview['response']='RL task specification; no assistant completion'
        preview['has_image']=bool(row.get('image'))
        if 'chosen' in row:preview['response']='Preference pair: chosen / rejected'
        found.append({'index':index,'preview':preview,'characters':len(haystack),'shortened':len(str(row.get('prompt','')))>4000 or len(str(row.get('response','')))>4000})
    return {'rows':found,'next_offset':next_offset,'has_more':has_more,'scanned':scanned,'counts':result['counts']}


def merge(c,output,metrics,cancelled=lambda:False):
    root=Path(c['workspace_root']).resolve();metrics=Path(metrics);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    budget=c['max_export_mb']*2**20
    if shutil.disk_usage(output).free<budget*3:raise ValueError('Need three times the export budget free for merge staging')
    sources=[];target=None;metadata_bytes=0
    for identifier in c['source_runs']:
        folder,result=owned_dataset(root,identifier)
        if target and target!=result['target']:raise ValueError('LLM, VLM, preference and RL-task formats must be merged separately')
        target=result['target'];sources.append((identifier,folder,result))
        manifest=folder/'manifest.json'
        snapshot=json.loads(manifest.read_text()) if manifest.is_file() else result
        bundle=output/'sources'/identifier
        snapshot_path=bundle/'manifest.json'
        atomic_json(snapshot_path,snapshot)
        metadata_bytes+=snapshot_path.stat().st_size
        previous=folder/'sources'
        if previous.is_dir():
            for file in previous.rglob('*.json'):
                if file.is_symlink() or not file.resolve().is_relative_to(previous.resolve()):raise ValueError('Source manifest snapshot escapes its directory')
                metadata_bytes+=file.stat().st_size
                if metadata_bytes>budget:raise ValueError('Source manifest history exceeds selected export budget')
                destination=bundle/'sources'/file.relative_to(previous)
                destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(file,destination)
        if metadata_bytes>budget:raise ValueError('Source manifests exceed selected export budget')
    selected_train=None;sampling={}
    if c.get('source_weights'):
        import random
        weights=c['source_weights'];total=sum(weights.values());requested=c['train_samples']
        quotas={identifier:int(requested*weights[identifier]/total) for identifier,_,_ in sources}
        remainder=requested-sum(quotas.values())
        order=sorted(quotas,key=lambda key:(-(requested*weights[key]/total-quotas[key]),key))
        for identifier in order[:remainder]:quotas[identifier]+=1
        selected_train={};input_count=0
        for identifier,folder,result in sources:
            available=0
            for index,row in records(split_file(folder,result,'train')):
                if cancelled():return {'stopped':True,'counts':{'train':0,'validation':0},'target':target}
                available+=1;input_count+=1
                if input_count>200000:raise ValueError('At most 200,000 input training records per weighted sample')
            count=min(available,quotas[identifier]);seed=int(hashlib.sha256((str(c['seed'])+identifier).encode()).hexdigest()[:16],16)
            rng=random.Random(seed);selected_train[identifier]=set(rng.sample(range(available),count))
            sampling[identifier]={'requested':quotas[identifier],'available':available,'selected':count,'weight':weights[identifier]}
    parent={};validation=set();prompt_groups={}
    def find(group):
        parent.setdefault(group,group)
        while parent[group]!=group:parent[group]=parent[parent[group]];group=parent[group]
        return group
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[max(a,b)]=min(a,b)
    db=sqlite3.connect(output/'merge-staging.sqlite3')
    db.execute('CREATE TABLE examples (identity TEXT PRIMARY KEY, group_id TEXT, payload TEXT)')
    db.execute('CREATE TABLE origins (identity TEXT, source_run TEXT, source_split TEXT, source_index INTEGER, metadata TEXT)')
    scanned=duplicates=staged=origin_bytes=0;image_bytes=metadata_bytes
    try:
        for identifier,folder,result in sources:
            for split in ('train','validation'):
                for index,row in records(split_file(folder,result,split)):
                    if selected_train is not None and split=='train' and index not in selected_train[identifier]:continue
                    if cancelled():return {'stopped':True,'counts':{'train':0,'validation':0},'target':target}
                    scanned+=1
                    if scanned>200000:raise ValueError('At most 200,000 input examples per merge; combine smaller selections')
                    group=str(row.get('source_group') or hashlib.sha256(str(row.get('prompt',row.get('chosen'))).encode()).hexdigest());find(group)
                    if split=='validation':validation.add(group)
                    if target=='vlm' or (target=='tasks' and row.get('image')):
                        image=Path(row.get('image','')).expanduser().resolve()
                        # Prepared records may reference another Studio dataset (e.g. a previous merge).
                        if not image.is_file() or not image.is_relative_to((root/'datasets').resolve()):raise ValueError('VLM image must exist inside the workspace datasets directory')
                        if image.stat().st_size>16*2**20:raise ValueError('Image exceeds 16 MiB')
                        digest=hashlib.sha256(image.read_bytes()).hexdigest();dest=output/'images'/(digest+'.png')
                        if not dest.exists():
                            dest.parent.mkdir(exist_ok=True)
                            with Image.open(image) as im:
                                if im.width*im.height>16000000:raise ValueError('Image exceeds 16 megapixels')
                                im.convert('RGB').save(dest)
                            image_bytes+=dest.stat().st_size
                        row={**row,'image':str(dest)}
                    payload={key:value for key,value in row.items() if key not in ('source_group','dataset_lineage')}
                    content={key:payload[key] for key in ('prompt','response','messages','chosen','rejected','image','task_spec') if key in payload}
                    identity=hashlib.sha256(json.dumps(content,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
                    # Same prompt/image, different answers must not leak between splits.
                    question=json.dumps({'prompt':row.get('prompt'), 'image':row.get('image')},sort_keys=True,ensure_ascii=False)
                    if row.get('prompt'):
                        qhash=hashlib.sha256(question.encode()).hexdigest()
                        if qhash in prompt_groups:union(group,prompt_groups[qhash])
                        else:prompt_groups[qhash]=group
                    existing=db.execute('SELECT group_id FROM examples WHERE identity=?',(identity,)).fetchone()
                    if existing:duplicates+=1;union(group,existing[0])
                    else:
                        encoded=json.dumps(payload,ensure_ascii=False,allow_nan=False);staged+=len(encoded.encode())+1
                        db.execute('INSERT INTO examples VALUES (?,?,?)',(identity,group,encoded))
                    origin=json.dumps({key:row[key] for key in ('trace_metadata','environment_metadata','verification','dataset_lineage') if key in row},ensure_ascii=False,allow_nan=False)
                    origin_bytes+=len(origin.encode())+128
                    if staged+origin_bytes+image_bytes>budget*2:raise ValueError('Merge staging and source metadata exceed twice the export budget')
                    db.execute('INSERT INTO origins VALUES (?,?,?,?,?)',(identity,identifier,split,index,origin))
                    if staged+image_bytes>budget:raise ValueError('Merged examples exceed selected export budget')
                    if scanned%100==0:
                        db.commit();atomic_json(metrics,{'status':'running','stage':'environment_data','scanned':scanned,'duplicates':duplicates})
        db.commit();validation_roots={find(group) for group in validation};counts={'train':0,'validation':0};used=image_bytes
        paths={split:output/(split+'.jsonl') for split in counts}
        with paths['train'].open('x',encoding='utf-8') as train,paths['validation'].open('x',encoding='utf-8') as val:
            for identity,group,encoded in db.execute('SELECT identity,group_id,payload FROM examples ORDER BY identity'):
                if cancelled():return {'stopped':True,'counts':counts,'target':target}
                group=find(group)
                if c['split_policy']=='preserve':split='validation' if group in validation_roots else 'train'
                else:split='validation' if int(hashlib.sha256(f"{c['seed']}:{group}".encode()).hexdigest()[:8],16)/2**32<c['validation_fraction'] else 'train'
                row=json.loads(encoded);row['source_group']=group
                row['dataset_lineage']=[{'run_id':rid,'split':sp,'index':idx,'metadata':json.loads(meta)} for rid,sp,idx,meta in db.execute('SELECT source_run,source_split,source_index,metadata FROM origins WHERE identity=?',(identity,))]
                line=json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n'
                if len(line.encode())>4_000_000:raise ValueError('Merged record and lineage exceed 4 MB')
                used+=len(line.encode())
                if used>budget:raise ValueError('Merged examples and provenance exceed selected export budget')
                (train if split=='train' else val).write(line);counts[split]+=1
        if not counts['train']:raise ValueError('No train examples remain. Validation overlap moved entire groups to validation; review the sources or explicitly choose a new split.')
        result={'sampling':sampling,'target':target,'counts':counts,'scanned':scanned,'invalid':0,'filtered':0,'duplicates':duplicates,'train_path':str(paths['train']),'validation_path':str(paths['validation']) if counts['validation'] else '', 'revision':None,'preview':[],'diagnostics':[],'stopped':False,'source_runs':c['source_runs'],'notes':'Exact training-content duplicates removed. Entire connected task/prompt/image groups stay in one split. Preserve mode gives validation priority on overlap. Near-duplicate/benchmark contamination is not detected.'}
        if target=='tasks':
            caps=[result.get('task_capabilities',{'native_candidates':True,'native_verified':False,'modalities':['llm']}) for _,_,result in sources]
            result['task_capabilities']={'native_candidates':all(cap['native_candidates'] for cap in caps),'native_verified':all(cap['native_verified'] for cap in caps),'modalities':sorted({mode for cap in caps for mode in cap['modalities']})}
        atomic_json(output/'manifest.json',{**result,'config':c,'format':'mah_agent_mix_v1','sources':[{'run_id':rid,'revision':res.get('revision'),'source':res.get('source'),'source_runs':res.get('source_runs'),'manifest_snapshot':'sources/'+rid+'/manifest.json','notes':res.get('notes')} for rid,_,res in sources]})
        return result
    finally:
        db.close();(output/'merge-staging.sqlite3').unlink(missing_ok=True)
