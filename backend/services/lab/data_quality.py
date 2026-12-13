"""Explicitly bounded data audit and immutable versions of owned datasets."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import shutil
from PIL import Image
from backend.paths import atomic_json
from backend.services.environments.library import records,owned_dataset,split_file


def canonical(value):return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
def digest(value):return hashlib.sha256(canonical(value).encode()).hexdigest()


def input_identity(row):
    if row.get('prompt'):return digest(row['prompt'])
    if isinstance(row.get('messages'),list):
        messages=row['messages'];last=max((i for i,m in enumerate(messages) if m.get('role')=='user'),default=-1)
        return digest(messages[:last+1])
    return digest(row.get('text',row.get('instruction',row.get('task_spec',row))))


def audit(c,output,progress,cancelled):
    paths={s:Path(c[s+'_path']).expanduser().resolve() for s in ('train','validation') if c.get(s+'_path')}
    if not paths:raise ValueError('Choose a training JSONL file')
    identities=defaultdict(set);inputs=defaultdict(set);groups=defaultdict(set);image_hashes=defaultdict(set)
    lengths=[];counts=Counter();duplicates=Counter();issues=[];bytes_read=0;partial=False
    for split,path in paths.items():
        if not path.is_file() or path.suffix!='.jsonl':raise ValueError('Choose existing JSONL split files')
        with path.open(encoding='utf-8') as handle:
            for index in range(c['max_records']):
                if cancelled():break
                line=handle.readline(4_000_001)
                if not line:break
                bytes_read+=len(line.encode());counts[split]+=1
                if bytes_read>c['max_export_mb']*2**20:partial=True;break
                if len(line)>4_000_000:raise ValueError('Dataset record exceeds 4 MB')
                try:
                    row=json.loads(line)
                    if not isinstance(row,dict):raise ValueError('Record must be an object')
                    if 'messages' in row and (not isinstance(row['messages'],list) or any(not isinstance(m,dict) or m.get('role') not in ('system','user','assistant','tool') or not isinstance(m.get('content'),str) for m in row['messages'])):raise ValueError('Expected text chat messages with valid roles')
                    identity=digest({k:row[k] for k in ('messages','prompt','response','chosen','rejected','text','image','task_spec') if k in row})
                    if identity in identities[split]:duplicates[split]+=1
                    identities[split].add(identity);inputs[split].add(input_identity(row))
                    if row.get('source_group'):groups[split].add(str(row['source_group']))
                    content=canonical(row.get('messages',row.get('text',str(row.get('prompt',''))+str(row.get('response','')))))
                    lengths.append(len(content));counts['characters']+=len(content)
                    if not any(row.get(k) for k in ('messages','text','prompt','instruction','task_spec')):raise ValueError('No text, messages or task input')
                    if 'messages' in row:
                        if not isinstance(row['messages'],list) or any(not isinstance(m,dict) or m.get('role') not in ('system','user','assistant','tool') or not isinstance(m.get('content'),str) for m in row['messages']):raise ValueError('Expected text chat messages with valid roles')
                    if row.get('image'):
                        p=Path(row['image']).expanduser();p=p if p.is_absolute() else path.parent/p
                        if not p.is_file() or p.is_symlink():raise ValueError('Image missing or not a regular file')
                        if p.stat().st_size>32*2**20:raise ValueError('Image exceeds 32 MiB')
                        with Image.open(p) as image:
                            if image.width*image.height>16_000_000:raise ValueError('Image exceeds 16 megapixels')
                            image=image.convert('RGB');key=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
                        image_hashes[split].add(key);counts['images']+=1
                    counts['valid']+=1
                except (ValueError,TypeError,OSError) as error:
                    counts['invalid']+=1
                    if len(issues)<100:issues.append({'split':split,'index':index,'error':str(error)})
                if index%100==0:progress({'status':'running','scanned':counts['train']+counts['validation']})
            else:partial=bool(handle.read(1)) or partial
    sorted_lengths=sorted(lengths)
    def quantile(p):return sorted_lengths[min(len(sorted_lengths)-1,int((len(sorted_lengths)-1)*p))] if sorted_lengths else 0
    leakage={name:len(values['train']&values['validation']) for name,values in [('identical_records',identities),('same_input',inputs),('source_groups',groups),('same_image_pixels',image_hashes)]}
    result={'counts':dict(counts),'duplicates':dict(duplicates),'leakage':leakage,'issues':issues,'partial':partial,
            'character_lengths':{'min':quantile(0),'median':quantile(.5),'p95':quantile(.95),'max':quantile(1)},
            'scope':{'files':{k:str(v) for k,v in paths.items()},'max_records_per_split':c['max_records'],'bytes_scanned':bytes_read},
            'note':'Counts describe the scanned sample; character lengths are not tokenizer token counts. Exact record/input/group/image overlap is checked. Near-duplicates and semantic benchmark contamination are not detected.'}
    return result


def version(c,output,progress,cancelled):
    root=Path(c['workspace_root']);folder,source=owned_dataset(root,c['source_run'])
    if source.get('evaluation_only') or source.get('raw_only'):raise ValueError('Choose a nonempty training dataset, not an evaluation/raw-only run')
    if source['target'] not in ('llm','vlm'):raise ValueError('Record editing currently supports text and visual SFT datasets')
    edits={(e['split'],e['index']):e['record'] for e in c['edits']}
    if len(edits)!=len(c['edits']):raise ValueError('Choose each edited row once')
    counts={'train':0,'validation':0};found=set();used=0;hashes=hashlib.sha256();preview=[]
    for split in counts:
        with (output/(split+'.jsonl')).open('x',encoding='utf-8') as handle:
            for index,row in records(split_file(folder,source,split)):
                if cancelled():return {'stopped':True,'target':source['target'],'counts':counts}
                key=(split,index)
                if key in edits:
                    found.add(key)
                    if edits[key] is None:continue
                    replacement=edits[key]
                    if set(replacement) not in ({'messages'},{'prompt','response'}):raise ValueError('Edit either messages or prompt/response; other source fields remain immutable')
                    from backend.services.environments.agent_data import conversation,pair
                    if isinstance(replacement.get('messages'),list):examples=conversation(replacement['messages'])
                    elif isinstance(replacement.get('prompt'),str) and isinstance(replacement.get('response'),str):examples=[pair(replacement['prompt'],replacement['response'])]
                    else:raise ValueError('Edited row needs messages or prompt/response')
                    if len(examples)!=1:raise ValueError('An edited record must represent one assistant target')
                    # Preserve source grouping and metadata; edited image paths are not accepted.
                    row={**row,**examples[0]}
                if source['target']=='vlm':
                    image=Path(row.get('image','')).resolve()
                    if not image.is_relative_to((root/'datasets').resolve()) or not image.is_file():raise ValueError('Owned dataset image is missing')
                    if image.stat().st_size>32*2**20:raise ValueError('Image exceeds 32 MiB')
                    with Image.open(image) as decoded:
                        if decoded.width*decoded.height>16_000_000:raise ValueError('Image exceeds 16 megapixels')
                        decoded=decoded.convert('RGB');name=hashlib.sha256(str(decoded.size).encode()+decoded.tobytes()).hexdigest()+'.png'
                        dest=output/'images'/name;dest.parent.mkdir(exist_ok=True)
                        if not dest.exists():decoded.save(dest);used+=dest.stat().st_size
                    row={**row,'image':str(dest)}
                row['dataset_lineage']=[{'run_id':c['source_run'],'split':split,'index':index,'edited':key in edits}]
                serialized=canonical(row)+'\n';used+=len(serialized.encode())
                if used>c['max_export_mb']*2**20:raise ValueError('Dataset version exceeds export budget')
                handle.write(serialized);hashes.update(serialized.encode());counts[split]+=1
                if len(preview)<3:preview.append({k:v for k,v in row.items() if k in ('prompt','response')})
                progress({'status':'running','counts':counts})
    if found!=set(edits):raise ValueError('An edited row index does not exist in the selected dataset')
    if not counts['train']:raise ValueError('An empty training dataset cannot be saved as a trainable version')
    result={'target':source['target'],'counts':counts,'train_path':str(output/'train.jsonl'),'validation_path':str(output/'validation.jsonl') if counts['validation'] else '',
            'invalid':0,'filtered':0,'scanned':sum(counts.values()),'diagnostics':[],'preview':preview,'source_runs':[c['source_run']],
            'revision':hashes.hexdigest(),'notes':'Immutable edited version. Source records are preserved in the original dataset; original task grouping remains intact.'}
    atomic_json(output/'result.json',result);atomic_json(output/'manifest.json',{**result,'config':c,'format':'mah_agent_data_version_v1'})
    return result
