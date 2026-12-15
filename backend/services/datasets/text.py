import json
from pathlib import Path


def load_records(path, mode='rollout', *, limit=None):
    from backend.services.posttraining.preferences import prepare_example
    records=[]
    with Path(path).open(encoding='utf-8') as handle:
        for line_number,line in enumerate(handle,1):
            if not line.strip(): continue
            try:
                row=json.loads(line)
                if not isinstance(row,dict): raise ValueError('expected a JSON object')
                if any(row.get(key) for key in ('image','images','image_refs','pixel_values')):
                    raise ValueError('image data requires VLM GRPO')
                row, targets = prepare_example(row, mode)
                if 'messages' in row:
                    import copy
                    messages=copy.deepcopy(row['messages'])
                    if not messages or messages[-1].get('role')!='assistant':
                        raise ValueError('messages must end with the assistant reference answer')
                    answer=messages.pop().get('content')
                    if not messages or messages[-1].get('role')!='user':
                        raise ValueError('the reference must follow a user prompt')
                    for message in messages:
                        if not isinstance(message.get('content'),str):
                            raise ValueError('text GRPO requires string message content')
                else:
                    prompt=next((row[k] for k in ('prompt','question','instruction','input','problem','query','text') if row.get(k) is not None),None)
                    answer=next((row[k] for k in ('answer','reference_answer','output','response','solution','target','completion') if row.get(k) is not None),None)
                    if not isinstance(prompt,(str,int,float)) or not str(prompt).strip():
                        raise ValueError('missing text prompt')
                    messages=[{'role':'user','content':str(prompt)}]
                if not isinstance(answer,(str,int,float)) or not str(answer).strip():
                    raise ValueError('missing nonempty reference answer')
                answer=str(answer)
                if '####' in answer: answer=answer.rsplit('####',1)[-1].strip()
                records.append({'messages':messages,'targets':targets,'answer':answer,'metadata':{k:v for k,v in row.items() if k not in ('messages','answer','reference_answer')}})
                if limit is not None and len(records) >= limit:
                    break
            except Exception as exc:
                raise ValueError(f'{path}, line {line_number}: {exc}') from exc
    if not records: raise ValueError('GRPO dataset is empty')
    return records
