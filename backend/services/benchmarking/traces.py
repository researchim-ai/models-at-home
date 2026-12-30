"""Bounded, append-only live model traces, with byte cursors and structured grading."""
import json
import time
from pathlib import Path
from backend.paths import atomic_json

MAX_RECORD=4*2**20


def text_preview(value,limit=8000):
    value=str(value)
    return (value if len(value)<=limit else value[:limit//2]+'\n…\n'+value[-limit//2:]),len(value)>limit


class Writer:
    def __init__(self,output,budget_mb=128,enabled=True):
        self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True);self.path=self.output/'traces.jsonl'
        self.enabled=enabled;self.budget=budget_mb*2**20;self.count=0;self.size=0;self.truncated=False;self.stats={}
        self.handle=self.path.open('w',encoding='utf-8',buffering=1)
        self.flush()
    def write(self,event):
        if not self.enabled:return
        raw=(json.dumps(event,ensure_ascii=False,allow_nan=False)+'\n').encode()
        # LongBench can repeat a multi-megabyte passage once per answer choice.
        # Keep the grade, document and model replies. The full sample is exported
        # separately in records.jsonl, subject to its own storage budget.
        if len(raw)>MAX_RECORD and event.get('event')=='graded' and isinstance(event.get('sample'),dict):
            sample = dict(event['sample'])
            for key in ('arguments', 'doc'):
                if key not in sample:
                    continue
                sample.pop(key)
                sample.setdefault('omitted_trace_fields', []).append(key)
                raw = (json.dumps({**event, 'sample': sample},ensure_ascii=False,allow_nan=False)+'\n').encode()
                if len(raw)<=MAX_RECORD:
                    break
        if len(raw)>MAX_RECORD or self.size+len(raw)>self.budget:
            self.truncated=True;return
        self.handle.write(raw.decode());self.count+=1;self.size+=len(raw)
        if self.count%16==0:self.flush()
    def flush(self):
        self.handle.flush();atomic_json(self.output/'traces-meta.json',{'enabled':self.enabled,'count':self.count,'bytes':self.size,'truncated':self.truncated,'stats':self.stats})
    def close(self):self.flush();self.handle.close()


def page(output,cursor=0,limit=25,task='',event='',query='',outcome=''):
    path=Path(output)/'traces.jsonl';meta_path=Path(output)/'traces-meta.json'
    meta=json.loads(meta_path.read_text()) if meta_path.is_file() else {'enabled':False,'count':0,'bytes':0,'truncated':False,'stats':{}}
    if not path.is_file():return {'rows':[],'next_cursor':0,'has_more':False,'meta':meta,'live':None}
    if path.is_symlink():raise ValueError('Trace artifact must be a regular owned file')
    size=path.stat().st_size
    if not 0<=cursor<=size:raise ValueError('Trace cursor outside file')
    rows=[];scanned=0
    with path.open('rb') as handle:
        if cursor:
            handle.seek(cursor-1)
            if handle.read(1)!=b'\n':raise ValueError('Trace cursor must point to a record boundary')
        handle.seek(cursor)
        while len(rows)<limit and scanned<8*2**20:
            offset=handle.tell();line=handle.readline(MAX_RECORD+1)
            if not line:break
            if not line.endswith(b'\n'):
                handle.seek(offset);break  # concurrent append: retry this record on the next poll
            scanned+=len(line)
            row=json.loads(line)
            if task and row.get('benchmark')!=task and row.get('task')!=task:continue
            if event and row.get('event')!=event:continue
            if outcome and row.get('outcome')!=outcome:continue
            if query and query.casefold() not in line.decode(errors='replace').casefold():continue
            # Preview only; full retained record has its own endpoint.
            preview=dict(row)
            for key in ('prompt','model_input','native_output','output','reasoning','final_answer','continuation'):
                if key in preview and preview[key] is not None:preview[key],cut=text_preview(preview[key]);preview[key+'_truncated']=cut
            if 'sample' in preview:
                encoded=json.dumps(preview['sample'],ensure_ascii=False)
                if len(encoded)>8000:preview['sample']={'preview':text_preview(encoded)[0],'preview_truncated':True}
            rows.append({'offset':offset,**preview})
        next_cursor=handle.tell()
    live_file=Path(output)/'live-generation.json'
    live=json.loads(live_file.read_text()) if live_file.is_file() and not live_file.is_symlink() else None
    return {'rows':rows,'next_cursor':next_cursor,'has_more':next_cursor<size,'file_bytes':size,'meta':meta,'live':live}


def record(output,offset):
    path=Path(output)/'traces.jsonl'
    if not path.is_file() or path.is_symlink():raise ValueError('Trace file unavailable')
    with path.open('rb') as handle:
        if offset<0 or offset>=path.stat().st_size:raise ValueError('Invalid trace offset')
        if offset:
            handle.seek(offset-1)
            if handle.read(1)!=b'\n':raise ValueError('Invalid trace boundary')
        handle.seek(offset);line=handle.readline(MAX_RECORD+1)
    if len(line)>MAX_RECORD or not line.endswith(b'\n'):raise ValueError('Trace record is incomplete or too large')
    return json.loads(line)


class LiveTokens:
    def __init__(self,tokenizer,output,context,started):
        self.tokenizer=tokenizer;self.output=Path(output);self.context=context;self.started=started;self.ids=[];self.first=None;self.last=0;self.prompt_seen=False
    def put(self,tokens):
        if not self.prompt_seen:self.prompt_seen=True;return
        ids=tokens.tolist()
        if ids and isinstance(ids[0],list):ids=ids[0]
        self.ids.extend(ids)
        now=time.monotonic()
        if self.first is None:self.first=now-self.started
        if now-self.last>=.5:self.save('generating');self.last=now
    def end(self):self.save('generated')
    def save(self,status):
        value=self.tokenizer.decode(self.ids,skip_special_tokens=False);preview,cut=text_preview(value,16000)
        atomic_json(self.output/'live-generation.json',{**self.context,'status':status,'output':preview,'preview_truncated':cut,'generated_tokens':len(self.ids),'ttft_seconds':self.first,'elapsed_seconds':time.monotonic()-self.started,'updated_at':time.time()})
