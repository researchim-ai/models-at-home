"""One private job directory per run. Publish only complete rounds."""
import json
from pathlib import Path
import sys
from backend.paths import atomic_json
from .core import Settings, messages, questions, select


def check(c):
    return sum(1 for _ in questions(c))


def line(file, item):
    print(json.dumps(item,ensure_ascii=False,allow_nan=False),file=file)


def run(c, root, generator=None):
    total = check(c)
    rounds = c.rounds if c.method=='star' else 1
    stats = dict(status='running',total=total,rounds=rounds,history=[],step=0)
    metrics = root/'metrics.json'
    atomic_json(metrics,stats)
    if c.source=='generate' and generator is None:
        from .model import Generator
        generator = Generator(c)
    for number in range(1,rounds+1):
        folder = root/f'round-{number}'
        folder.mkdir()
        stats.update(round=number,step=0,accepted=0,covered=0,hinted=0,candidates=0,phase='selection')
        with (folder/'selected.tmp').open('w',encoding='utf-8') as selected, \
             (folder/'trace.jsonl').open('wb') as trace, (folder/'trace.idx').open('wb') as offsets:
            for prompt,reference,answers in questions(c):
                if generator is not None:
                    answers = generator.generate(prompt)
                report = select(c,answers,reference)
                if c.method=='star' and not any(not x['reason'] for x in report):
                    report.extend(select(c,generator.generate(prompt,reference),reference,True))
                kept = [item for item in report if not item['reason']]
                for item in kept:
                    line(selected,dict(messages=messages(prompt,item['answer'])))
                offsets.write(trace.tell().to_bytes(8,'little'))
                record = dict(prompt=prompt,reference=reference,candidates=report)
                trace.write((json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n').encode())
                stats['accepted'] += len(kept)
                stats['covered'] += bool(kept)
                stats['hinted'] += sum(x['hinted'] for x in kept)
                stats['candidates'] += len(report)
                stats['step'] += 1
                if generator is not None or stats['step']%100==0:
                    atomic_json(metrics,stats)
        data = folder/'selected.jsonl'
        (folder/'selected.tmp').rename(data)
        summary = {k:stats[k] for k in ('round','accepted','covered','hinted','candidates')}
        if c.method=='star' and stats['accepted']:
            stats['phase']='fit'
            atomic_json(metrics,stats)
            summary['loss'] = generator.fit(data,folder/'adapter')
            summary['adapter'] = str(folder/'adapter')
        stats['history'].append(summary)
        atomic_json(metrics,stats)
        if not stats['accepted']:
            break
    stats.update(status='completed',phase='done',dataset=str(data) if stats['accepted'] else None)
    atomic_json(metrics,stats)
    return stats


def main(root):
    try:
        c = Settings.model_validate_json((root/'settings.json').read_text(encoding='utf-8')).local()
        print(json.dumps(run(c,root)))
    except Exception as exc:
        atomic_json(root/'metrics.json',dict(status='error',error=str(exc)))
        raise


if __name__=='__main__':
    if sys.argv[1]=='--inspect':
        from .model import inspect_model
        print(json.dumps(inspect_model(Settings.model_validate_json(sys.stdin.read()).local())[-1]))
    else:
        main(Path(sys.argv[1]))
