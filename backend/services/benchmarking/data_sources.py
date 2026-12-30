"""Data-only replacements for legacy dataset scripts; upstream prompts/scorers stay intact."""

LOGIQA2_COMMIT='955e1d3df6c59d9bfb44d9913da1e1a27ec14e18'
PARQUET={
 'logiqa':('EleutherAI/logiqa','fcd80241270118cd52c96dc517dc38804025f3f5','logiqa',('train','validation','test')),
}
# Pin the original dataset, not the periodically replaced auto-conversion branch.
BELEBELE_SHA='c8e56b6fb6e58e7000e648ffb8828375ac7c059b'


def logiqa2_docs(dataset):
    # Same whitespace normalization as baber/logiqa2's English builder. The
    # heterogeneous annotation dictionary is not used by the harness evaluator.
    if 'type' in dataset.column_names:dataset=dataset.remove_columns('type')
    return dataset.map(lambda doc:{'text':doc['text'].strip(),'question':doc['question'].strip(),'options':[s.strip() for s in doc['options']]})


def definition(task,manager):
    """Return an overridden leaf config only where a legacy script is necessary."""
    if task not in PARQUET and task!='logiqa2' and not task.startswith('belebele_'):return task
    from lm_eval.tasks._yaml_loader import load_yaml
    config=load_yaml(str(manager.task_index[task].yaml_path))
    if task=='logiqa2':
        base=f'https://raw.githubusercontent.com/csitfun/LogiQA2.0/{LOGIQA2_COMMIT}/logiqa/DATA/LOGIQA'
        config.update(dataset_path='json',dataset_name=None,dataset_kwargs={'data_files':{s:f'{base}/{filename}.txt' for s,filename in [('train','train'),('validation','dev'),('test','test')]}},process_docs=logiqa2_docs)
    elif task.startswith('belebele_'):
        language = config['dataset_name']
        url = f'hf://datasets/facebook/belebele@{BELEBELE_SHA}/data/{language}.jsonl'
        config.update(dataset_path='json', dataset_name=None, dataset_kwargs={'data_files': {'test': url}})
    else:
        repo,sha,subset,splits=PARQUET[task]
        files={split:f'hf://datasets/{repo}@{sha}/{subset}/{split}/*.parquet' for split in splits}
        config.update(dataset_path='parquet',dataset_name=None,dataset_kwargs={'data_files':files})
    return config
