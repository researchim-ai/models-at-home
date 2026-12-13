import fnmatch


def manifest_files(info,source):
    if not source.get('parquet',True):return []
    card=info.card_data.to_dict() if info.card_data else {}
    if source.get('parquet_files'):
        available={file.rfilename for file in info.siblings or []}
        if any(file not in available for file in source['parquet_files']):raise ValueError('Curated Parquet files are missing at this revision')
        return list(source['parquet_files'])
    patterns=[]
    for config in card.get('configs',[]) or []:
        if config.get('config_name')!=source['subset']:continue
        data_files=config.get('data_files',[])
        if isinstance(data_files,str):
            if source['split']=='train':patterns.append(data_files)
            continue
        for item in data_files:
            if item.get('split')==source['split']:
                value=item.get('path',[]);patterns.extend([value] if isinstance(value,str) else value)
    if source.get('file_pattern'):patterns=[source['file_pattern']]
    if not patterns and source['id']=='nebius-swe-traces':patterns=['data/train*.parquet','train*.parquet']
    return sorted(file.rfilename for file in info.siblings or [] if file.rfilename.endswith('.parquet') and any(fnmatch.fnmatch(file.rfilename,pattern) for pattern in patterns))

"""Read pinned Parquet row batches without Arrow Scanner background Python callbacks."""


def rows(source,revision):
    import fsspec
    import json
    import pyarrow.parquet as pq
    from datasets import Features,load_dataset_builder
    if source.get('json_array_files'):
        from .json_array import objects
        for filename in source['json_array_files']:
            with fsspec.open(f"hf://datasets/{source['repo']}@{revision}/{filename}",'rt',encoding='utf-8',block_size=65536,cache_type='readahead') as handle:
                yield from objects(handle,source.get('row_kind'))
        return
    if source.get('json_files'):
        for filename in source['json_files']:
            uri=f"hf://datasets/{source['repo']}@{revision}/{filename}"
            with fsspec.open(uri,'rt',encoding='utf-8',block_size=2**20,cache_type='readahead') as handle:
                while True:
                    line=handle.readline(8_000_001)
                    if not line:break
                    if len(line)>8_000_000:raise ValueError('Hub JSONL line exceeds 8 MB')
                    if line.strip():yield json.loads(line)
        return
    columns=source.get('read_columns')
    if source.get('_parquet_files'):
        files=[f"hf://datasets/{source['repo']}@{revision}/{file}" for file in source['_parquet_files']]
        features=None
    else:
        builder=load_dataset_builder(source['repo'],name=source['subset'],revision=revision)
        files=builder.config.data_files[source['split']]
        features=builder.info.features
    if columns and features is not None:features=Features({key:features[key] for key in columns})
    for filename in files:
        # Small byte ranges are cached locally; Parquet still reads column chunks
        # larger than the requested record count. No entire-repository snapshot.
        with fsspec.open(str(filename),'rb',block_size=2**20,cache_type='readahead') as handle:
            parquet=pq.ParquetFile(handle)
            try:
                for batch in parquet.iter_batches(batch_size=8,columns=columns,use_threads=False):
                    for row in batch.to_pylist():
                        yield features.decode_example(row) if features is not None else row
            finally:parquet.close()


def json_sidecars(source,revision):
    import fsspec,json
    tools=[]
    for filename in source.get('json_sidecars',[]):
        with fsspec.open(f"hf://datasets/{source['repo']}@{revision}/{filename}",'rb',block_size=2**20,cache_type='readahead') as handle:raw=handle.read(1_000_001)
        if len(raw)>1_000_000:raise ValueError('Tools sidecar exceeds 1 MB')
        value=json.loads(raw)
        if not isinstance(value,list):raise ValueError('Expected tools sidecar list')
        tools.extend(value)
    return tools
