import sys,json,concurrent.futures,hashlib,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.services.environments.rl_catalog import SOURCES
from backend.services.environments.hub_stream import rows,manifest_files
from backend.services.environments.agent_data import normalize
from huggingface_hub import HfApi
import fsspec,pyarrow.parquet as pq
import argparse,tempfile
parser=argparse.ArgumentParser(description='Validate RL source records without executing imported code; default row-group budget 100 MB')
parser.add_argument('--report',required=True)
parser.add_argument('--source',action='append',default=[])
parser.add_argument('--max-row-group-mb',type=int,default=100)
args=parser.parse_args()
if not 1<=args.max_row_group_mb<=1000:parser.error('Row-group budget must be 1..1000 MB')
out=Path(tempfile.mkdtemp(prefix='mah-rl-source-validation-'))
def inspect(source):
 source=dict(source)
 try:
  info=HfApi().dataset_info(source['repo']);files=manifest_files(info,source)
  if files:source['_parquet_files']=files
  # Refuse unexpectedly huge column groups just to validate a single row.
  if files:
   with fsspec.open(f"hf://datasets/{source['repo']}@{info.sha}/{files[0]}",'rb',block_size=65536,cache_type='readahead') as h:
    p=pq.ParquetFile(h);cols=source.get('read_columns');cost=sum(p.metadata.row_group(0).column(i).total_compressed_size for i in range(p.metadata.row_group(0).num_columns) if not cols or p.metadata.row_group(0).column(i).path_in_schema.split('.')[0] in cols);p.close()
   if cost>args.max_row_group_mb*1_000_000:return {'id':source['id'],'status':'schema_only','row_group_bytes':cost,'revision':info.sha}
  stream=rows(source,info.sha)
  try:row=next(stream)
  finally:stream.close()
  converted=normalize(row,'rl_tasks',{'_source':source});task=converted[0];image=task.pop('_image',None)
  if image is not None:
   from PIL import Image
   if isinstance(image,dict) and isinstance(image.get('bytes'),bytes):image=Image.open(io.BytesIO(image['bytes']))
   if not isinstance(image,Image.Image):raise ValueError('Image did not materialize from source')
   image.save(out/(source['id']+'.png'));task['image']=str(out/(source['id']+'.png'))
  (out/(source['id']+'.json')).write_text(json.dumps(task,ensure_ascii=False,allow_nan=False))
  report={'id':source['id'],'status':'passed','revision':info.sha,'verifier':task['task_metadata']['verifier'],'modality':task['task_metadata']['modality'],'prompt_available':task['task_metadata']['native_candidates'],'reference_present':task['task_spec'].get('reference') is not None}
 except Exception as error:
  denied=getattr(getattr(error,'response',None),'status_code',None) in (401,403) and source.get('requires_access',False)
  report={'id':source['id'],'status':'requires_access' if denied else 'error','error':str(error)[:500]}
 print(json.dumps(report),flush=True);return report
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:result=list(pool.map(inspect,[source for source in SOURCES if not args.source or source['id'] in args.source]))
Path(args.report).write_text(json.dumps(result,indent=2))
print('SUMMARY',len(result),{status:sum(r['status']==status for r in result) for status in ['passed','schema_only','error']})
