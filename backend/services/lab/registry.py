"""Owned model trash/restore and portable archive exports."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import uuid
import zipfile
from backend.paths import atomic_json,safe_id
from .inventory import get_model,model_in_use,model_files,read


def trash(root,identifier):
    model=get_model(root,identifier);path=Path(model['path'])
    if not model['can_trash']:raise ValueError('Only workspace-owned model artifacts can be removed; shared Hugging Face cache is read-only here')
    if model_in_use(root,path):raise ValueError('Unload the model and stop runs using this artifact before removing it')
    for parent in path.parents:
        if parent==root:break
        if parent.is_symlink():raise ValueError('Symlink model paths cannot be removed')
    key=uuid.uuid4().hex;destination=root/'.trash/models'/key;destination.mkdir(parents=True)
    atomic_json(destination/'record.json',{'id':key,'original_path':str(path),'name':model['name'],'size_bytes':model['size_bytes'],'created_at':time.time()})
    try:shutil.move(str(path),str(destination/'artifact'))
    except Exception:
        shutil.rmtree(destination);raise
    return {'id':key,'note':'Moved to recoverable trash. Disk space is released only after permanent purge.'}


def entries(root):return [read(p) for p in sorted((root/'.trash/models').glob('*/record.json')) if (p.parent/'artifact').exists()]


def restore(root,identifier):
    folder=safe_id(root/'.trash/models',identifier);record=read(folder/'record.json');target=Path(record.get('original_path','')).resolve()
    if not any(target.is_relative_to((root/name).resolve()) and target!=(root/name).resolve() for name in ('models','out')):raise ValueError('Invalid trash restore destination')
    if target.exists():raise ValueError('Restore destination already exists')
    target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(folder/'artifact'),str(target));shutil.rmtree(folder)
    return {'success':True}


def purge(root,identifier,confirmation):
    folder=safe_id(root/'.trash/models',identifier)
    if confirmation!=identifier or not (folder/'record.json').is_file():raise ValueError('Confirm the exact trash ID before permanent deletion')
    if folder.is_symlink() or not folder.resolve().is_relative_to((root/'.trash/models').resolve()):raise ValueError('Invalid trash entry')
    shutil.rmtree(folder);return {'success':True}


def export(c,output,progress,cancelled):
    root=Path(c['workspace_root']);model=get_model(root,c['model_id']);path=Path(model['path']);files=list(model_files(path))
    if model_in_use(root,path):raise ValueError('Stop the writer/unload the model before creating a consistent export')
    if shutil.disk_usage(output).free<model['size_bytes']*1.1+32*2**20:raise ValueError('Insufficient free disk for the model archive')
    archive=output/'model.zip.partial';manifest={'model':model,'files':[]};used=0
    try:
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as bundle:
            for file in files:
                if cancelled():raise InterruptedError('Export stopped')
                name=str(file.relative_to(path)) if path.is_dir() else file.name
                digest=hashlib.sha256();before=file.stat()
                with file.open('rb') as src,bundle.open(name,'w',force_zip64=True) as dst:
                    for chunk in iter(lambda:src.read(4*2**20),b''):
                        if cancelled():raise InterruptedError('Export stopped')
                        digest.update(chunk);dst.write(chunk)
                after=file.stat()
                if before.st_size!=after.st_size or before.st_mtime_ns!=after.st_mtime_ns:raise ValueError('Model artifact changed during export; retry after its writer stops')
                manifest['files'].append({'path':name,'size_bytes':after.st_size,'sha256':digest.hexdigest()});used+=after.st_size
                progress({'status':'running','exported_bytes':used,'total_bytes':model['size_bytes']})
            if set(model_files(path))!=set(files):raise ValueError('Model directory changed during export')
            bundle.writestr('studio-export-manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
        destination=output/'model.zip';archive.replace(destination);archive=destination
        return {'archive_path':str(archive),'size_bytes':archive.stat().st_size,'manifest':manifest,'note':'Original weights/configuration exported without conversion or quantization.'}
    except Exception:
        archive.unlink(missing_ok=True);raise
