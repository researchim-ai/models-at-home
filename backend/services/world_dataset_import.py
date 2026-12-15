"""Convert a bounded LeRobot v2 episode subset into native world-model JSONL."""
import json
import math
from pathlib import Path, PurePosixPath
import random
import shutil
from backend.paths import atomic_json
from backend.services.world_dataset_catalog import dataset_info


def safe_repo_path(value):
    parts=PurePosixPath(value).parts
    if not parts or '..' in parts or PurePosixPath(value).is_absolute() or '\\' in value:
        raise ValueError('Unsafe dataset file path')
    return value


def finite_vector(value,dim,label):
    if not isinstance(value,list) or len(value)!=dim or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in value):
        raise ValueError(f'{label}: expected {dim} finite coordinates')
    return value


def convert_episode(rows, video, folder, relative_folder, spec, max_frames, image_size):
    import imageio.v2 as imageio
    from PIL import Image
    rows=rows[:max_frames]
    if len(rows)<5:
        raise ValueError('An episode needs at least five aligned frames for sequence_length=4')
    episode_index=int(rows[0]['episode_index'])
    for i,row in enumerate(rows):
        if int(row['episode_index'])!=episode_index or int(row['frame_index'])!=i:
            raise ValueError('Episode rows must have contiguous frame indices starting at zero')
        if i and not math.isclose(float(row['timestamp'])-float(rows[i-1]['timestamp']),1/spec['fps'],rel_tol=.02,abs_tol=.0001):
            raise ValueError('Frame timestamps do not match dataset FPS')
    # A terminal transition cannot become an input to later transitions.
    for i,row in enumerate(rows[:-1]):
        if row.get('next.done') is True:
            rows=rows[:i+2]
            break
    if len(rows)<5:
        raise ValueError('Episode terminates before a four-transition training window')
    actions=[finite_vector(row['action'],spec['action_dim'],'action') for row in rows[:-1]]
    states=[finite_vector(row['observation.state'],spec['state_dim'],'state') for row in rows]
    folder.mkdir(parents=True,exist_ok=False)
    reader=imageio.get_reader(str(video),format='ffmpeg')
    frames=[]
    try:
        fps=reader.get_meta_data().get('fps')
        if fps and not math.isclose(fps,spec['fps'],rel_tol=.01):
            raise ValueError('Video FPS does not match parquet timestamps')
        for index,row in enumerate(rows):
            try: frame=reader.get_data(index)
            except (IndexError,RuntimeError) as exc:raise ValueError('Video has fewer frames than episode metadata') from exc
            file=f'{index:06d}.png'
            Image.fromarray(frame).convert('RGB').resize((image_size,image_size),Image.Resampling.LANCZOS).save(folder/file)
            frames.append(f'{relative_folder}/{file}')
    finally:reader.close()
    result=dict(episode_id=f"{spec['repo_id']}:{spec['revision']}:{episode_index}",frames=frames,actions=actions,states=states)
    for key,source in [('rewards','next.reward'),('dones','next.done')]:
        if all(source in row for row in rows[:-1]):
            values=[row[source] for row in rows[:-1]]
            if key=='rewards':
                if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in values):raise ValueError('Invalid rewards')
            elif any(type(x) is not bool for x in values):raise ValueError('Invalid dones')
            result[key]=values
    # The last row has no observed successor: its action/reward/done are dropped.
    return result


def prepare(c,progress):
    from huggingface_hub import hf_hub_download,HfApi,try_to_load_from_cache,constants
    import pyarrow.parquet as pq
    spec=dataset_info(c['dataset_id'])
    final=Path(c['output_dir']);staging=final.with_name('.'+final.name+'.partial')
    if final.exists():raise ValueError('Dataset output already exists')
    if staging.exists():shutil.rmtree(staging)
    staging.mkdir(parents=True)
    def fetch(name):
        progress(status='downloading',current_file=name)
        return hf_hub_download(spec['repo_id'],safe_repo_path(name),repo_type='dataset',revision=spec['revision'])
    try:
        info=json.loads(Path(fetch('meta/info.json')).read_text())
        if info.get('codebase_version') not in ('v2.0','v2.1'):raise ValueError('Only verified LeRobot v2 episode files are supported')
        if info.get('fps')!=spec['fps'] or info['features'][spec['camera']]['dtype']!='video':raise ValueError('Unexpected camera or FPS metadata')
        indices=list(range(c['start_episode'],c['start_episode']+c['episodes']))
        if indices[-1]>=info['total_episodes']:raise ValueError('Requested episodes exceed dataset size')
        chunk_size=info['chunks_size']
        paths=[]
        for index in indices:
            fields=dict(episode_index=index,episode_chunk=index//chunk_size,video_key=spec['camera'])
            paths.append((index,safe_repo_path(info['data_path'].format(**fields)),safe_repo_path(info['video_path'].format(**fields))))
        # Download only the selected episodes and camera, never a full dataset snapshot.
        needed={path for _,data,video in paths for path in (data,video)}
        missing = {name for name in needed if not isinstance(try_to_load_from_cache(
            spec['repo_id'], name, repo_type='dataset', revision=spec['revision']), str)}
        uncached = 0
        if missing:
            metadata = HfApi().dataset_info(spec['repo_id'], revision=spec['revision'], files_metadata=True)
            sizes = {f.rfilename: f.size or 0 for f in metadata.siblings if f.rfilename in missing}
            if set(sizes) != missing:
                raise ValueError('Episode files missing from the pinned dataset snapshot')
            uncached = sum(sizes.values())
        cache=Path(constants.HF_HUB_CACHE)
        while not cache.exists():cache=cache.parent
        decoded_bound=c['episodes']*c['max_frames']*c['image_size']**2*4
        # Conservative allowance for PNG frames and HF downloads if both share a disk.
        if shutil.disk_usage(cache).free<uncached or shutil.disk_usage(staging).free<decoded_bound+uncached:
            raise ValueError('Not enough free disk space for selected videos and decoded frames')
        shuffled=indices.copy();random.Random(c['seed']).shuffle(shuffled)
        nval=max(1,min(len(indices)-1,round(len(indices)*c['validation_fraction'])))
        validation=set(shuffled[:nval])
        splits={'train':[],'validation':[]};total_frames=0
        for completed,(index,data_path,video_path) in enumerate(paths):
            parquet=fetch(data_path);video=fetch(video_path)
            progress(status='converting',current_file=video_path,completed_episodes=completed,total_episodes=len(indices))
            rows=pq.read_table(parquet).slice(0,c['max_frames']).to_pylist()
            relative=f'frames/episode_{index:06d}'
            ep=convert_episode(rows,video,staging/relative,relative,spec,c['max_frames'],c['image_size'])
            splits['validation' if index in validation else 'train'].append(ep)
            total_frames+=len(ep['frames'])
            progress(status='converting',completed_episodes=completed+1,total_episodes=len(indices),frames=total_frames)
        for split,episodes in splits.items():
            (staging/f'{split}.jsonl').write_text(''.join(json.dumps(ep,allow_nan=False)+'\n' for ep in episodes))
        manifest=dict(id=final.name,name=spec['name'],source=spec['source'],repo_id=spec['repo_id'],revision=spec['revision'],license=spec['license'],
            format='mah_world_dataset_v1',camera=spec['camera'],fps=spec['fps'],episodes=len(indices),frames=total_frames,
            train_episodes=len(splits['train']),validation_episodes=len(splits['validation']),seed=c['seed'],
            start_episode=c['start_episode'],max_frames=c['max_frames'],
            config=dict(dataset_path=str(final/'train.jsonl'),val_data_path=str(final/'validation.jsonl'),action_type='continuous',
                action_dim=spec['action_dim'],state_dim=spec['state_dim'],discrete_classes=[],image_size=c['image_size'],sequence_length=4))
        atomic_json(staging/'manifest.json',manifest)
        staging.rename(final)
        return manifest
    except BaseException:
        shutil.rmtree(staging,ignore_errors=True)
        raise
