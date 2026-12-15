"""Materialize action chunks from Studio-owned episodes without copying images."""
import json
from pathlib import Path
import tempfile
import uuid

from backend.paths import safe_id
from backend.services.environments.simulation.contract import space, valid_action
from backend.services.vla_data import _vector
from backend.services.world_dataset_catalog import CATALOG


def _file(folder, name):
    path = (folder / name).resolve()
    if not path.is_relative_to(folder.resolve()) or not path.is_file():
        raise ValueError(f'Missing or unsafe dataset file: {name}')
    return path


def build(root: Path, source: str, horizon: int, instruction: str, successful_only=False):
    if not instruction.strip() or len(instruction.encode()) > 512:
        raise ValueError('Provide an instruction of 1–512 UTF-8 bytes')
    robot = source.startswith('environment_')
    if not robot and not source.startswith('worlddata_'):
        raise ValueError('Select an existing Studio collection')
    folder = safe_id(root / 'datasets' / ('environments' if robot else 'world_models'), source)
    manifest = json.loads(_file(folder, 'manifest.json').read_text(encoding='utf-8'))
    if robot:
        if manifest['format'] != 'mah_environment_v1' or manifest['stopped'] or not manifest['episodes']:
            raise ValueError('Collection is incomplete')
        spec = space(manifest['action_space'])
        dim = spec['n'] if spec['type'] == 'discrete' else len(spec['low'])
        state = manifest['state_dim']
        files = ['world_train.jsonl']
        if manifest['config']['validation_fraction']:
            files.append('world_val.jsonl')
    else:
        if manifest['format'] != 'mah_world_dataset_v1' or manifest['id'] != source:
            raise ValueError('Invalid LeRobot manifest')
        item = next((row for row in CATALOG if row['repo_id'] == manifest['repo_id']
                     and row['revision'] == manifest['revision']), None)
        if not item:
            raise ValueError('Unknown LeRobot revision')
        spec = {'type': 'continuous'}
        dim, state = item['action_dim'], item['state_dim']
        files = ['train.jsonl', 'validation.jsonl']
    seen = set()
    counts = []
    skipped = 0
    # Stage both splits together. Publishing a new directory preserves previous runs.
    out = folder / ('vla_' + uuid.uuid4().hex)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        staging = Path(temp) / 'data'
        staging.mkdir()
        for split, filename in zip(('train', 'validation'), files):
            count = 0
            with _file(folder, filename).open(encoding='utf-8') as stream, (staging / (split+'.jsonl')).open('w', encoding='utf-8') as dest:
                for line in stream:
                    ep = json.loads(line)
                    eid = ep['episode_id']
                    if eid in seen:
                        raise ValueError('Repeated episode ID across dataset splits')
                    seen.add(eid)
                    if successful_only and ep.get('success') is not True:
                        skipped += 1
                        continue
                    actions = ep['actions']
                    if len(ep['frames']) != len(actions)+1 or any(ep.get('dones', [])[:-1]):
                        raise ValueError('Episode contains misaligned frames or an internal terminal step')
                    if len(actions) < horizon:
                        skipped += 1
                        continue
                    for a in actions:
                        if robot:
                            valid_action(a, spec)
                        else:
                            _vector(a, dim, 'action')
                    # Non-overlapping windows plus the last full window for a short tail.
                    for start in range(0, len(actions), horizon):
                        i = min(start, len(actions)-horizon)
                        frame = _file(folder, ep['frames'][i])
                        if not frame.is_relative_to(folder.resolve() / 'frames'):
                            raise ValueError('Frame outside the collection')
                        vector = ep['states'][i] if state else []
                        _vector(vector, state, 'state')
                        row = dict(episode_id=eid, image='../'+frame.relative_to(folder.resolve()).as_posix(),
                                   instruction=instruction, state=vector, actions=actions[i:i+horizon])
                        if horizon == 1 and 'rewards' in ep and 'terminated' in ep:
                            following = _file(folder, ep['frames'][i+1])
                            if not following.is_relative_to(folder.resolve() / 'frames'):
                                raise ValueError('Next frame outside the collection')
                            next_state = ep['states'][i+1] if state else []
                            _vector(next_state, state, 'next_state')
                            row.update(reward=ep['rewards'][i], done=ep['terminated'][i],
                                       truncated=ep['truncated'][i] if 'truncated' in ep else False,
                                       next_image='../'+following.relative_to(folder.resolve()).as_posix(),
                                       next_state=next_state)
                        dest.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
                        count += 1
            if not count:
                raise ValueError(f'No complete {split} windows. Reduce the horizon, collect more episodes or review the success filter.')
            counts.append(count)
        staging.rename(out)
    return dict(train=counts[0], validation=counts[1] if len(files)>1 else 0, skipped=skipped,
                config=dict(dataset_path=str(out/'train.jsonl'), val_data_path=str(out/'validation.jsonl') if len(files)>1 else '',
                            action_type=spec['type'], action_dim=dim, state_dim=state, action_horizon=horizon))
