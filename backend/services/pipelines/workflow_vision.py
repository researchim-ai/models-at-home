"""Image-aware preparation and evaluation for the Studio workflow runner."""

import base64
import hashlib
import io
import json
import random
import unicodedata
from pathlib import Path, PureWindowsPath

from PIL import Image, ImageDraw


def colors(size, seed):
    rng = random.Random(seed)
    palette = ['red', 'green', 'blue', 'yellow']
    for i in range(size):
        label = palette[i % len(palette)]
        frame = Image.new('RGB', (96, 96), tuple(rng.randrange(222, 256) for _ in range(3)))
        x, y = rng.randrange(3, 34), rng.randrange(3, 34)
        side = rng.randrange(37, 60)
        ImageDraw.Draw(frame).rectangle((x, y, x + side, y + side), fill=label)
        yield frame, 'What color is the square? Reply with one word: red, green, blue or yellow.', label


def counting(size, seed):
    rng = random.Random(seed)
    for i in range(size):
        frame = Image.new('RGB', (192, 192), 'white')
        draw = ImageDraw.Draw(frame)
        total = 3 + i % 8
        cells = rng.sample(range(16), total + 3)
        for j, cell in enumerate(cells):
            x = 24 + 48 * (cell % 4) + rng.randint(-5, 5)
            y = 24 + 48 * (cell // 4) + rng.randint(-5, 5)
            radius = rng.randint(10, 17)
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius), fill='red' if j < total else 'blue'
            )
        yield (
            frame,
            'How many red circles are there? Ignore blue circles. Reply with a single integer.',
            str(total),
        )


def local_images(plan):
    path = Path(plan['dataset_path'])
    with path.open('rb') as stream:
        raw = stream.read(16 * 1024**2 + 1)
    if hashlib.sha256(raw).hexdigest() != plan['dataset_sha']:
        raise ValueError('Dataset changed. Review the pipeline again.')
    total = 0
    for number, line in enumerate(raw.decode('utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or any(
            row.get(k) for k in ('images', 'environment', 'policy_tools', 'messages')
        ):
            raise ValueError(f'Expected one image, question and answer on line {number}')
        ref = row.get('image')
        question = row.get('question', row.get('prompt'))
        answer = row.get('answer', row.get('response'))
        if not all(isinstance(item, str) and item.strip() for item in (ref, question, answer)):
            raise ValueError(f'Expected text fields image, question and answer on line {number}')
        target = path.parent / ref
        if (
            PureWindowsPath(ref).anchor
            or '..' in Path(ref).parts
            or '\\' in ref
            or ':' in ref
            or ref.startswith('~')
            or target.resolve() != target.absolute()
            or target.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
            or not target.is_file()
        ):
            raise ValueError(f'Use a relative image file inside the dataset directory on line {number}')
        total += target.stat().st_size
        if total > 128 * 1024**2 or number > 4096:
            raise ValueError('Use at most 4096 rows and 128 MiB of image files per workflow')
        with Image.open(target) as frame:
            if frame.width * frame.height > 16_000_000 or frame.format not in (
                'PNG',
                'JPEG',
                'WEBP',
                'BMP',
            ):
                raise ValueError(f'Unsupported image on line {number}')
            yield frame.convert('RGB'), question.strip(), answer.strip()


def prepare_vision(plan, folder):
    images = folder / 'images'
    images.mkdir(parents=True, exist_ok=True)
    generate = counting if plan['generator'] == 'counting' else colors
    records = local_images(plan) if plan['dataset_path'] else generate(plan['examples'], plan['seed'])
    groups = {}
    rows = 0
    stored = 0
    for image, question, answer in records:
        rows += 1
        # Identical pixels belong to one split even across different paths and formats.
        key = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if key not in groups:
            groups[key] = {}
            path = images / (key + '.png')
            image.save(path)
            stored += path.stat().st_size
            if stored > 256 * 1024**2:
                raise ValueError('Decoded pipeline dataset exceeds 256 MiB')
        prompt = ' '.join(unicodedata.normalize('NFKC', question).split())
        if prompt in groups[key] and groups[key][prompt]['answer'] != answer:
            raise ValueError('Conflicting answers to the same image and question')
        groups[key].setdefault(
            prompt, {'image': f'images/{key}.png', 'question': question, 'answer': answer}
        )
    keys = list(groups)
    random.Random(plan['seed']).shuffle(keys)
    count = plan['holdout']
    if count >= len(keys):
        raise ValueError('Reserve fewer images. Training needs at least one distinct image.')

    def split(keys):
        return [row for key in keys for row in groups[key].values()]

    train, test = split(keys[count:]), split(keys[:count])
    if len(test) > 128:
        raise ValueError('Choose fewer validation images to keep at most 128 test questions.')
    digest = hashlib.sha256(json.dumps([train, test], sort_keys=True).encode()).hexdigest()
    if plan.get('split_sha', digest) != digest:
        raise ValueError('Image or split changed. Review the pipeline again.')
    for stage, items in [('sft', train), ('grpo', train), ('test', test)]:
        with (folder / f'{stage}.jsonl').open('w', encoding='utf-8') as stream:
            for row in items:
                print(json.dumps(row, ensure_ascii=False), file=stream)
    return {
        'rows': rows,
        'removed': rows - len(train) - len(test),
        'train': len(train),
        'test': len(test),
        'images': len(keys),
        'split_sha': digest,
        'prompt': train[0]['question'][:240],
        'answer': train[0]['answer'][:120],
        'image': thumbnail(folder / train[0]['image']),
    }


def thumbnail(path):
    with Image.open(path) as image:
        image.thumbnail((112, 112))
        buffer = io.BytesIO()
        image.save(buffer, format='PNG')
        return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def load_vision(plan, config):
    from homellm.training.vlm_common import load_vlm_processor

    from backend.services.vlm_runtime import load_model

    source = plan['model_path']
    processor = load_vlm_processor(source, config)
    model = load_model(source, {**config, 'training_backend': 'transformers'}, 'cuda')
    return model, processor


def encode_vision(processor, folder, row, device, config):
    from backend.services.vlm_runtime import generation_prompt

    messages = [
        {'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': row['question']}]}
    ]
    prompt = generation_prompt(processor, messages, config)
    path = folder / 'data' / row['image']
    with Image.open(path) as image:
        inputs = processor(
            text=[prompt],
            images=[[image.convert('RGB')]],
            return_tensors='pt',
            return_token_type_ids=False,
        )
    return inputs.to(device)
