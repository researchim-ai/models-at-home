"""Small deterministic visual tasks for the multi-frame VLM worker."""

import json
from pathlib import Path
import random
import tempfile


def visual_split(root, seed, count, validation):
    from PIL import Image, ImageDraw

    base = Path(root) / 'datasets' / 'online'
    base.mkdir(exist_ok=True, parents=True)
    directory = Path(tempfile.mkdtemp(prefix='visual-', dir=base))
    closed = Image.new('RGB', (160, 160), '#e9e9ed')
    draw = ImageDraw.Draw(closed)
    draw.rounded_rectangle((36, 16, 124, 144), radius=4, fill='#848994', outline='#21252d', width=4)
    draw.ellipse((101, 78, 112, 89), fill='#fdf2d4')
    closed.save(directory / 'closed.png')
    palette = dict(red='#d02025', blue='#1637da', green='#008520', yellow='#f5cb00')
    used = set()
    for split, size in [('validation', validation), ('train', count)]:
        with (directory / f'{split}.jsonl').open('x', encoding='utf-8') as out:
            for i in range(size):
                rng = random.Random(f'{seed}:{split}:{i}')
                color = rng.choice(list(palette))
                shape = rng.choice(['circle', 'square', 'triangle'])
                image = Image.new('RGB', (160, 160), 'white')
                draw = ImageDraw.Draw(image)
                while True:
                    x, y, r = rng.randint(64, 96), rng.randint(64, 96), rng.randint(32, 58)
                    identity = (color, shape, x, y, r)
                    if identity not in used:
                        used.add(identity)
                        break
                if shape == 'triangle':
                    draw.polygon([(x, y - r), (x - r, y + r), (x + r, y + r)], fill=palette[color])
                else:
                    paint = draw.ellipse if shape == 'circle' else draw.rectangle
                    paint((x - r, y - r, x + r, y + r), fill=palette[color])
                frame = f'{split}-{i:04d}.png'
                image.save(directory / frame)
                task = 'shape' if i % 2 else 'color'
                choices = 'circle, square or triangle' if i % 2 else 'red, blue, green or yellow'
                prompt = (
                    f'Locker {seed}-{split}-{i}. Send ACT open and end your turn. '
                    f'Then look at the new image. Return only the {task} ({choices}).'
                )
                record = dict(
                    image='closed.png',
                    question=prompt,
                    answer=shape if i % 2 else color,
                    task_name=task,
                    policy_tools=['ACT'],
                    required_tools=['ACT'],
                    observation_format='chat',
                    state_images={'open': frame},
                    environment=dict(
                        start='closed',
                        goal='open',
                        states={
                            'closed': dict(
                                observation='The locker is closed.', actions={'open': 'open'}
                            ),
                            'open': dict(observation=f'What is the {task}?'),
                        },
                    ),
                )
                out.write(json.dumps(record) + '\n')
    return dict(
        train=str(directory / 'train.jsonl'),
        validation=str(directory / 'validation.jsonl'),
        count=count,
        eval_count=validation,
    )
