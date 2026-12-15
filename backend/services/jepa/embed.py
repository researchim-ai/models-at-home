"""Run from the extracted archive with torch, numpy, Pillow and safetensors.

python embed.py image.png
python embed.py 0001.png 0002.png 0003.png 0004.png
"""
import json
from pathlib import Path
import sys

import torch
from safetensors.torch import load_file

from model import Encoder
from runtime import decode


@torch.inference_mode()
def embed(files):
    here = Path(__file__).resolve().parent
    config = json.loads((here / 'encoder.json').read_text())
    if len(files) != config['frames']:
        raise ValueError(f"Pass {config['frames']} RGB frame(s) in temporal order")
    encoder = Encoder(config['frames'], config['family'])
    encoder.load_state_dict(load_file(here / 'encoder.safetensors'))
    return encoder.eval()(decode(files, config['frames'])[None])[0]


if __name__ == '__main__':
    print(json.dumps(embed(sys.argv[1:]).tolist()))
