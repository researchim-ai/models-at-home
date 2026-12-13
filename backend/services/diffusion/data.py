"""Bounded, validated local datasets; image paths are relative to their JSONL."""
import json
from pathlib import Path
from PIL import Image, ImageOps
import torch


def records(path):
    path=Path(path)
    if not path.is_file():raise ValueError('Dataset must be a local JSONL or TXT file')
    if path.stat().st_size>100_000_000:raise ValueError('Dataset exceeds the 100 MB loader limit; split it into shards')
    rows=[]
    with path.open(encoding='utf-8') as stream:
        for line_number,line in enumerate(stream,1):
            if not line.strip():continue
            try:row=json.loads(line) if path.suffix.lower()=='.jsonl' else {'text':line.strip()}
            except ValueError as exc:raise ValueError(f'Invalid JSON at line {line_number}') from exc
            if not isinstance(row,dict):raise ValueError(f'Line {line_number} must be an object')
            rows.append(row)
            if len(rows)>50000:raise ValueError('At most 50,000 examples per loaded dataset; split into shards')
    if not rows:raise ValueError('Dataset is empty')
    return rows


def image_rows(path,size,caption_required=False):
    path=Path(path)
    if path.is_dir():
        if caption_required:raise ValueError('Text-to-image tuning requires JSONL with image and caption fields')
        files=[]
        for file in path.rglob('*'):
            if file.suffix.lower() in ('.png','.jpg','.jpeg','.webp') and file.is_file():
                files.append(file)
                if len(files)>50000:raise ValueError('Image folder exceeds 50,000 images')
        rows=[{'image':str(file.resolve())} for file in sorted(files)]
    else:rows=records(path)
    if not rows:raise ValueError('No images found')
    result=[]
    for index,row in enumerate(rows):
        if not isinstance(row.get('image'),str):raise ValueError(f'Row {index+1}: image path is required')
        image=Path(row['image']).expanduser()
        if not image.is_absolute():image=path.parent/image
        caption=row.get('caption','')
        if not isinstance(caption,str) or (caption_required and not caption.strip()):raise ValueError(f'Row {index+1}: nonempty caption required')
        try:
            with Image.open(image) as source:
                if source.width*source.height>40_000_000:raise ValueError('Image exceeds 40 MP')
                source.load()
        except (OSError,ValueError) as exc:raise ValueError(f'Row {index+1}: {exc}') from exc
        result.append({'image':str(image.resolve()),'caption':caption})
    return result


def load_image(path,size):
    import numpy as np
    with Image.open(path) as source:
        image=ImageOps.fit(ImageOps.exif_transpose(source).convert('RGB'),(size,size))
        array=np.array(image,dtype='float32')/127.5-1
    return torch.from_numpy(array).permute(2,0,1)


def text_rows(path,seq_len,tokenizer=None):
    encode=(lambda value: tokenizer.encode(value,add_special_tokens=False)) if tokenizer else (lambda value:list(value.encode('utf-8')))
    bos=[] if tokenizer else [256]
    eos=[tokenizer.eos_token_id] if tokenizer and tokenizer.eos_token_id is not None else ([] if tokenizer else [257])
    rows=[]
    for index,row in enumerate(records(path)):
        if isinstance(row.get('text'),str) and row['text'].strip():
            ids=(bos+encode(row['text'])+eos)[:seq_len];start=len(bos)
        elif isinstance(row.get('prompt'),str) and isinstance(row.get('response'),str) and row['response'].strip():
            prompt=row['prompt']
            if tokenizer and getattr(tokenizer,'chat_template',None):
                prompt=tokenizer.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True)
            prefix=bos+encode(prompt);start=len(prefix)
            ids=(prefix+encode(row['response'])+eos)[:seq_len]
        else:raise ValueError(f'Row {index+1}: expected text or prompt/response strings')
        if len(ids)<=start:raise ValueError(f'Row {index+1}: no target tokens after truncation; increase sequence length or shorten prompt')
        rows.append((ids,start))
    return rows


def text_batch(rows,device,pad_id):
    length=max(len(row[0]) for row in rows)
    ids=torch.full((len(rows),length),pad_id,dtype=torch.long,device=device)
    attention=torch.zeros_like(ids,dtype=torch.bool);eligible=torch.zeros_like(attention)
    for index,(tokens,start) in enumerate(rows):
        ids[index,:len(tokens)]=torch.tensor(tokens,device=device)
        attention[index,:len(tokens)]=True;eligible[index,start:len(tokens)]=True
    return ids,eligible,attention
