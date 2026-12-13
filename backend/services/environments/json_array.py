"""Incremental bounded JSON-array reader; never download an entire array before yielding."""
import json


def objects(handle,row_kind=None):
    decoder=json.JSONDecoder();buffer='';eof=False
    def fill():
        nonlocal buffer,eof
        chunk=handle.read(65536)
        if not chunk:eof=True
        buffer+=chunk
        if len(buffer)>8_000_000:raise ValueError('JSON array record exceeds 8 MB')
    fill();buffer=buffer.lstrip()
    if not buffer.startswith('['):raise ValueError('Expected a top-level JSON array')
    buffer=buffer[1:];first=True;after_comma=False
    while True:
        buffer=buffer.lstrip()
        while not buffer and not eof:fill();buffer=buffer.lstrip()
        if buffer.startswith(']'):
            if after_comma:raise ValueError('Trailing comma in JSON array')
            return
        if not first:
            if not buffer.startswith(','):raise ValueError('Expected comma in JSON array')
            buffer=buffer[1:].lstrip();after_comma=True
        while True:
            try:value,end=decoder.raw_decode(buffer);break
            except ValueError:
                if eof:raise ValueError('Incomplete or invalid JSON array record')
                fill()
        buffer=buffer[end:];first=False;after_comma=False
        if row_kind=='task_id' and not isinstance(value,dict):value={'task_index':value}
        if not isinstance(value,dict):raise ValueError('Expected JSON task objects')
        yield value
