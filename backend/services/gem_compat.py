"""Build an auditable GEM metadata compatibility wheel; upstream Python code is unchanged.

Upstream 0.1.0 incorrectly excludes Python 3.12 patch releases and selects one
Math-Verify parser extra. Studio uses its supported ANTLR 4.9.3 parser alongside
Hydra/OmegaConf. This derivative has a distinct local version and a rebuilt RECORD.
"""
import base64,csv,hashlib,io,json,re,urllib.request,zipfile
from pathlib import Path

SOURCE_URL='https://files.pythonhosted.org/packages/9f/f0/243ab1eef1539b733a625c2857ce4d03be3293d5ab0def4518e7e67315e3/gem_llm-0.1.0-py3-none-any.whl'
SOURCE_SHA256='4f0320fd8e3a7838bd8385e95e5928af688cd007ee7c61357c7216fcac5cbb13'
VERSION='0.1.0+mah.1'


def build_wheel(directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    wheel=directory/f'gem_llm-{VERSION}-py3-none-any.whl'
    with urllib.request.urlopen(SOURCE_URL,timeout=60) as response:raw=response.read(2_000_001)
    if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256:raise ValueError('GEM upstream wheel SHA256 mismatch')
    source=zipfile.ZipFile(io.BytesIO(raw));files={}
    for name in source.namelist():
        if name.endswith('/') or name.endswith('/RECORD'):continue
        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Unsafe GEM wheel member')
        value=source.read(name)
        renamed=name.replace('gem_llm-0.1.0.dist-info/',f'gem_llm-{VERSION}.dist-info/')
        if name.endswith('/METADATA'):
            text=value.decode().replace('Version: 0.1.0\n',f'Version: {VERSION}\n')
            text,count=re.subn(r'^Requires-Python:.*$', 'Requires-Python: >=3.10,<3.13',text,flags=re.M)
            if count!=1:raise ValueError('Missing GEM Python metadata')
            text=text.replace('Requires-Dist: math-verify[antlr4_13_2]','Requires-Dist: math-verify[antlr4-9-3]==0.9.0')
            if f'Version: {VERSION}\n' not in text or 'math-verify[antlr4_13_2]' in text:raise ValueError('Unexpected GEM metadata')
            value=text.encode()
        files[renamed]=value
    files[f'gem_llm-{VERSION}.dist-info/STUDIO_PATCH.json']=json.dumps({'source':SOURCE_URL,'sha256':SOURCE_SHA256,'changes':['Requires-Python patch-release bound','Math-Verify parser extra'],'python_sources_changed':False},indent=2).encode()
    record=io.StringIO();writer=csv.writer(record,lineterminator='\n')
    for name,value in files.items():writer.writerow([name,'sha256='+base64.urlsafe_b64encode(hashlib.sha256(value).digest()).rstrip(b'=').decode(),len(value)])
    record_name=f'gem_llm-{VERSION}.dist-info/RECORD';writer.writerow([record_name,'','']);files[record_name]=record.getvalue().encode()
    with zipfile.ZipFile(wheel,'w',compression=zipfile.ZIP_DEFLATED) as archive:
        for name,value in files.items():archive.writestr(name,value)
    return wheel
