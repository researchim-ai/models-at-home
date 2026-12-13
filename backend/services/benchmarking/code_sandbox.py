"""Docker adapter for official EvalPlus/LiveCodeBench graders. No host exec fallback."""
import json
from pathlib import Path
import subprocess
import time
import tempfile
import uuid

IMAGE='models-at-home/benchmark-sandbox:v2-evalplus031-lcb28fef95'
CONTEXT=Path(__file__).parent/'sandbox'


def status():
    try:
        version=subprocess.run(['docker','version','--format','{{.Server.Version}}'],capture_output=True,text=True,timeout=5)
        if version.returncode:return {'ready':False,'detail':version.stderr[-1000:]}
        image=subprocess.run(['docker','image','inspect',IMAGE,'--format','{{.Id}}'],capture_output=True,text=True,timeout=5)
        return {'ready':image.returncode==0,'docker':version.stdout.strip(),'image':IMAGE,'image_id':image.stdout.strip() if image.returncode==0 else None,'detail':'Ready' if image.returncode==0 else 'Build the benchmark sandbox image from Benchmarking'}
    except (OSError,subprocess.TimeoutExpired) as error:return {'ready':False,'detail':str(error)}


def build(output,progress,cancelled):
    log=Path(output)/'sandbox-build.log'
    with log.open('w') as handle:
        proc=subprocess.Popen(['docker','build','--tag',IMAGE,str(CONTEXT)],stdout=handle,stderr=subprocess.STDOUT)
        while proc.poll() is None:
            if cancelled():proc.terminate();proc.wait(timeout=10);return {'stopped':True}
            progress({'status':'running','phase':'building_sandbox'});time.sleep(.5)
    if proc.returncode:raise ValueError('Sandbox build failed: '+log.read_text(errors='replace')[-4000:])
    return status()


def command(name):
    return ['docker','run','--rm','--interactive','--name',name,'--network','none','--read-only','--cap-drop','ALL','--security-opt','no-new-privileges',
            '--user','65534:65534','--pids-limit','64','--memory','1g','--cpus','1','--tmpfs','/tmp:rw,nosuid,nodev,size=256m',IMAGE]


def grade(payload,output,cancelled):
    name='mah-bench-'+uuid.uuid4().hex
    data=json.dumps(payload,allow_nan=False).encode()
    if len(data)>32*2**20:raise ValueError('Code grading payload exceeds 32 MiB')
    # TemporaryDirectory cleans after handles close, including on Windows.
    with tempfile.TemporaryDirectory(prefix=name+'-',dir=output) as temporary:
        work=Path(temporary)
        with (work/'stdin').open('wb+') as input_file,(work/'stdout').open('wb+') as out,(work/'stderr').open('wb+') as err:
            input_file.write(data);input_file.seek(0)
            proc=subprocess.Popen(command(name),stdin=input_file,stdout=out,stderr=err);deadline=time.monotonic()+100
            try:
                while proc.poll() is None:
                    if cancelled():raise InterruptedError('Stopped by user')
                    if time.monotonic()>deadline:raise ValueError('Code grader exceeded container wall time; reported as infrastructure error, not model failure')
                    if out.tell()>2**20 or err.tell()>2**20:raise ValueError('Code grader output limit exceeded')
                    time.sleep(.1)
                out.seek(0);err.seek(0);raw=out.read(2**20)
                if proc.returncode:raise ValueError('Isolated scorer failed: '+err.read(2000).decode(errors='replace'))
                result=json.loads(raw)
                if type(result.get('passed')) is not bool:raise ValueError('Scorer returned invalid pass status')
                return result
            finally:
                if proc.poll() is None:
                    try:subprocess.run(['docker','rm','--force',name],capture_output=True,timeout=10)
                    finally:
                        proc.terminate()
                        try:proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
