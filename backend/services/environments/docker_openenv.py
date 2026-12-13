"""Start only Studio-owned official OpenEnv containers, bound to localhost."""
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import time
import uuid
from .openenv_profiles import DOCKER_REPOS


@contextmanager
def server(c,output,cancelled=lambda:False):
    from .openenv_runtime import action_schema
    repo=c.get('environment_repo')
    if repo=='openenv/terminus_env':raise ValueError('Current Terminus requires E2B_API_KEY and an independently configured server; use an external OpenEnv URL, not managed Docker')
    if repo not in DOCKER_REPOS:raise ValueError('Choose an approved official OpenEnv Space')
    image='registry.hf.space/'+repo.replace('/','-').replace('_','-')+':latest'
    identity=uuid.uuid4().hex;name='mah-openenv-'+identity
    def run(args,**kwargs):return subprocess.run(['docker',*args],text=True,check=True,timeout=kwargs.pop('timeout',30),**kwargs)
    try:
        run(['version','--format','{{.Server.Version}}'],capture_output=True,timeout=10)
        print('Pulling official OpenEnv image: '+image,flush=True)
        run(['pull',image],timeout=1200)
        if cancelled():raise ValueError('Collection stopped before container startup')
        # No host mounts, Docker socket, privileged mode or host networking.
        run(['run','-d','--rm','--name',name,'--label','mah.openenv='+identity,'--publish','127.0.0.1::8000','--cpus',str(c.get('environment_cpus',2)),'--memory',str(c.get('environment_memory_gb',4))+'g','--pids-limit','512',image],capture_output=True)
        inspect=json.loads(run(['inspect',name],capture_output=True).stdout)[0]
        port=inspect['NetworkSettings']['Ports']['8000/tcp'][0]['HostPort'];url='http://127.0.0.1:'+str(port)
        c['_container_image_digest']=inspect['Image']
        Path(output,'openenv-container.json').write_text(json.dumps({'name':name,'owner':identity,'image':image,'digest':inspect['Image'],'url':url}))
        print('OpenEnv container starting at '+url,flush=True)
        deadline=time.monotonic()+120;last_error=''
        while time.monotonic()<deadline:
            if cancelled():raise ValueError('Collection stopped during container startup')
            try:action_schema(url,use_token=False);break
            except (ValueError,OSError) as error:last_error=str(error);time.sleep(1)
        else:
            logs=run(['logs','--tail','40',name],capture_output=True)
            raise ValueError('Container did not expose a compatible OpenEnv /schema: '+last_error+'\n'+logs.stdout[-3000:]+logs.stderr[-3000:])
        yield url
    except subprocess.CalledProcessError as error:
        raise ValueError('OpenEnv Docker command failed: '+(error.stderr or str(error))[-3000:]) from error
    finally:
        try:
            check=run(['inspect','--format','{{json .Config.Labels}}',name],capture_output=True)
            if json.loads(check.stdout).get('mah.openenv')==identity:run(['rm','-f',name],capture_output=True)
        except (OSError,ValueError,subprocess.SubprocessError):pass
