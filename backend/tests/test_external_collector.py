import json
from pathlib import Path
import sys
import pytest
from backend.routes.environments import DataRequest
from backend.services.environments.agent_data import prepare


def test_installed_collector_runs_and_imports_owned_export(tmp_path):
    script=tmp_path/'collector.py'
    script.write_text("import sys,json\nfrom pathlib import Path\nout=Path(sys.argv[1]);out.mkdir(exist_ok=True)\n(out/'traces.jsonl').write_text(''.join(json.dumps({'task_id':str(i),'messages':[{'role':'user','content':'task '+str(i)},{'role':'assistant','content':'answer'}]})+'\\n' for i in range(int(sys.argv[2]))))\n")
    c=DataRequest(mode='generate',generator='external',collector_argv=json.dumps([sys.executable,str(script),'{output_dir}','{episodes}']),collector_cwd=str(tmp_path),limit=3,validation_fraction=0).model_dump()
    result=prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    assert result['counts']['train']==3 and result['invalid']==0
    assert (tmp_path/'out/collector-output/traces.jsonl').is_file()
    assert json.loads((tmp_path/'out/collector.json').read_text())['argv'][-1]=='3'


def test_collector_configuration_rejects_shell_and_escaping_output():
    with pytest.raises(ValueError,match='not a shell'):DataRequest(mode='generate',generator='external',collector_argv='["bash","{output_dir}"]')
    with pytest.raises(ValueError,match='relative'):DataRequest(mode='generate',generator='external',collector_argv='["collector","{output_dir}"]',collector_export='../outside.jsonl')
    with pytest.raises(ValueError,match='output_dir'):DataRequest(mode='generate',generator='external',collector_argv='["collector","traces.jsonl"]')


def test_collector_timeout_stops_its_owned_process_group(tmp_path):
    import os,time
    import psutil
    if os.name=='nt':pytest.skip('Process-group cleanup checked on POSIX')
    script=tmp_path/'slow_collector.py'
    script.write_text("import subprocess,sys,time\nfrom pathlib import Path\nchild=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)'])\nPath(sys.argv[1],'child.pid').write_text(str(child.pid))\ntime.sleep(30)\n")
    c=DataRequest(mode='generate',generator='external',collector_argv=json.dumps([sys.executable,str(script),'{output_dir}']),collector_timeout=5,limit=1,validation_fraction=0).model_dump()
    with pytest.raises(ValueError,match='time limit'):prepare(c,tmp_path/'out',tmp_path/'metrics.json')
    pid=int((tmp_path/'out/collector-output/child.pid').read_text())
    deadline=time.monotonic()+2
    while True:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return
        except psutil.NoSuchProcess:
            return  # The child can exit between constructing Process and reading its status.
        if time.monotonic() >= deadline:
            pytest.fail(f'Collector child {pid} is still running after the timeout')
        time.sleep(.05)
