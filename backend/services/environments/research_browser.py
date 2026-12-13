"""Local VLM collection with WebArena-Infinity's actual browser/action SDK and verifiers."""
import asyncio
import importlib.util
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from .research_rollouts import policy, json_action, screenshot, save_image, example, finish, finite_score


def selected_tasks(c, opts):
    root=Path(c['collector_cwd']).expanduser().resolve();app=root/opts['web_app']
    path=app/'real-tasks.json'
    if path.stat().st_size>8_000_000:raise ValueError('Browser task file exceeds 8 MB')
    tasks=json.loads(path.read_text())
    if not isinstance(tasks,list) or any(not isinstance(t,dict) or not all(t.get(k) for k in ('id','instruction','verify')) for t in tasks):
        raise ValueError('Expected browser tasks with id, instruction and verifier path')
    tasks=[t for t in tasks if t.get('difficulty')==opts['difficulty']]
    if opts.get('task_id'):
        ids=opts['task_id'].split(',');tasks=[t for t in tasks if t['id'] in ids]
    tasks=tasks[c.get('source_offset',0):c.get('source_offset',0)+c['limit']]
    if not tasks:raise ValueError('No browser tasks match difficulty/task IDs/offset')
    return app,tasks


def verifier(app, task):
    path=(app/task['verify']).resolve()
    if not path.is_relative_to(app.resolve()) or path.suffix!='.py' or not path.is_file():
        raise ValueError('Browser verifier must be a Python file inside the selected application')
    spec=importlib.util.spec_from_file_location('mah_browser_verifier',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.verify


def browser(c, opts, output, cancelled):
    """One episode per async loop: the outer SDK generator still enforces limits and owns raw export."""
    from vision_agents import VisionAgentBase
    import requests
    app,tasks=selected_tasks(c,opts)
    with socket.socket() as reserve:
        reserve.bind(('127.0.0.1',0));port=reserve.getsockname()[1]
    url='http://127.0.0.1:'+str(port)
    # Do not call upstream start_server: it kills unrelated listeners on the selected port.
    log=(output/'browser-server.log').open('w')
    process=subprocess.Popen([sys.executable,'server.py','--port',str(port)],cwd=app,stdout=log,stderr=subprocess.STDOUT)
    try:
        deadline=time.monotonic()+20
        while True:
            if cancelled():return
            if process.poll() is not None:raise ValueError('Browser application exited; see browser-server.log')
            try:
                ready=requests.get(url,timeout=2).status_code==200
            except requests.RequestException:ready=False
            if ready:break
            if time.monotonic()>deadline:raise ValueError('Browser application did not become ready within 20 seconds')
            time.sleep(.2)
        for episode,task in enumerate(tasks):
            if cancelled():break
            yield asyncio.run(episode_rollout(c,opts,output,cancelled,episode,task,app,url,VisionAgentBase))
    finally:
        if process.poll() is None:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
        log.close()


async def episode_rollout(c, opts, output, cancelled, episode, task, app, url, agent_type):
    import requests
    agent=agent_type(max_steps=c['rollout_steps'],headless=True)
    try:
        # setup loads the app first, allowing upstream JavaScript to register the initial seed state.
        await agent.setup(url)
        reset=requests.post(url+'/api/reset',timeout=10);reset.raise_for_status()
        await agent.restart_session()  # Reload the application after reset; do not train on a stale page.
        system=('Control the simulated browser app using the current screenshot. Return a JSON object '
                '{"type":"click","x":100,"y":100} or another supported action, or {"done":true}. '
                'Actions: click(x,y), double_click(x,y), input(x,y,text,clear,press_enter), '
                'scroll(x,y,direction,amount), key(keys), hover(x,y), drag(x,y,dest_x,dest_y), go_back(), wait(seconds). '
                'Coordinates are CSS pixels matching the original screenshot. Wait seconds must be between 0 and 5. '
                'Stay inside the simulated application.')
        messages=[{'role':'system','content':system},{'role':'user','content':task['instruction']}]
        examples=[];terminated=False
        for step in range(c['rollout_steps']):
            if cancelled():break
            image=screenshot(await agent.take_screenshot());path=save_image(output,episode,step,image)
            messages[-1]['content']+='\nCurrent screenshot: '+str(image.width)+'x'+str(image.height)
            response=await asyncio.to_thread(policy,c,messages,image);action=json_action(response)
            if action.get('done') is not True:
                if action.get('type') not in ('click','double_click','input','scroll','key','hover','drag','go_back','wait'):
                    raise ValueError('Unsupported browser action; use a documented coordinate action or done')
                if action.get('type')=='wait' and (type(action.get('seconds',1)) not in (int,float) or not 0<=action.get('seconds',1)<=5):
                    raise ValueError('Browser wait must be between zero and five seconds')
            examples.append(example(messages,response,path));messages.append({'role':'assistant','content':response})
            if action.get('done') is True:terminated=True;break
            await agent.execute_action(action)
            messages.append({'role':'user','content':'Next browser observation. Previous action executed.'})
        if cancelled():
            return finish(c,str(task['id']),episode,messages,examples,None,False)
        passed,detail=verifier(app,task)(url)
        score=finite_score(passed)
        return finish(c,opts['web_app']+':'+str(task['id']),episode,messages,examples,score,terminated,
                      {'source_split':task.get('split','unspecified'),'verifier_message':str(detail)})
    finally:
        await agent.teardown()
