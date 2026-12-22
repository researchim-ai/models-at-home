import { describe, expect, it, vi } from 'vitest'
import { createHash } from 'crypto'
import fs from 'fs'
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'fs'
import { tmpdir } from 'os'
import path from 'path'
import net from 'net'
import { spawn } from 'child_process'
import { terminateChild } from '../../electron/process'
import { managedRuntimeRoot, cleanPythonEnvironment, needsNativeInstallation } from '../../electron/native-paths'
import { activeManagedPython, environmentPython, NativeSetup, studioRequirements, torchArguments, verifyArchive } from '../../electron/setup'

describe('managed Native environment',()=>{
  it('reassembles fragmented installer output and strips terminal escapes', async () => {
    const root=mkdtempSync(path.join(tmpdir(),'mah-setup-log-'))
    try {
      const setup=new NativeSetup(root,process.cwd(),process.cwd())
      const script=String.raw`
        const line = Buffer.from('\x1b[32mПакет\x1b[0m\r\nверсия')
        process.stderr.write(line.subarray(0,6))
        setTimeout(() => process.stderr.write(line.subarray(6)), 30)
      `
      await setup['command'](process.execPath, ['-e',script], process.env)
      expect(setup.status().logs.slice(-2)).toEqual(['Пакет','версия'])
    } finally { rmSync(root,{recursive:true,force:true}) }
  })
  it('keeps CUDA-only xformers out of Windows CPU installs without dropping Unsloth on CUDA', () => {
    const cpu=studioRequirements('cpu','win32')
    const cuda=studioRequirements('cuda128','win32')
    const base=fs.readFileSync(cpu, 'utf8')
    const full=fs.readFileSync(cuda, 'utf8')
    expect(base).toContain('lerobot==')
    expect(base).not.toMatch(/^(unsloth|xformers)/m)
    expect(full).toContain('-r '+path.basename(cpu))
    expect(full).toMatch(/^unsloth==/m)
    expect(studioRequirements('cpu','linux')).toBe(cuda)
  })
  it('rejects a CPU profile for Cosmos without changing an environment',async()=>{
    const setup=new NativeSetup('/tmp/unused-cosmos',process.cwd(),process.cwd(),()=>{},'cosmos')
    await expect(setup.install('cpu')).rejects.toThrow('Cosmos requires')
    expect(setup.status().running).toBe(false)
  })
  it('rejects a CPU setup with only 6 GiB free before downloading',async()=>{
    const root=mkdtempSync(path.join(tmpdir(),'mah-low-disk-'))
    const stat=fs.statfsSync(root)
    const disk=vi.spyOn(fs,'statfsSync').mockReturnValue({...stat,bavail:Math.floor(6*1024**3/stat.bsize)})
    const download=vi.spyOn(globalThis,'fetch').mockRejectedValue(new Error('Unexpected download'))
    try {
      const setup=new NativeSetup(root,process.cwd(),process.cwd())
      await expect(setup.install('cpu')).rejects.toThrow('8 GiB')
      expect(download).not.toHaveBeenCalled()
    }finally{disk.mockRestore();download.mockRestore();rmSync(root,{recursive:true,force:true})}
  })
  it('checks archive integrity before execution',()=>{
    const bytes=Buffer.from('official archive fixture')
    verifyArchive(bytes,createHash('sha256').update(bytes).digest('hex'))
    expect(()=>verifyArchive(bytes,'0'.repeat(64))).toThrow('SHA256')
  })
  it('selects official device wheels and rejects unsupported combinations',()=>{
    expect(torchArguments('cpu','linux','x64')).toContain('https://download.pytorch.org/whl/cpu')
    expect(torchArguments('cuda128','win32','x64')).toContain('https://download.pytorch.org/whl/cu128')
    expect(torchArguments('cpu','darwin','arm64')).not.toContain('--index-url')
    expect(()=>torchArguments('cuda128','darwin','arm64')).toThrow('CUDA')
    expect(()=>torchArguments('cpu','darwin','x64')).toThrow('custom MAH_PYTHON')
    expect(environmentPython('C:\\Users\\Анна Иванова\\env','win32')).toBe('C:\\Users\\Анна Иванова\\env\\Scripts\\python.exe')
  })
  it('uses LocalAppData on Windows including spaces, Unicode and a relocated profile',()=>{
    const options={platform:'win32' as const,home:'C:\\Users\\Анна Иванова',userData:'C:\\Users\\Анна Иванова\\AppData\\Roaming\\Studio',env:{LOCALAPPDATA:'D:\\Локальные данные'}}
    expect(managedRuntimeRoot(options)).toBe('D:\\Локальные данные\\models-at-home-studio\\runtimes')
    expect(managedRuntimeRoot({...options,env:{}})).toBe('C:\\Users\\Анна Иванова\\AppData\\Local\\models-at-home-studio\\runtimes')
    expect(managedRuntimeRoot({...options,env:{LOCALAPPDATA:'relative'}})).toBe(managedRuntimeRoot({...options,env:{}}))
  })
  it('uses XDG_DATA_HOME on Linux and rejects relative XDG paths',()=>{
    const options={platform:'linux' as const,home:'/home/anna',userData:'/home/anna/.config/studio',env:{}}
    expect(managedRuntimeRoot(options)).toBe('/home/anna/.local/share/models-at-home-studio/runtimes')
    expect(managedRuntimeRoot({...options,env:{XDG_DATA_HOME:'/mnt/данные'}})).toBe('/mnt/данные/models-at-home-studio/runtimes')
    expect(managedRuntimeRoot({...options,env:{XDG_DATA_HOME:'relative'}})).toBe(managedRuntimeRoot(options))
  })
  it('removes inherited Python/Conda settings case-insensitively and keeps Windows PATH',()=>{
    const original={Path:'C:\\Windows\\System32',PythonHome:'broken',PYTHONPATH:'old site',PIP_INDEX_URL:'private',CONDA_PREFIX:'old',VIRTUAL_ENV:'old',UV_PYTHON:'system'}
    const clean=cleanPythonEnvironment(original)
    expect(clean).toEqual({Path:original.Path,PYTHONNOUSERSITE:'1',PYTHONUNBUFFERED:'1',PYTHONUTF8:'1'})
    expect(original.PYTHONPATH).toBe('old site')
  })
  it('bootstraps missing/broken Python only after a Native choice',()=>{
    expect(needsNativeInstallation('native',null,false)).toBe(true)
    expect(needsNativeInstallation('auto',null,false)).toBe(false)
    expect(needsNativeInstallation('docker',null,false)).toBe(false)
    expect(needsNativeInstallation('native','/working/python',false)).toBe(false)
    expect(needsNativeInstallation('native',null,true)).toBe(false)
  })
  it('accepts only an existing interpreter inside the managed envs directory',()=>{
    const root=mkdtempSync(path.join(tmpdir(),'mah-setup-marker-'))
    try {
      writeFileSync(path.join(root,'active.json'),JSON.stringify({environment:'../../system'}))
      expect(activeManagedPython(root)).toBeNull()
      const python=environmentPython(path.join(root,'envs','native-good'))
      mkdirSync(path.dirname(python),{recursive:true});writeFileSync(python,'fixture')
      writeFileSync(path.join(root,'active.json'),JSON.stringify({environment:'native-good'}))
      expect(activeManagedPython(root)).toBe(python)
    }finally{rmSync(root,{recursive:true,force:true})}
  })
  it.each(['studio','cosmos'] as const)('cancels %s download and preserves the previous environment marker',async(flavor)=>{
    const root=mkdtempSync(path.join(tmpdir(),'mah-setup-cancel-'))
    const marker=JSON.stringify({environment:'previous-good'})
    writeFileSync(path.join(root,'active.json'),marker)
    // Exercise download cancellation even on CI hosts with <25 GiB free.
    const stat=fs.statfsSync(root)
    const disk=vi.spyOn(fs,'statfsSync').mockReturnValue({...stat,bavail:Math.ceil(32*1024**3/stat.bsize)})
    const download=vi.spyOn(globalThis,'fetch').mockImplementation((_url,options)=>new Promise((_resolve,reject)=>{
      options?.signal?.addEventListener('abort',()=>reject(new Error('cancelled')),{once:true})
    }))
    try {
      const setup=new NativeSetup(root,process.cwd(),process.cwd(),()=>{},flavor)
      const installing=setup.install(flavor==='cosmos'?'cuda128':'cpu').catch(error=>error)
      await setup.cancel();await installing
      expect(setup.status().phase).toBe('cancelled')
      expect(fs.readFileSync(path.join(root,'active.json'),'utf8')).toBe(marker)
    }finally{disk.mockRestore();download.mockRestore();rmSync(root,{recursive:true,force:true})}
  })
  it.runIf(process.env.MAH_SETUP_SMOKE==='1')('downloads Python, installs the CPU environment and verifies actual backward',async()=>{
    const root=path.resolve(process.env.MAH_SETUP_SMOKE_ROOT ?? path.join(tmpdir(),'mah setup проверка','runtime'))
    const studio=path.resolve(process.env.MAH_SETUP_RESOURCES || process.cwd())
    const setup=new NativeSetup(root,studio,path.join(studio,'models-at-home'),state=>{
      const last=state.logs.at(-1)
      if(last)process.stdout.write(`[${state.phase}] ${last}\n`)
    })
    const python=await setup.install('cpu')
    expect(activeManagedPython(root)).toBe(python)
    expect(setup.status().phase).toBe('ready')
    expect(python.startsWith(root)).toBe(true)
    // Verify the same absolute interpreter can boot the project and run its notebook kernel.
    const port=await new Promise<number>((resolve,reject)=>{
      const socket=net.createServer();socket.once('error',reject)
      socket.listen(0,'127.0.0.1',()=>{const address=socket.address() as net.AddressInfo;socket.close(()=>resolve(address.port))})
    })
    const workspace=path.join(root,'api-workspace')
    let logs=''
    const child=spawn(python,['-m','uvicorn','backend.api:app','--host','127.0.0.1','--port',String(port)],{
      cwd:studio,detached:process.platform!=='win32',windowsHide:true,
      env:{...cleanPythonEnvironment(process.env),MODELS_AT_HOME_ROOT:workspace,MAH_API_TOKEN:'native-smoke',PYTHONPATH:[studio,path.join(studio,'models-at-home')].join(path.delimiter)},
      stdio:['ignore','pipe','pipe'],
    })
    child.stdout!.on('data',chunk=>{logs+=chunk});child.stderr!.on('data',chunk=>{logs+=chunk})
    const call=async(url:string,body?:unknown,method=body?'POST':'GET')=>{
      const response=await fetch(`http://127.0.0.1:${port}/api/${url}`,{method,headers:{'X-Studio-Token':'native-smoke','Content-Type':'application/json'},...(body?{body:JSON.stringify(body)}:{}),signal:AbortSignal.timeout(30000)})
      expect(response.ok,await response.clone().text()).toBe(true)
      return response.json()
    }
    try {
      let healthy=false
      for(let attempt=0;attempt<100;attempt++) {
        if(child.exitCode!==null)throw new Error(logs)
        try {await call('system/health');healthy=true;break}catch {await new Promise(resolve=>setTimeout(resolve,250))}
      }
      expect(healthy,logs).toBe(true)
      await call('notebooks/document',{path:'smoke.ipynb',notebook:{nbformat:4,nbformat_minor:5,metadata:{},cells:[]}},'PUT')
      const session=await call('notebooks/sessions',{path:'smoke.ipynb'})
      const code = [
        'import sys, pycosat',
        'assert pycosat.solve([[1], [-1]]) == "UNSAT"',
        ...(process.env.MAH_REQUIRE_RELEASE_WHEEL === '1' ? [
          'import json, importlib.metadata',
          'origin = json.loads(importlib.metadata.distribution("pycosat").read_text("direct_url.json"))',
          'assert origin["url"].startswith("file:") and origin["url"].endswith(".whl")',
        ] : []),
        'print(sys.executable)',
      ].join('\n')
      await call(`notebooks/sessions/${session.id}/execute`,{cell_id:'check',code})
      let result
      for(let attempt=0;attempt<100;attempt++) {
        result=await call(`notebooks/sessions/${session.id}`)
        if(result.execution?.status!=='running')break
        await new Promise(resolve=>setTimeout(resolve,100))
      }
      expect(result.execution.status).toBe('ok')
      expect(result.execution.outputs.some((output:{text?:string})=>output.text?.includes(python))).toBe(true)
      await call(`notebooks/sessions/${session.id}`,undefined,'DELETE')
    }finally{await terminateChild(child);rmSync(workspace,{recursive:true,force:true})}

  },900000)
})
