/** Self-contained Native installer: Node -> verified uv -> managed CPython -> venv.
 * Never runs pip in system Python and never changes PATH or global packages.
 */
import fs from 'fs'
import { createInterface } from 'node:readline'
import { stripVTControlCharacters } from 'node:util'
import path from 'path'
import { createHash, randomUUID } from 'crypto'
import { spawn, type ChildProcess } from 'child_process'
import { unzipSync } from 'fflate'
import { terminateChild } from './process'
import { environmentPython, cleanPythonEnvironment } from './native-paths'
export { environmentPython } from './native-paths'

export type SetupProfile = 'cpu' | 'cuda128'
export type SetupFlavor = 'studio' | 'cosmos'
export type SetupStatus = {
  phase: string; running: boolean; root: string; python: string | null
  profile: SetupProfile | null; error: string | null; logs: string[]
}
const UV_VERSION = '0.9.13'
// SHA256 digests from https://pypi.org/pypi/uv/0.9.13/json.
const UV_ASSETS: Record<string, [string, string]> = {
  'linux-x64': ['da/e5/148ab5edb339f5833d04f0bcb8380a53e8b19bd5f091ae67222ed188b393/uv-0.9.13-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl', '6627d0abbaf58f9ff6e07e3f8522d65421230969aa2d7b10421339f0cb30dec4'],
  'linux-arm64': ['36/ee/f9db8cb69d584b8326b3e0e60e5a639469cdebac76e7f4ff5ba7c2c6fe6c/uv-0.9.13-py3-none-manylinux_2_17_aarch64.manylinux2014_aarch64.musllinux_1_1_aarch64.whl', '6a641ed7bcc8d317d22a7cb1ad0dfa41078c8e392f6f9248b11451abff0ccf50'],
  'darwin-arm64': ['a3/d1/0f0c8dc2125709a8e072b73e5e89da9f016d492ca88b909b23b3006c2b51/uv-0.9.13-py3-none-macosx_11_0_arm64.whl', '318d0b9a39fa26f95a428a551d44cbefdfd58178954a831669248a42f39d3c75'],
  'win32-x64': ['2f/e0/718b433acf811388e309936524be5786b8e0cc8ff23128f9cc29a34c075b/uv-0.9.13-py3-none-win_amd64.whl', '5732cd0fe09365fa5ad2c0a2d0c007bb152a2aa3c48e79f570eec13fc235d59d'],
}
export function activeManagedPython(root: string): string | null {
  try {
    const value = JSON.parse(fs.readFileSync(path.join(root, 'active.json'), 'utf8'))
    const folder = path.resolve(root, 'envs', value.environment)
    if (typeof value.environment !== 'string' || path.dirname(folder) !== path.resolve(root, 'envs')) return null
    const python = environmentPython(folder)
    return fs.existsSync(python) ? python : null
  } catch { return null }
}
export function verifyArchive(bytes: Uint8Array, expected: string): void {
  if (createHash('sha256').update(bytes).digest('hex') !== expected) throw new Error('uv SHA256 verification failed; downloaded file was not executed')
}
export function studioRequirements(profile: SetupProfile, platform = process.platform): string {
  // A CUDA-only xformers wheel breaks even Diffusers imports on Windows CPU.
  return platform === 'win32' && profile === 'cpu'
    ? 'backend/requirements-unified-base.txt'
    : 'backend/requirements-unified.txt'
}

export function torchArguments(profile: SetupProfile, platform = process.platform, arch = process.arch): string[] {
  if (!UV_ASSETS[`${platform}-${arch}`]) throw new Error('Managed Native setup supports Linux x64/arm64, Windows x64 and Apple Silicon. Use a custom MAH_PYTHON environment on other platforms.')
  if (profile === 'cuda128' && (platform === 'darwin' || arch !== 'x64')) throw new Error('The CUDA 12.8 profile requires Linux/Windows x64 and an NVIDIA driver supporting CUDA 12.8.')
  return ['torch==2.9.1', 'torchvision==0.24.1', ...(platform === 'darwin' ? [] : ['--index-url', `https://download.pytorch.org/whl/${profile === 'cpu' ? 'cpu' : 'cu128'}`])]
}
export const NATIVE_IMPORT_PROBE = 'import fastapi, uvicorn, psutil, accelerate, numpy, scipy, pandas, sklearn, torch, torchvision, datasets, peft, ipykernel, matplotlib; from transformers import AutoTokenizer, AutoModelForCausalLM; from importlib.metadata import version; assert all(version(k)==v for k,v in {"transformers":"5.17.0","peft":"0.22.0","diffusers":"0.43.0","lerobot":"0.7.0"}.items()), "Repair Native: the unified Studio profile is required"'

export const VERIFY_PYTHON = `${NATIVE_IMPORT_PROBE}
import sys, os, pathlib, tempfile, numpy, pandas, scipy, sklearn, torch, torchvision, fastapi, uvicorn, psutil, accelerate, datasets, peft, ipykernel, matplotlib
if sys.platform == 'win32' and torch.version.cuda is None:
    from diffusers import AutoencoderKLWan
    from lerobot.policies.act.modeling_act import ACTPolicy
from transformers import AutoTokenizer, AutoModelForCausalLM, GPT2Config, GPT2LMHeadModel
m=GPT2LMHeadModel(GPT2Config(n_layer=1,n_head=2,n_embd=16,vocab_size=32,n_positions=16,bos_token_id=1,eos_token_id=2))
x=torch.randint(0,32,(1,8)); loss=m(x,labels=x).loss; loss.backward()
assert torch.isfinite(loss)
assert pathlib.Path(sys.base_prefix).resolve().is_relative_to(pathlib.Path(os.environ['UV_PYTHON_INSTALL_DIR']).resolve()), 'Expected managed Python, not a system interpreter'
with tempfile.TemporaryDirectory(prefix='mah-unicode-') as d:
 p=pathlib.Path(d)/'данные с пробелами.txt'; p.write_text('проверка',encoding='utf-8'); assert p.read_text(encoding='utf-8')=='проверка'
from backend.api import app
assert app.routes, 'Project API routes were not loaded'
print('Verified:',sys.executable,'NumPy',numpy.__version__,'sklearn',sklearn.__version__,'torch',torch.__version__,flush=True)
`

export const VERIFY_COSMOS = `import sys, os, pathlib, json
assert pathlib.Path(sys.base_prefix).resolve().is_relative_to(pathlib.Path(os.environ['UV_PYTHON_INSTALL_DIR']).resolve()), 'Expected managed Python'
from backend.services.cosmos_environment_probe import verify
print('Verified Cosmos runtime:',sys.executable,json.dumps(verify()),flush=True)
`

export class NativeSetup {
  private state: SetupStatus
  private controller: AbortController | null = null
  private child: ChildProcess | null = null
  private task: Promise<string> | null = null
  constructor(readonly root: string, readonly studioRoot: string, readonly runtimeRoot: string, private changed: (state: SetupStatus) => void = () => {}, readonly flavor: SetupFlavor = 'studio') {
    this.state = {phase:'idle',running:false,root,python:activeManagedPython(root),profile:null,error:null,logs:[]}
  }
  status(): SetupStatus { return {...this.state,logs:[...this.state.logs]} }
  private update(patch: Partial<SetupStatus>) { this.state={...this.state,...patch}; this.changed(this.status()) }
  private log(value: string) {
    const lines=value.replace(/\r/g,'\n').split('\n').filter(Boolean)
    if (!lines.length) return
    this.state.logs=[...this.state.logs,...lines].slice(-250)
    fs.appendFileSync(path.join(this.root,'install.log'),lines.join('\n')+'\n')
    this.changed(this.status())
  }
  private async command(executable: string, args: string[], env: NodeJS.ProcessEnv, cwd = this.studioRoot): Promise<void> {
    this.controller?.signal.throwIfAborted()
    this.log(`> ${path.basename(executable)} ${args[0] === '-c' ? '[verify ML imports and backward]' : args.join(' ')}`)
    await new Promise<void>((resolve,reject) => {
      const child=spawn(executable,args,{cwd,env,windowsHide:true,detached:process.platform!=='win32',stdio:['ignore','pipe','pipe']})
      this.child=child
      // A Windows pipe can split ANSI sequences and UTF-8 characters across chunks.
      for (const input of [child.stdout!, child.stderr!]) {
        createInterface({input, crlfDelay: Infinity}).on('line', line => this.log(stripVTControlCharacters(line)))
      }
      child.once('error',reject)
      child.once('close',code=>{if(this.child===child)this.child=null; code===0?resolve():reject(new Error(`Installer command failed (exit ${code}).\n${this.state.logs.slice(-8).join('\n')}`))})
    })
    this.controller?.signal.throwIfAborted()
  }
  install(profile: SetupProfile): Promise<string> {
    if(this.task) return Promise.reject(new Error('An environment installation is already running'))
    if(this.flavor==='cosmos' && profile!=='cuda128')return Promise.reject(new Error('Cosmos requires the NVIDIA CUDA 12.8 profile'))
    if(!['cpu','cuda128'].includes(profile)) return Promise.reject(new Error('Invalid setup profile'))
    this.controller=new AbortController()
    this.task=this.perform(profile).finally(()=>{this.task=null;this.controller=null})
    return this.task
  }
  async cancel(): Promise<void> {
    if(!this.task)return
    this.controller?.abort(new Error('Installation cancelled'))
    const child=this.child
    if(child)await terminateChild(child)
    await this.task.catch(()=>{})
  }
  private async perform(profile: SetupProfile): Promise<string> {
    let candidate: string | null=null
    let packageSource: string | null=null
    try {
      const torchArgs=torchArguments(profile)
      fs.mkdirSync(this.root,{recursive:true})
      const space=fs.statfsSync(this.root)
      const neededGiB=this.flavor==='cosmos'?25:profile==='cpu'?8:15
      const needed=neededGiB*1024**3
      if(Number(space.bavail)*Number(space.bsize)<needed)throw new Error(`Not enough disk space: allow at least ${neededGiB} GiB for this installation, plus model storage.`)
      this.update({running:true,phase:'downloading-uv',profile,error:null,logs:[]})
      const [asset,hash]=UV_ASSETS[`${process.platform}-${process.arch}`]
      const tools=path.join(this.root,'tools')
      fs.mkdirSync(tools,{recursive:true})
      const archive=path.join(tools, `uv-${hash}.whl`)
      let bytes: Uint8Array | undefined
      if(fs.existsSync(archive)){
        try {
          const cached=fs.readFileSync(archive)
          verifyArchive(cached,hash)
          bytes=cached
        } catch { this.log('Invalid uv cache. Downloading a fresh copy.') }
      }
      if(!bytes){
        const download=await fetch(`https://files.pythonhosted.org/packages/${asset}`,{signal:AbortSignal.any([this.controller!.signal,AbortSignal.timeout(300000)])})
        if(!download.ok)throw new Error(`uv download failed: HTTP ${download.status}`)
        bytes=new Uint8Array(await download.arrayBuffer())
        if(bytes.byteLength>80*1024**2)throw new Error('Unexpected uv archive size')
        verifyArchive(bytes,hash)
        fs.writeFileSync(archive,bytes)
      }
      const archives=unzipSync(bytes,{filter:file=>file.originalSize<100*1024**2 && /\/scripts\/uv(?:\.exe)?$/.test(file.name)})
      const executable=Object.values(archives)[0]
      if(!executable)throw new Error('Official uv archive does not contain the executable')
      const uv=path.join(tools,process.platform==='win32'?`uv-${UV_VERSION}.exe`:`uv-${UV_VERSION}`)
      fs.writeFileSync(uv,executable,{mode:0o755})
      // Do not inherit package indexes, PYTHONPATH, virtualenvs, or Conda into a clean environment.
      const env=cleanPythonEnvironment(process.env)
      Object.assign(env,{UV_PYTHON_INSTALL_DIR:path.join(this.root,'python'),UV_CACHE_DIR:path.join(this.root,'cache'),UV_PYTHON_PREFERENCE:'only-managed',UV_NO_CONFIG:'1',UV_NO_PROGRESS:'1',NO_COLOR:'1',TMPDIR:path.join(this.root,'tmp'),TEMP:path.join(this.root,'tmp'),TMP:path.join(this.root,'tmp')})
      fs.mkdirSync(path.join(this.root,'tmp'),{recursive:true})
      this.update({phase:'installing-python'})
      await this.command(uv,['python','install','3.12','--no-bin',...(process.platform==='win32'?['--no-registry']:[])],env)
      const name=`n-${randomUUID().slice(0,8)}`
      candidate=path.join(this.root,'envs',name)
      this.update({phase:'creating-environment'})
      await this.command(uv,['venv','--python','3.12','--seed',candidate],env)
      const python=environmentPython(candidate)
      this.update({phase:'installing-torch'})
      await this.command(uv,['pip','install','--python',python,...torchArgs],env)
      this.update({phase:'installing-dependencies'})
      // Keep the selected CPU/CUDA Torch ABI for every profile, including Native.
      const constraints=path.join(candidate,'torch-constraints.txt')
      fs.writeFileSync(constraints,torchArgs.filter(value=>/^(torch|torchvision)==/.test(value)).join('\n')+'\n')
      // Installed app resources may be read-only; setuptools must build in our own directory.
      packageSource=path.join(this.root,'sources',name)
      fs.mkdirSync(packageSource,{recursive:true})
      fs.cpSync(path.join(this.runtimeRoot,'homellm'),path.join(packageSource,'homellm'),{recursive:true,filter:file=>!file.split(path.sep).includes('__pycache__')&&!file.endsWith('.pyc')})
      for(const file of ['pyproject.toml','README.md','LICENSE'])if(fs.existsSync(path.join(this.runtimeRoot,file)))fs.copyFileSync(path.join(this.runtimeRoot,file),path.join(packageSource,file))
      // uv splits some file options (notably --constraint) on spaces.
      // Keep every requirements path relative to the writable build directory.
      fs.copyFileSync(constraints,path.join(packageSource,'torch-constraints.txt'))
      fs.mkdirSync(path.join(packageSource,'backend'),{recursive:true})
      for(const folder of ['', 'backend']){
        for(const file of fs.readdirSync(path.join(this.studioRoot,folder))){
          if(/^requirements(?:-[\w-]+)?\.txt$/.test(file)){
            fs.copyFileSync(path.join(this.studioRoot,folder,file),path.join(packageSource,folder,file))
          }
        }
      }
      // A pinned binary for Reasoning Gym avoids requiring a local C compiler.
      const platformTag = process.platform === 'win32' ? 'win_amd64' : 'linux_x86_64'
      const wheel = `pycosat-0.6.6-cp312-cp312-${platformTag}.whl`
      const bundled = process.arch === 'x64' && ['win32','linux'].includes(process.platform)
        && fs.existsSync(path.join(this.studioRoot,wheel))
      if(bundled)fs.copyFileSync(path.join(this.studioRoot,wheel),path.join(packageSource,wheel))
      await this.command(uv,['pip','install','--python',python,'--index-url','https://pypi.org/simple',
        '--constraint','torch-constraints.txt','-r',studioRequirements(profile),
        ...(bundled ? [wheel] : []),'.'],env,packageSource)
      fs.rmSync(packageSource,{recursive:true,force:true});packageSource=null
      this.update({phase:'verifying'})
      await this.command(uv,['pip','check','--python',python],env)
      const verificationWorkspace=path.join(candidate,'mah-verify-workspace')
      try {
        await this.command(python,['-c',VERIFY_PYTHON],{...env,MODELS_AT_HOME_ROOT:verificationWorkspace,PYTHONPATH:[this.studioRoot,this.runtimeRoot].join(path.delimiter)})
      } finally { fs.rmSync(verificationWorkspace,{recursive:true,force:true}) }
      if(this.flavor==='cosmos')await this.command(python,['-c',VERIFY_COSMOS],env)
      if(profile==='cuda128')await this.command(python,['-c',"import torch; assert torch.cuda.is_available(), 'NVIDIA CUDA is not available. Update the driver or choose the CPU profile.'; print(torch.cuda.get_device_name(0))"],env)
      this.controller!.signal.throwIfAborted()
      fs.writeFileSync(path.join(this.root,'active.json.tmp'),JSON.stringify({environment:name,profile,verifiedAt:new Date().toISOString()}))
      fs.renameSync(path.join(this.root,'active.json.tmp'),path.join(this.root,'active.json'))
      this.log(this.flavor==='cosmos'?'Cosmos runtime verified. Pretrained weights and Hugging Face guardrail access are checked separately.':'Environment verified. Studio will use this Python on the next Native launch.')
      this.update({phase:'ready',running:false,python,error:null})
      return python
    } catch(error) {
      // Never remove the previously working environment. The candidate has no user data.
      if(candidate)fs.rmSync(candidate,{recursive:true,force:true})
      if(packageSource)fs.rmSync(packageSource,{recursive:true,force:true})
      const message=error instanceof Error?error.message:String(error)
      this.update({phase:this.controller?.signal.aborted?'cancelled':'failed',running:false,error:message})
      throw error
    }
  }
}
