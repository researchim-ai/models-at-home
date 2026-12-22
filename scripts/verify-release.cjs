const fs = require('node:fs')
const path = require('node:path')
const {createHash} = require('node:crypto')
const {version,build} = require('../package.json')
const assert = require('node:assert/strict')
const runtime = 'models-at-home'
const forbidden = /(^|\/)(\.[^/]+|build|release|dist|venv|__pycache__|unsloth_compiled[^/]*|[^/]+\.egg-info)(\/|$)|\.(safetensors|gguf|ckpt|pt|pth|pkl|bin|pyc|sqlite|log|pem|key)$/i

function verifyResources(root) {
  const required = ['app.asar','icon.png','THIRD_PARTY_NOTICES.md','backend/api.py','backend/services/system_report.py','backend/Dockerfile',
    'backend/requirements-unified.txt','backend/requirements-unified-base.txt','backend/constraints/unified-core.txt','backend/routes/jepa.py','backend/services/vision_adapter.py',
    'backend/services/world_planning.py','backend/vendor/diamond/LICENSE','backend/vendor/openvla/LICENSE',
    'backend/services/benchmarking/vendor/BBEH-LICENSE','models-at-home/LICENSE','models-at-home/Dockerfile',
    'models-at-home/homellm/training/vlm_sft.py','models-at-home/homellm/training/factored.py','models-at-home/pyproject.toml',
    'examples/research-lab/train.jsonl','examples/world-models/train.jsonl','examples/vla/robotics/train.jsonl',
    'requirements-benchmarking.txt','requirements-world-foundation.txt','requirements-diffusion.txt']
  for (const file of required) assert(fs.statSync(path.join(root,file)).isFile(), 'Missing '+file)
  const sourceRoot = path.resolve(__dirname, '..')
  const sources = require('node:child_process').execFileSync('git', [
    'ls-files', '-co', '--exclude-standard', '-z', '--', 'models-at-home/homellm', 'backend',
  ], {cwd:sourceRoot,encoding:'utf8'}).split('\0')
  for (const file of sources) {
    if (!file.endsWith('.py') || file.startsWith('backend/tests/')) continue
    const packaged = path.join(root,file)
    assert(fs.existsSync(packaged), 'Missing Python module: '+file)
    assert(fs.readFileSync(packaged).equals(fs.readFileSync(path.join(sourceRoot,file))), 'Stale Python module: '+file)
  }
  let size = 0
  function visit(name) {
    const full = path.join(root,name)
    const stat = fs.lstatSync(full)
    assert(!stat.isSymbolicLink() && !forbidden.test(name), 'Private or generated path: '+name)
    assert(!/^models-at-home\/(models|datasets|out|logs|environment-assets|environment-runtimes)(\/|$)/.test(name),name)
    if (stat.isDirectory()) {
      for (const child of fs.readdirSync(full)) visit(name+'/'+child)
    } else {
      assert(stat.isFile() && stat.size < 10*1024**2,'Unexpected asset: '+name)
      size += stat.size
    }
  }
  for (const folder of [runtime,'backend','examples','docs']) visit(folder)
  assert(size < 100*1024**2, 'ML resources exceed 100 MiB')
  console.log('Verified packaged ML resources:', size, 'bytes')
}

async function verifyArtifacts(platform, directory) {
  assert(['linux','win'].includes(platform), 'Specify linux or win')
  const root = path.resolve(directory || 'release')
  verifyResources(path.join(root,platform+'-unpacked','resources'))
  const prefix = build.productName+'-'+version+'-'
  // A local cross-build may open just fine but fail on clean Windows
  // during Reasoning Gym setup if the user has no MSVC compiler.
  if (platform === 'win') {
    const wheel = path.join(root, 'win-unpacked', 'resources', 'pycosat-0.6.6-cp312-cp312-win_amd64.whl')
    assert(fs.existsSync(wheel) && fs.lstatSync(wheel).isFile() && fs.statSync(wheel).size > 0,
      'Missing Windows pycosat wheel. Build scripts/requirements-release-wheel.txt with Windows CPython 3.12 x64 and set MAH_RELEASE_WHEELS before packaging.')
  }
  const names = platform==='linux' ? ['linux-x86_64.AppImage','linux-amd64.deb'] : ['setup-x64.exe','portable-x64.exe']
  const lines = []
  for (const name of names) {
    const file = path.join(root,prefix+name)
    const stat = fs.lstatSync(file)
    assert(stat.isFile() && stat.size>1024**2, 'Missing or empty installer '+file)
    const hash = createHash('sha256')
    for await (const chunk of fs.createReadStream(file)) hash.update(chunk)
    lines.push(hash.digest('hex')+'  '+prefix+name)
  }
  fs.writeFileSync(path.join(root,'SHA256SUMS-'+platform+'.txt'),lines.join('\n')+'\n')
  console.log(lines.join('\n'))
}
module.exports = { verifyResources }
if (require.main === module) verifyArtifacts(...process.argv.slice(2)).catch(e=>{console.error(e);process.exitCode=1})
