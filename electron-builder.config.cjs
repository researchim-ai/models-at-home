const fs = require('fs')
const path = require('path')
const base = require('./package.json').build
const { execFileSync } = require('node:child_process')
const { verifyResources } = require('./scripts/verify-release.cjs')

// Workspace folders may contain personal notebooks, downloaded weights and cached runs.
// Only repository-owned runtime assets are eligible, including for a custom runtime root.
function tracked(folder) {
  const files = execFileSync('git', ['ls-files', '-z', '--', folder + '/'], {cwd:__dirname, encoding:'utf8'})
    .split('\0').filter(Boolean).map(file=>file.slice(folder.length+1))
  if (!files.length) throw new Error('Empty packaging manifest for '+folder)
  return files
}

const candidates = [process.env.MAH_RUNTIME_ROOT, path.join(__dirname, 'models-at-home'), path.resolve(__dirname, '..', 'models-at-home')]
const runtime = candidates.find(p => p && fs.existsSync(path.join(p, 'homellm')))

module.exports = {
  ...base,
  beforePack() {
    if (!runtime) throw new Error('ML runtime missing: set MAH_RUNTIME_ROOT before packaging')
  },
  afterPack(context) {
    const resources = context.electronPlatformName === 'darwin'
      ? path.join(context.appOutDir, context.packager.appInfo.productFilename + '.app', 'Contents', 'Resources')
      : path.join(context.appOutDir, 'resources')
    // Release CI builds the pinned native extension on the target OS.
    // Never ship a wheel from another architecture or the developer's cache.
    if (process.env.MAH_RELEASE_WHEELS) {
      const platform = {linux:'linux_x86_64', win32:'win_amd64'}[context.electronPlatformName]
      if (!platform || context.arch !== require('builder-util').Arch.x64) throw new Error('Release wheels require Linux or Windows x64')
      const wheel = 'pycosat-0.6.6-cp312-cp312-' + platform + '.whl'
      fs.copyFileSync(path.resolve(process.env.MAH_RELEASE_WHEELS, wheel), path.join(resources, wheel))
    }
    verifyResources(resources)
  },
  extraResources: [
    { from:'build/icon.png', to:'icon.png' },
    { from:'THIRD_PARTY_NOTICES.md', to:'THIRD_PARTY_NOTICES.md' },
    { from:'requirements-environments.txt', to:'requirements-environments.txt' },
    { from:'examples', to:'examples', filter:tracked('examples') },
    { from: 'requirements-benchmarking.txt', to: 'requirements-benchmarking.txt' },
    { from: 'requirements-diffusion.txt', to: 'requirements-diffusion.txt' },
    { from: 'requirements-world-local.txt', to: 'requirements-world-local.txt' },
    { from: 'requirements-world-foundation.txt', to: 'requirements-world-foundation.txt' },
    { from: 'docs/world-local-validation-2026-11-23.json', to: 'docs/world-local-validation-2026-11-23.json' },
    { from: 'docs/WORLD_FOUNDATION_MODELS.md', to: 'docs/WORLD_FOUNDATION_MODELS.md' },
    { from: 'backend', to: 'backend', filter: [
      '**/*.py', 'requirements*.txt', 'constraints/*.txt', '**/Dockerfile', '**/LICENSE', '**/NOTICE.md', '**/UPSTREAM.txt',
      'services/benchmarking/vendor/BBEH-*', '!tests/**', '!**/unsloth_compiled*/**',
    ] },
    { from: runtime || 'models-at-home', to: 'models-at-home', filter:[...tracked('models-at-home').filter(file=>file !== '.dockerignore'), 'homellm/**/*.py', '!**/unsloth_compiled*/**'] },
  ],
}
