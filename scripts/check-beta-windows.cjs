// Exercise NSIS on a disposable windows-latest runner, not a developer's PC.
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const {execFileSync} = require('node:child_process')
const {setTimeout: delay} = require('node:timers/promises')
const {build, version} = require('../package.json')

async function main() {
  assert(process.platform === 'win32' && process.env.GITHUB_ACTIONS === 'true' &&
    process.env.RUNNER_ENVIRONMENT === 'github-hosted', 'Requires a disposable GitHub Windows runner')
  const name = build.productName
  const folder = path.join(process.env.LOCALAPPDATA, 'Programs', name)
  const exe = path.join(folder, name + '.exe')
  const workspace = path.join(process.env.APPDATA, 'models-at-home-studio', 'workspace')
  const installer = path.resolve('release', name + '-' + version + '-setup-x64.exe')
  const marker = path.join(workspace, 'installation-check.txt')
  assert(!fs.existsSync(folder) && !fs.existsSync(workspace), 'Expected a fresh Windows profile')
  const install = () => execFileSync(installer, ['/S', '/currentuser'], {timeout: 180000})
  install()
  assert(fs.existsSync(exe), 'NSIS did not install the application for the current user')
  fs.mkdirSync(workspace, {recursive:true})
  fs.writeFileSync(marker, 'preserve', {flag:'wx'})
  install()
  assert.equal(fs.readFileSync(marker, 'utf8'), 'preserve')
  assert(fs.existsSync(path.join(folder, 'resources', 'pycosat-0.6.6-cp312-cp312-win_amd64.whl')))
  execFileSync(process.execPath, ['scripts/smoke-desktop.cjs', exe, '--release'], {stdio:'inherit', timeout: 600000})
  execFileSync(path.join(folder, 'Uninstall ' + name + '.exe'), ['/S', '/currentuser'], {timeout: 180000})
  // NSIS can relaunch the uninstaller from the temporary directory.
  for (let i=0; i<120 && fs.existsSync(exe); i++) await delay(500)
  assert(!fs.existsSync(exe), 'Application executable still present after uninstall')
  assert.equal(fs.readFileSync(marker, 'utf8'), 'preserve')
  console.log('PASS Windows per-user install, reinstall, desktop smoke and workspace retention')
}
main().catch(error => { console.error(error); process.exitCode = 1 })
