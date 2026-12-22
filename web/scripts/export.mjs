// The destination site needs only the directory inside this archive.
import { cp, mkdir, rename, rm } from 'node:fs/promises'
import { execFileSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'
import path from 'node:path'

const root = fileURLToPath(new URL('..', import.meta.url))
const output = path.join(root, 'export')
const name = 'models-at-home'
const folder = path.join(output, name)
await mkdir(output, {recursive:true})
await rm(folder, {recursive:true, force:true})
await cp(path.join(root, 'dist'), folder, {
  recursive:true,
  // The host site owns the error page.
  filter: source => path.basename(source) !== '404.html'
})
const archive = name + '.zip'
const pending = name + '.pending.zip'
await rm(path.join(output, pending), {force:true})
const opts = {cwd:output, stdio:'inherit'}
if (process.platform === 'win32') {
  execFileSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command',
    `Compress-Archive -LiteralPath '${name}' -DestinationPath '${pending}' -ErrorAction Stop`], opts)
} else {
  execFileSync('zip', ['-qr', pending, name], opts)
}
await rename(path.join(output, pending), path.join(output, archive))
console.log('Copy this folder into the host site:', folder)
console.log('Or extract this archive there:', path.join(output, archive))
