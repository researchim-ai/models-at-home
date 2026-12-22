import { pages } from '../routes.js'
import { mkdir,rm,writeFile,cp } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import path from 'node:path'
import { renderPage } from '../page.js'
const root=fileURLToPath(new URL('..',import.meta.url))
const output=path.join(root,'dist')
await rm(output,{recursive:true,force:true})
await mkdir(output,{recursive:true})
for(const file of ['style.css','site.js','page.js','content.js','machine.js','journal.js'])await cp(path.join(root,file),path.join(output,file))
await cp(path.join(root,'assets'),path.join(output,'assets'),{recursive:true})
for(const page of pages){
  const dir=path.join(output,page.path)
  await mkdir(dir,{recursive:true})
  await writeFile(path.join(dir,'index.html'),renderPage(page.lang,page.base,page.route))
}
await writeFile(path.join(output,'404.html'),renderPage('en','./'))
console.log(`Built static EN/RU website: ${output}`)
