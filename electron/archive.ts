/** Stream a single authenticated, owned backend artifact into a user-selected file. */
import {createWriteStream} from 'node:fs'
import {rename,rm} from 'node:fs/promises'
import {Readable,Transform} from 'node:stream'
import {pipeline} from 'node:stream/promises'
import {randomUUID} from 'node:crypto'
export async function saveBackendArchive(port:number,token:string,runId:string,destination:string,onProgress?:(bytes:number,total:number)=>void){
 if(!Number.isInteger(port)||port<1||port>65535||!/^lab_[A-Za-z0-9_-]+$/.test(runId))throw new Error('Invalid owned archive request')
 const partial=destination+'.'+randomUUID()+'.partial',controller=new AbortController(),timer=setTimeout(()=>controller.abort(),30*60*1000)
 try{
  const response=await fetch(`http://127.0.0.1:${port}/api/lab/jobs/${encodeURIComponent(runId)}/download?artifact=archive`,{headers:{'X-Studio-Token':token},redirect:'error',signal:controller.signal})
  if(!response.ok||!response.body)throw new Error(`Archive download failed (${response.status}): ${(await response.text()).slice(0,1000)}`)
  let bytes=0;const total=Number(response.headers.get('content-length')||0)
  const meter=new Transform({transform(chunk,encoding,done){bytes+=chunk.length;try{onProgress?.(bytes,total)}catch{/* Progress is advisory. */}done(null,chunk)}})
  await pipeline(Readable.fromWeb(response.body as unknown as import('node:stream/web').ReadableStream),meter,createWriteStream(partial,{flags:'wx'}))
  if(total&&bytes!==total)throw new Error('Archive download was incomplete')
  await rename(partial,destination)
  return {canceled:false,path:destination,bytes}
 }finally{clearTimeout(timer);await rm(partial,{force:true})}
}
