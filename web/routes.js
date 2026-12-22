import { posts } from './journal.js'
export const pages=[{lang:'en',path:'',base:'./',route:''}]
for(const lang of ['en','ru']){
  for(const route of ['', 'blog/', ...posts.map(post=>'blog/'+post.slug+'/')]){
    const path=lang+'/'+route
    pages.push({lang,path,base:'../'.repeat(path.split('/').length-1),route})
  }
}
