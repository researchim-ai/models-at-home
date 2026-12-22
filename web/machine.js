// Orthographic desktop, drawn in local planes. The three CRT frames share one chassis.
const range=(n,fn)=>Array.from({length:n},(_,i)=>fn(i)).join('')
const vents=(x,y,n,h,dx=6)=>range(n,i=>`<rect x="${x+dx*i}" y="${y}" width="3" height="${h}" rx="1" fill="#22211f" stroke="none"/>`)
const star=(x,y,s,color='#211f1d')=>`<path transform="translate(${x} ${y}) scale(${s})" fill="${color}" stroke="none" d="M-1 -6h2v3h1v1h1v1h3v2H3v1H2v1H1v3h-2V3h-1V2h-1V1h-3v-2h3v-1h1v-1h1Z"/>`
const cat=[
'    ##         ##     ',
'    ###       ###     ',
'    ####     ####     ',
'    #############     ',
'   ###############    ',
'   ###############    ',
'   ###  #####  ###    ',
'   ###  #####  ###    ',
'   ###############    ',
'    ##### # #####     ',
'     ###########      ',
'      #########    ## ',
'     ###########   ## ',
'     ###########  ##  ',
'    ###############   ',
'    ### #### ###      ',
'   #### #### ####     ']
const pixels=cat.map((row,y)=>[...row.matchAll(/#+/g)].map(m=>`M${m.index} ${y}h${m[0].length}v1H${m.index}Z`).join('')).join('')
function keys(){
 return [ [1,1,1,1,1,1,1,1,1,1,1,1,2], [1.5,1,1,1,1,1,1,1,1,1,1,1,1.5],
 [1.75,1,1,1,1,1,1,1,1,1,1,2.25],[2.25,1,1,1,1,1,1,1,1,1,1,1.75],[1.5,1.5,7,1.5,1.25,1.25] ].map((row,r)=>{
 let x=0
 return row.map((units,i)=>{
 const w=units*15-2, left=x
 x+=units*15
 return `<g transform="translate(${left} ${r*14})" stroke-width="1.5"><rect width="${w}" height="13" rx="1.7" fill="#9b968d"/><rect y="-3" width="${w}" height="12" rx="1.8" fill="${(r===0&&i===0)||(r===2&&i===11)?'#ff592a':units>1&&units<4?'#d4cfc3':'#fffdf3'}"/>${units===1?'<path d="M4 1h3" stroke-width="1"/>':''}</g>`
 }).join('')
 }).join('')
}
export function machine(){
return `<svg viewBox="0 0 640 510" fill="#f3efe3" stroke="#1b1b19" stroke-width="3.6" stroke-linejoin="round" stroke-linecap="round" aria-hidden="true">
<defs>
<pattern id="tone" width="4" height="4" patternUnits="userSpaceOnUse"><path fill="#191918" stroke="none" d="M0 0h1.7v1.7H0zM2 2h1.7v1.7H2z"/></pattern>
<pattern id="lines" width="4" height="4" patternUnits="userSpaceOnUse"><path d="M0 1H4" stroke="#fff" opacity=".11" stroke-width=".8"/></pattern>
<linearGradient id="glass" x2=".28" y2="1"><stop stop-color="#30302d"/><stop offset="1" stop-color="#141413"/></linearGradient>
</defs>
<g fill="url(#tone)" stroke="none"><path d="M92 342 324 254 620 326 358 435Z"/><path d="M35 405 146 363 427 432 299 484Z"/><ellipse cx="474" cy="428" rx="62" ry="20"/></g>
<g fill="none" stroke-width="6"><path d="M504 306c102-39 121 32 68 48s-112 3-112 55"/><path d="M152 297c-97-15-107 45-51 49s87-30 87 28"/></g>
<!-- horizontal drive -->
<path fill="#1b1b19" d="M127 331v18l237 60 167-67v-22Z"/>
<path d="M113 291 281 226 547 285 373 358Z" fill="#fffcf1"/>
<path d="M373 351 547 285v55l-174 65Z" fill="#aaa59c"/>
<path d="M373 351 547 285v55l-174 65Z" fill="url(#tone)" opacity=".55"/>
<path d="M113 291 373 351v54l-260-63Z"/>
<g transform="matrix(1 .236 0 1 113 291)"><path d="M6 6h248v40H6Z" fill="none" stroke-width="1.6"/>
<rect x="14" y="13" width="25" height="24" rx="2" fill="#262622"/><rect x="17" y="15" width="18" height="18" rx="2" fill="#ff5726" stroke-width="1.7"/>
${vents(51,15,12,22)}
<rect x="139" y="11" width="104" height="30" fill="#d9d4c8" stroke-width="2"/><rect x="149" y="20" width="84" height="5" fill="#171716" stroke="none"/><path d="M215 33h14" stroke-width="4"/><path d="M150 32h6" stroke="#ff541c"/>
</g>
<g transform="matrix(1 -.38 0 1 394 353)">${vents(0,0,20,25)}</g>
<!-- swivel and monitor cabinet -->
<path fill="#242422" d="M165 286v17l181 43 118-46v-19Z"/>
<path fill="#bcb8af" d="M179 275v20l166 40 95-36v-28Z"/>
<path d="M133 77Q131 60 150 55L270 20Q281 16 293 19l174 32q15 3 19 15l31 162q3 21-14 28L365 318Z" fill="#e1dccf"/>
<path d="M367 111 481 56l36 172q3 21-14 28L365 318Z" fill="#aca79e"/>
<path d="M367 111 481 56l36 172q3 21-14 28L365 318Z" fill="url(#tone)" opacity=".56" stroke="none"/>
<path d="m138 60 129-40q13-4 26-1l174 32q7 1 12 5l-112 53Z" fill="#fffdf3"/>
<path d="M402 102 421 292" fill="none" stroke-width="2"/>
<g transform="matrix(.92 -.38 .1 1 410 117)">${vents(0,0,12,55)}${vents(10,106,13,28)}</g>
<g transform="matrix(1 .211 0 1 124 55)">
<rect x="24" y="-6" width="253" height="220" rx="17" fill="#bcb8af"/>
<rect x="0" y="0" width="254" height="221" rx="15"/>
<path d="M7 198V17q0-11 12-11h215" fill="none" stroke="#fffdf7" stroke-width="5"/>
<rect x="15" y="16" width="224" height="159" rx="17" fill="#bcb7ab" stroke-width="2.6"/>
<path d="M21 168 39 150h175l20 19q-4 6-14 6H32q-7 0-11-7Z" stroke-width="1.5" fill="#fffdf1"/>
<path d="M19 22 42 46M234 22 214 45" stroke-width="2"/>
<path id="tube" fill="url(#glass)" d="M43 32q84-6 166 0 14 1 15 16 5 45 0 94-1 15-16 16-80 5-164 0-15-1-16-16-5-45 0-94 1-15 15-16Z"/>
<path d="M36 73q0-31 10-32l42-3" stroke="#716f66" stroke-width="3" fill="none"/>
<g fill="#ff602c" stroke="none">
<g data-frame="0"><path d="${pixels}" transform="translate(62 44) scale(6.1 6.05)"/>${star(59,90,1.4,'#ff602c')}${star(192,61,1.6,'#ff602c')}${star(184,103,.8,'#ff602c')}<path d="M49 130h15v4H49Z"/></g>
<g data-frame="1" style="display:none"><path d="M53 51h3v85h149v3H53Z"/><path d="M60 58l14 26 15-6 12 32 14-13 9 12 20-6 20 18 15-2 17 7" fill="none" stroke="#ff632d" stroke-width="4"/><text x="112" y="71" font-family="monospace" font-size="16">LOSS</text></g>
<g data-frame="2" style="display:none">${[3,5,3].map((n,i)=>range(n,j=>`<circle cx="${65+i*60}" cy="${95+(j-(n-1)/2)*23}" r="6"/>${i===1?[65,185].map(x=>range(3,k=>`<path stroke="#ff602c" stroke-width="1" d="M125 ${49+j*23}  ${x} ${72+k*23}"/>`)).join(''):''}`)).join('')}</g></g>
<rect x="33" y="35" rx="15" width="187" height="120" fill="url(#lines)" stroke="none"/>
<path fill="#1c1c19" stroke="none" d="M21 197h4v-4h4v-4h4v4h4v4h4v9h-8v-6h-4v6h-8Z"/>
<path d="M52 195h35m-35 6h22" stroke-width="2"/>
<rect x="191" y="190" width="13" height="7" rx="1" fill="#ff5c22" stroke-width="2"/><rect x="215" y="185" width="21" height="18" rx="3" fill="#bbb6ac" stroke-width="2.3"/><path d="M219 189h11" stroke="white" stroke-width="2"/>
</g>
<!-- keyboard and cable mouse -->
<path d="M23 394v14l253 69 96-45v-14Z" fill="#aea89c"/><path d="M276 477v-16"/>
<g transform="matrix(1.09 .292 -1.03 .48 117 350)"><rect width="234" height="92" rx="5" stroke-width="4"/><rect x="7" y="8" width="220" height="77" rx="3" fill="#292926"/><g transform="translate(13 12)">${keys()}</g></g>
<g transform="translate(415 398) rotate(13)"><path d="M1 24Q7-6 33-9q29-6 37 10l2 11Q60 41 36 42 1 45 1 24Z" fill="#aaa597"/><path d="M1 23Q7-6 33-9q29-6 37 10Q57 32 34 33 4 35 1 23Z"/><path d="m20-3q3 10 40 16M32 5 44-10" fill="none" stroke-width="2"/></g>
${star(74,118,3.8)}${star(102,83,1.5,'#ff5826')}${star(562,187,3.4,'#ff5826')}${star(586,216,1.4)}${star(102,242,1.4)}
<path d="m519 84 17-28m-4 41 32-16m-28 33 22-1" fill="none" stroke-width="4.3"/>
</svg>`
}
