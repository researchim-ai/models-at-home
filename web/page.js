import { machine } from './machine.js'
import { posts } from './journal.js'
import { content, commands, repo } from './content.js'
export const escape = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))
const e = escape
const doc = path => `${repo}/blob/HEAD/${path}`
const logo = `<svg viewBox="0 0 40 40" fill="none" aria-hidden="true"><path d="M5 19 20 6l15 13v16H5V19Z" stroke="currentColor" stroke-width="2"/><path d="M13 21h14v8H13zM20 13v8M13 25H8m24 0h-5" stroke="currentColor" stroke-width="2"/><circle cx="20" cy="25" r="2" fill="currentColor"/></svg>`
const cross = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="m6 6 12 12M6 18 18 6" stroke="currentColor" stroke-width="1.5"/></svg>`
const expand = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5" stroke="currentColor" stroke-width="1.6"/></svg>`
const copy = `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="8" y="8" width="12" height="12" rx="2" stroke="currentColor" stroke-width="1.5"/><path d="M15 4H6a2 2 0 0 0-2 2v9" stroke="currentColor" stroke-width="1.5"/></svg>`
const icon = type => {
  const paths = {
    data:'M4 5h16v14H4zM4 10h16M9 5v14',
    model:'m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 5 9 5 9-5',
    train:'M4 18h16M5 14l4-6 5 4 5-8',
    try:'M8 4 3 12l5 8m8-16 5 8-5 8m-3-16-2 16',
  }
  return `<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="${paths[type]}" stroke="currentColor" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round"/></svg>`
}

export function renderWorkspace(c, index, base) {
  const w=c.workspaces[index]
  return `<div class="workspace-text"><p class="eyebrow red">${w.label}</p><h3>${e(w.title)}</h3><p>${e(w.description)}</p><div class="tags">${w.tags.map(t=>`<span>${e(t)}</span>`).join('')}</div><p class="workspace-limit">${e(w.detail)}</p><a class="text-link" href="${doc(w.link)}" target="_blank" rel="noopener noreferrer">${e(c.readGuide)} <span class="link-mark" aria-hidden="true">＋</span></a></div>
    <figure class="workspace-figure"><div class="figure-bar"><span>${e(c.studio.image)}</span><span class="mono">${w.label}</span></div><button class="screenshot-button" type="button" data-zoom data-index="${index}" aria-label="${e(c.studio.expand)}"><img id="workspace-image" src="${base}assets/screenshots/${w.image}.webp" width="1440" height="871" alt="${e(w.alt)}" ${index===0?'fetchpriority="high"':'loading="lazy"'} decoding="async"><span class="expand-label">${expand}</span></button></figure>`
}

export function renderBlock(c,index) {
  const b=c.research.blocks[index]
  return `<div class="block-card-top"><span class="block-glyph" aria-hidden="true">${index===0?'∞':index===1?'≈':'⋈'}</span><span class="mono">${e(b.type)}</span></div><h3>${e(b.name)}</h3><code class="block-formula">${e(b.formula)}</code><p>${e(b.description)}</p><div class="block-experiment"><span class="eyebrow">${e(c.research.ideas)}</span><p>${e(b.experiment)}</p></div><div class="block-reference"><span class="eyebrow">${e(c.research.source)}</span><a href="${b.url}" target="_blank" rel="noopener noreferrer">${e(b.paper)}</a><span>${e(b.authors)}</span><p>${e(b.relationship)}</p></div>`
}

const github = '<svg width="19" height="19" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M12 .7a11.5 11.5 0 0 0-3.63 22.42c.58.1.79-.25.79-.56v-2.14c-3.21.7-3.89-1.36-3.89-1.36-.52-1.33-1.28-1.68-1.28-1.68-1.05-.72.08-.71.08-.71 1.16.08 1.77 1.19 1.77 1.19 1.03 1.77 2.71 1.26 3.37.97.1-.75.4-1.26.74-1.55-2.56-.29-5.25-1.28-5.25-5.69 0-1.26.45-2.29 1.19-3.1-.12-.29-.52-1.47.11-3.06 0 0 .97-.31 3.17 1.18a11 11 0 0 1 5.77 0c2.2-1.49 3.17-1.18 3.17-1.18.63 1.59.23 2.77.11 3.06.74.81 1.19 1.84 1.19 3.1 0 4.42-2.7 5.39-5.27 5.68.42.36.79 1.06.79 2.14v3.16c0 .31.21.67.8.56A11.5 11.5 0 0 0 12 .7Z"/></svg>'
const symbols = [
'M3 4h18v13H9l-5 4v-4H3ZM7 9h10M7 12h6',
'M2 12Q12 -3 22 12Q12 27 2 12ZM16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0Z',
'M3 20h15M6 20v-3h9v3M9 17l-3-7 3-2 5 9M6 10l-2-3 3-3 4 2-1 4M10 6l7-3 2 3-8 4M18 6l2 5m-3 3v-3h5v3',
'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM3 12h18M12 3q-8 9 0 18 8-9 0-18Z',
'M2 7l10-5 10 5-10 5ZM2 12l10 5 10-5M2 17l10 5 10-5',
'M8 2h8m-6 0v7L3 20q0 2 2 2h14q2 0 2-2L14 9V2M7 14h10']
function cards(lang,base,list=posts){
 return `<div class="stories">${list.map(post=>`<a href="${base}${lang}/blog/${post.slug}/"><div class="cover"><img loading="lazy" src="${base}assets/covers/${post.slug}.svg" width="440" height="250" alt=""></div><div class="story-meta mono">${post.tag}</div><h3>${e(post[lang][0])}</h3><p>${e(post[lang][1])}</p></a>`).join('')}</div>`
}
function journal(lang,base,post){
 const ru=lang==='ru',home=base+lang+'/',heading=ru?'Блог студии':'Studio blog'
 if(!post)return `<section class="section-wrap archive"><p class="kicker">${ru?'Из лаборатории':'From the lab'}</p><h1>${heading}</h1>${cards(lang,base)}</section>`
 const [title,lead,...parts]=post[lang]
 return `<article class="article section-wrap"><a class="text-link" href="${home}blog/">${ru?'Все статьи':'All posts'}</a><p class="kicker">${post.tag}</p><h1>${e(title)}</h1><p class="lead">${e(lead)}</p>
 <a href="${base}assets/screenshots/${post.image}.webp" target="_blank" rel="noopener"><img src="${base}assets/screenshots/${post.image}.webp" alt="${e(content[lang].workspaces.find(w=>w.image===post.image)?.alt||post.tag)}"></a>
 ${parts.map(([sub,body])=>`<h2>${e(sub)}</h2><p>${e(body)}</p>`).join('')}
 <a class="text-link" href="${doc(post.ref)}" target="_blank" rel="noopener">${ru?'Материалы эксперимента':'Experiment files'}</a></article>
 <section class="section-wrap related"><h2>${ru?'Читайте дальше':'More from the lab'}</h2>${cards(lang,base,posts.filter(p=>p!==post))}</section>`
}
export function renderPage(lang='en',base='./',route='') {
  const c=content[lang],ru=lang==='ru'
  const post=posts.find(p=>route==='blog/'+p.slug+'/')
  const home=route?base+lang+'/':''
  const localeHref=l=>base+l+'/'+route
  const title=route?(post?post[lang][0]:c.nav[2])+' — Models at Home':c.title
  const description=post?post[lang][1]:c.description
  const brand=`<a class="brand" href="${home||'#top'}"><img width="34" height="34" alt="" src="${base}assets/mark.svg">Models at Home</a>`
  return `<!doctype html>
<html lang="${lang}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><meta name="theme-color" content="#faf9f4"><meta name="description" content="${e(description)}"><meta property="og:type" content="${post?'article':'website'}"><meta property="og:title" content="${e(title)}"><meta property="og:description" content="${e(description)}"><meta property="og:locale" content="${lang==='ru'?'ru_RU':'en_US'}"><title>${e(title)}</title><link rel="alternate" hreflang="en" href="${localeHref('en')}"><link rel="alternate" hreflang="ru" href="${localeHref('ru')}"><link rel="icon" type="image/svg+xml" href="${base}assets/mark.svg"><link rel="preload" href="${base}assets/fonts/manrope-variable.ttf" as="font" type="font/ttf" crossorigin><link rel="stylesheet" href="${base}style.css"><script type="module" src="${base}site.js"></script></head>
<body id="top" data-base="${base}"><a class="skip-link" href="#main">${e(c.skip)}</a>
<header class="site-header"><div class="header-inner">${brand}<button type="button" class="menu-toggle" aria-expanded="false" aria-controls="site-nav" aria-label="${e(c.menu)}"><span></span><span></span></button>
<nav class="site-nav" id="site-nav" aria-label="${ru?'Основная навигация':'Main navigation'}">
<a href="${home}#studio">${c.nav[0]}</a><a href="${home}#research">${c.nav[1]}</a>
<a href="${base}${lang}/blog/" ${route?'aria-current="page"':''}>${c.nav[2]}</a>
<a href="${doc('README.md')}" target="_blank" rel="noopener">${c.nav[3]}</a></nav>
<div class="header-actions"><div class="locale-switch" aria-label="${e(c.language)}">${['en','ru'].map(l=>`<a href="${localeHref(l)}" lang="${l}" hreflang="${l}" data-locale ${lang===l?'aria-current="page"':''}>${l.toUpperCase()}</a>`).join('<span>/</span>')}</div>
<a class="header-source" href="${repo}" target="_blank" rel="noopener" aria-label="GitHub">${github}<span>GitHub</span></a></div></div></header>
<main id="main" tabindex="-1">${route?journal(lang,base,post):`
<section class="desktop section-wrap">
<div class="pitch"><p class="kicker">${e(c.eyebrow)}</p>
<h1>Models<br>at Home<span>.</span></h1>
<p class="intro">${e(c.intro)}</p>
<div class="actions"><a class="button primary" href="#start">${e(c.start)}</a><a class="button secondary" href="#studio">${e(c.explore)}</a></div></div>
<div class="illustration"><button id="machine" type="button" aria-label="${ru?'Сменить изображение на мониторе':'Change monitor display'}" title="${ru?'Нажмите, чтобы сменить изображение':'Click to change the display'}">${machine()}</button></div></section>
<div class="rail"><div class="section-wrap">${['LLM','VLM','VLA','World Models','Model Builder','Research Lab'].map((name,i)=>`<a href="#studio" data-jump="${i}"><svg width="25" height="25" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linejoin="round" stroke-linecap="round" stroke-width="1.75" aria-hidden="true"><path d="${symbols[i]}"/></svg>${name}</a>`).join('<i aria-hidden="true"></i>')}</div></div>
<section class="studio-section section-wrap" id="studio"><div class="section-heading"><p class="eyebrow red">${e(c.studio.eyebrow)}</p><h2>${e(c.studio.title)}</h2><p>${e(c.studio.intro)}</p></div><div class="workspace-tabs" role="tablist" aria-label="${e(c.studio.tabLabel)}">${c.workspaces.map((w,i)=>`<button id="workspace-tab-${i}" type="button" role="tab" aria-selected="${i===0}" aria-controls="workspace-panel" tabindex="${i===0?'0':'-1'}" data-workspace="${i}"><span class="tab-symbol" aria-hidden="true">${['Aa','◉','⌘','◎','⋈','∞'][i]}</span>${e(w.name)}</button>`).join('')}</div><div class="workspace-panel" id="workspace-panel" role="tabpanel" aria-labelledby="workspace-tab-0">${renderWorkspace(c,0,base)}</div></section>
<section class="feed section-wrap"><div class="feed-top"><h2>${ru?'Блог студии':'Studio blog'}</h2><a class="text-link" href="${base}${lang}/blog/">${ru?'Все статьи':'All posts'}</a></div>${cards(lang,base,posts.slice(0,3))}</section>
<section class="manifesto section-wrap"><div class="manifesto-main"><p class="eyebrow red">${e(c.manifesto.eyebrow)}</p><h2>${e(c.manifesto.title)}</h2><p>${e(c.manifesto.text)}</p><div class="handmade-mark" aria-hidden="true">${logo}<span class="mono">${e(c.manifesto.mark).replace('\n','<br>')}</span></div></div><div class="principles">${c.manifesto.items.map(([title,text],i)=>`<article><span class="principle-icon" aria-hidden="true">${['⌂','⤧','✳'][i]}</span><div><h3>${e(title)}</h3><p>${e(text)}</p></div></article>`).join('')}</div></section>
<section class="research-section" id="research"><div class="section-wrap"><div class="research-top"><div><p class="eyebrow">${e(c.research.eyebrow)}</p><h2>${e(c.research.title[0])}<br><span>${e(c.research.title[1])}</span></h2></div><div class="research-intro"><p>${e(c.research.text)}</p><a class="text-link light" href="${doc('docs/RESEARCH_LAB.md')}" target="_blank" rel="noopener noreferrer">${e(c.research.guide)} <span aria-hidden="true">＋</span></a></div></div><div class="research-workbench"><div class="research-visual"><div class="figure-bar dark-bar"><span class="mono">MODEL BUILDER / RESEARCH LAB</span><span aria-hidden="true">[ ]</span></div><button type="button" class="screenshot-button" data-zoom data-index="5" aria-label="${e(c.studio.expand)}"><img src="${base}assets/screenshots/research-lab.webp" width="1440" height="871" loading="lazy" decoding="async" alt="${e(c.workspaces[5].alt)}"><span class="expand-label">${expand}</span></button><div class="research-features">${c.research.features.map(([t,d])=>`<div><h3>${e(t)}</h3><p>${e(d)}</p></div>`).join('')}</div><p class="measurement-note mono">${e(c.research.note)}</p></div><div class="block-field-guide"><h3 class="field-guide-title">${e(c.research.demoLabel)}</h3><p class="field-guide-note">${e(c.research.demoNote)}</p><div class="block-tabs" role="tablist" aria-label="${e(c.research.demoLabel)}">${c.research.blocks.map((b,i)=>`<button type="button" role="tab" id="block-tab-${i}" aria-selected="${i===0}" tabindex="${i===0?'0':'-1'}" aria-controls="block-panel" data-block="${i}">${e(b.type)}</button>`).join('')}</div><div class="block-card" id="block-panel" role="tabpanel" aria-labelledby="block-tab-0">${renderBlock(c,0)}</div></div></div></div></section>
<section class="policies-section section-wrap" id="policies"><div class="section-heading"><p class="eyebrow red">${e(c.policies.eyebrow)}</p><h2>${e(c.policies.title)}</h2><p>${e(c.policies.text)}</p></div><div class="policy-table-wrap"><table class="policy-table"><thead><tr>${c.policies.labels.map(t=>`<th scope="col">${e(t)}</th>`).join('')}</tr></thead><tbody>${c.policies.items.map(([name,objective,note])=>`<tr><th scope="row">${e(name)}</th><td><span class="objective-tag">${e(objective)}</span></td><td>${e(note)}</td></tr>`).join('')}</tbody></table></div><div class="policy-footnote"><p>${e(c.policies.note)}</p><a class="text-link" href="${doc('docs/VLA_POLICIES.md')}" target="_blank" rel="noopener noreferrer">${e(c.policies.link)} <span aria-hidden="true">＋</span></a></div></section>
<section class="workflow-section" id="workflow"><div class="section-wrap"><div class="section-heading"><p class="eyebrow red">${e(c.workflow.eyebrow)}</p><h2>${e(c.workflow.title)}</h2></div><div class="workflow-grid">${c.workflow.items.map(([title,desc],i)=>`<article><div class="workflow-icon">${icon(['data','model','train','try'][i])}</div><h3>${e(title)}</h3><p>${e(desc)}</p></article>`).join('')}</div><div class="tools-strip"><h3>${e(c.tools.title)}</h3><ul>${c.tools.items.map(([file,name,detail])=>`<li><a href="${doc('docs/'+file+'.md')}" target="_blank" rel="noopener"><strong>${e(name)}</strong>${e(detail)}</a></li>`).join('')}</ul></div></div></section>
<section class="start-section section-wrap" id="start"><div class="start-copy"><p class="eyebrow red">${e(c.setup.eyebrow)}</p><h2>${e(c.setup.title)}</h2><p>${e(c.setup.text)}</p><div class="requirements">${c.setup.requirements.map(r=>`<span>${e(r)}</span>`).join('')}</div><p class="setup-note">${e(c.setup.note)}</p><div class="setup-links"><a class="text-link" href="${doc('docs/INSTALLATION.md')}" target="_blank" rel="noopener noreferrer">${e(c.setup.guide)} <span aria-hidden="true">＋</span></a><a class="text-link" href="${doc('docs/VLA_POLICIES.md')}" target="_blank" rel="noopener noreferrer">${e(c.setup.vla)} <span aria-hidden="true">＋</span></a></div></div><div class="terminal"><div class="terminal-toolbar"><div role="tablist" aria-label="${e(c.setup.osLabel)}">${['unix','windows'].map((os,i)=>`<button type="button" role="tab" id="os-tab-${os}" aria-selected="${i===0}" aria-controls="command-panel" tabindex="${i===0?'0':'-1'}" data-os="${os}">${e(c.setup.platforms[i])}</button>`).join('')}</div><button type="button" class="copy-button" id="copy-commands" aria-label="${e(c.setup.copy)}">${copy}<span>${e(c.setup.copy)}</span></button></div><pre id="command-panel" role="tabpanel" aria-labelledby="os-tab-unix" tabindex="0"><code id="install-command">${e(commands.unix)}</code></pre><div class="terminal-footer"><span class="mono">$ npm run dev</span><span>${e(c.setup.backend)}</span></div><p id="copy-status" class="sr-only" aria-live="polite"></p></div></section>
<section class="faq-section section-wrap" id="questions"><div class="faq-heading"><p class="eyebrow red">${e(c.faq.eyebrow)}</p><h2>${e(c.faq.title)}</h2><span class="faq-doodle" aria-hidden="true">?</span></div><div class="faq-items">${c.faq.items.map(([q,a])=>`<details><summary>${e(q)}<span class="faq-toggle" aria-hidden="true">＋</span></summary><p>${e(a)}</p></details>`).join('')}</div></section>
<section class="closing"><div class="section-wrap"><div><h2>${e(c.closing[0])}<br><span>${e(c.closing[1])}</span></h2><p>${e(c.closingText)}</p><a class="button ink" href="${repo}" target="_blank" rel="noopener noreferrer">${e(c.source)}</a></div><div class="closing-house" aria-hidden="true">${logo}<span class="mono">${e(c.closingMark).replace('\n','<br>')}</span></div></div></section>
`}</main><footer class="site-footer section-wrap"><div>${brand}<p>${e(c.footer)}</p></div><div class="footer-links"><a href="${base}${lang}/blog/">${c.nav[2]}</a><a href="${doc('README.md')}" target="_blank" rel="noopener noreferrer">${e(c.footerDocs)}</a><a href="${doc('docs/RESEARCH_LAB.md')}" target="_blank" rel="noopener noreferrer">${e(c.footerLab)}</a><a href="${repo}/blob/HEAD/models-at-home/LICENSE" target="_blank" rel="noopener noreferrer">${e(c.license)}</a><a href="#top">${e(c.back)}</a></div></footer>
<dialog class="lightbox" id="screenshot-dialog" aria-label="${e(c.gallery)}"><div class="lightbox-header"><p id="lightbox-caption"></p><button type="button" id="close-lightbox" aria-label="${e(c.close)}">${cross}</button></div><img id="lightbox-image" alt=""><div class="lightbox-bottom"><button type="button" id="prev-screenshot">${e(c.prev)}</button><span id="lightbox-count" class="mono"></span><button type="button" id="next-screenshot">${e(c.next)}</button></div></dialog>
<noscript><style>.site-nav{display:flex!important}.menu-toggle{display:none!important}.workspace-tabs [role=tab]:not([aria-selected=true]),.block-tabs [role=tab]:not([aria-selected=true]),.terminal-toolbar [role=tab]:not([aria-selected=true]){display:none}</style></noscript></body></html>`
}
