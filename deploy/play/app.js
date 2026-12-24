'use strict';
const byId = id => document.getElementById(id);
const form = byId('ask');
const question = byId('question');
const scope = byId('scope');
const thread = byId('thread');
const shelf = byId('shelf');
const statusLine = byId('status');
const prompts = [
  ['Minecraft','How do I craft a bed in Minecraft?','#e0edce',
    '<path fill="#714e34" d="M3 5h14v11H3z"/><path fill="#916338" d="M3 8h9v8H3z"/><path fill="#b68752" d="M4 10h2v2H4zm4 3h3v2H8zm6-3h2v2h-2z"/><path fill="#428552" d="M3 4h14v4h-2v2h-2V8h-3v1H8v2H6V8H3z"/><path fill="#87ba51" d="M3 4h14v2H3z"/>'],
  ['Stardew Valley','How long do parsnips take to grow?','#faeac7',
    '<path fill="#416f42" d="M3 3h5v2h2v3h1V4h2V2h4v4h-2v2h-3v3H8V8H5V6H3z"/><path fill="#85ad42" d="M3 3h5v2H3zm10-1h4v2h-4z"/><path fill="#b56c31" d="M6 9h8v5h-2v2h-2v2H8v-4H6z"/><path fill="#f5b442" d="M6 9h6v4h-2v3H8v-3H6z"/><path fill="#ffe287" d="M6 9h5v2H6z"/>'],
  ['Terraria','How do I craft torches in Terraria?','#f3dfd6',
    '<path fill="#613a2c" d="M5 17v-4h2v-3h2V7h4v4h-2v3H9v3z"/><path fill="#aa7544" d="M5 16v-3h2v-3h2V8h2v2H9v3H7v3z"/><path fill="#c34e2d" d="M8 9V5h2V3h3V1h2v3h2v5h-2v2h-5V9z"/><path fill="#f4902e" d="M9 8V6h3V4h2v2h2v3h-2v1h-3V8z"/><path fill="#ffe47b" d="M11 9V7h3v3h-3z"/>'],
  ['Emberfall','What is the Tidegate access code?','#e8e3f4',
    '<path fill="#564978" d="M9 1h1v5H9zM3 6h3v2h2V6h4v2h2V6h3v5h-2v5h2v2H3v-2h2v-5H3z"/><path fill="#937ebb" d="M3 9h14v2H3zm2 3h5v4H5z"/><path fill="#412f59" d="M8 14h1v-1h2v1h1v4H8z"/><path fill="#d15f41" d="M10 1h5v3h-5z"/>']
];
const references = [
  ['Technology','What is machine learning?','#d8eee9',
    '<path fill="#287873" d="M6 1h2v4h4V1h2v4h2v1h3v2h-3v4h3v2h-3v2h-2v3h-2v-3H8v3H6v-3H4v-2H1v-2h3V8H1V6h3V4h2z"/><path fill="#55b89b" d="M5 5h10v10H5z"/><path fill="#235659" d="M7 7h6v6H7z"/><path fill="#eaffbd" d="M8 8h3v3H8z"/>'],
  ['Space','What is Jupiter?','#f5e7d8',
    '<path fill="#b96e48" d="M7 2h6v1h2v2h2v2h1v6h-1v2h-2v2h-2v1H7v-1H5v-2H3v-2H2V7h1V5h2V3h2z"/><path fill="#f4c084" d="M7 2h6v1h2v2H5V3h2zM3 6h14v1H3zm-1 3h16v3H2zm2 5h12v1H4z"/><path fill="#fff3ce" d="M3 7h14v1H3zm0 5h14v1H3zm2 3h10v1H5z"/><path fill="#a04b2e" d="M10 11h4v3h-4z"/>']
];
const topicFilter = byId('library-topic');
const search = byId('library-search');
const pageSize = 20;
let firstPage;
let pageOffset = 0;
let browsing = 0;
const countText = (count,noun) => count.toLocaleString('en-US') + ' ' + noun + (count === 1 ? '' : 's');
const isGame = name => prompts.some(([game]) => game === name);
let engine;
let recentTurns = [];
let busy = false;
let turnNumber = 0;
const apiEnabled = document.documentElement.dataset.backend === 'api';
const engineLabel = byId('engine');
const publicNote = apiEnabled ? 'Public server · Please leave out personal information. Up to three previous turns inform follow-ups.' :
  'Game guides only · Search runs in this browser.';
engineLabel.textContent = publicNote;
function setBusy(value) {
  busy = value;
  byId('send').disabled = scope.disabled = value;
  for (const button of shelf.querySelectorAll('.use-topic')) button.disabled = value;
  byId('send').firstChild.nodeValue = value ? 'Looking…' : 'Ask Atlas';
  thread.setAttribute('aria-busy',String(value));
}
async function askApi(text) {
  const response = await fetch('/api/ask', {
    method:'POST', redirect:'error', headers:{'Content-Type':'application/json'}, credentials:'omit',
    signal:AbortSignal.timeout(30000),
    body:JSON.stringify({question:text,scope:scope.value,history:recentTurns.slice(-3)})
  });
  if (response.status >= 400 && response.status < 500) {
    const data = await response.json();
    return {text:typeof data.detail === 'string' ? data.detail : 'Please check the question.',lines:[],steps:['Request declined'],
      rounds:0,kept:0,server:true,rejected:true};
  }
  if (!response.ok) throw new Error('Unavailable');
  const data = await response.json();
  if (typeof data.answer !== 'string' || !data.answer.trim()) throw new Error('Missing answer');
  const parts = data.agent?.parts || [];
  const sources = [...new Set(data.sources || [])];
  const lines = sources.flatMap(source => {
    const exact = engine.lines.filter(l => l.source === source && data.answer.includes(l.text));
    if (exact.length) return exact;
    return engine.guides.some(g => g.source === source) ? [{source}] : [];
  });
  const steps = parts.map(p => (parts.length > 1 ? 'Part ' + p.part + ' · ' : '') +
    p.steps.map(step => step.replaceAll('_',' ')).join(' → '));
  steps.push('Server · ' + (data.agent?.model_calls || 0) + ' answer-model calls');
  const citations = Array.isArray(data.citations) ? data.citations.filter(doc =>
    typeof doc?.title === 'string' && typeof doc.quote === 'string' && doc.quote.trim()) : [];
  return {text:data.answer, lines, citations, steps, rounds:parts.reduce((a,p)=>a+p.searches,0),
    kept:parts.reduce((a,p)=>a+p.retained,0), server:true};
}
function node(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text) n.textContent = text;
  return n;
}
function icon(name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  const use = document.createElementNS(svg.namespaceURI,'use');
  use.setAttribute('href','#'+name);
  svg.setAttribute('aria-hidden','true');
  svg.append(use);
  return svg;
}
function showBook(name, selected) {
  const guide = engine.guides.find(g => g.source === name);
  const books = byId('books');
  books.replaceChildren();
  for (const g of engine.guides) {
    const tab = node('button','',g.source);
    tab.setAttribute('aria-pressed',String(g.source === name));
    tab.onclick = () => showBook(g.source);
    books.append(tab);
  }
  const pages = byId('pages');
  pages.replaceChildren();
  let current;
  for (const raw of guide.text.split(/\r?\n/)) {
    const line = raw.trim();
    if (!line) continue;
    const p = node(line.startsWith('#') ? 'h3' : 'p','',line.replace(/^#+\s*/, ''));
    if (line === selected) {
      p.className = 'selected';
      current = p;
    }
    pages.append(p);
  }
  showPanel('guides');
  if (current) current.scrollIntoView({block:'center'});
}
function updateSummary() {
  const total = firstPage?.total;
  const games = countText(engine.guides.length,'game guide');
  const topic = firstPage?.topics.find(t => t.name === scope.value);
  statusLine.textContent = isGame(scope.value) ? 'One guide selected' :
    topic ? countText(topic.count,'reference') : total ? countText(total + engine.guides.length,'source') : games;
  byId('intro').textContent = total ? 'Explore ' + countText(firstPage.descriptions, 'description') +
    ', ' + countText(firstPage.passages, 'article excerpt') + ' and ' + games + '.' :
    apiEnabled ? 'Search reference entries and game guides. Check the sources behind each answer.' :
    'Search ' + games + ' in your browser and see the exact lines behind each answer.';
  byId('games').textContent = 'Game guides (' + engine.guides.length + ')';
  byId('references').textContent = total == null ? 'References' : 'References (' + total.toLocaleString('en-US') + ')';
}
function chooseScope() {
  recentTurns = [];
  engine.reset();
  updateSummary();
  question.placeholder = scope.value ? 'Ask about ' + scope.value + '…' : apiEnabled ? 'Ask about a topic or game…' : prompts[0][1];
}
async function fetchPage(q,topic,offset) {
  const params = new URLSearchParams({q,scope:topic,offset,limit:pageSize});
  const response = await fetch('/api/library?' + params, {
    credentials:'omit',redirect:'error',signal:AbortSignal.timeout(12000)
  });
  if (!response.ok) throw new Error('Library unavailable');
  const data = await response.json();
  if (!Number.isSafeInteger(data.total) || !Number.isSafeInteger(data.count) ||
      !Array.isArray(data.documents) || !Array.isArray(data.topics)) throw new Error('Invalid library');
  return data;
}
function registerTopics(page) {
  firstPage = page;
  const group = node('optgroup');
  group.label = 'Reference topics';
  for (const topic of page.topics) {
    group.append(new Option(topic.name,topic.name));
    topicFilter.add(new Option(topic.name + ' (' + topic.count.toLocaleString('en-US') + ')',topic.name));
  }
  if (group.children.length) scope.append(group);
  updateSummary();
}
function showPanel(panel) {
  for (const name of ['guides','catalog','evidence']) byId(name).hidden = panel !== name;
  byId('games').setAttribute('aria-pressed',String(panel === 'guides'));
  byId('references').setAttribute('aria-pressed',String(panel === 'catalog'));
  if (!shelf.open) shelf.showModal();
  shelf.scrollTop = 0;
}
function publicLink(value,style,label) {
  if (typeof value !== 'string' || !/^https:\/\//i.test(value)) return null;
  let url;
  try { url = new URL(value); } catch { return null; }
  if (url.protocol !== 'https:' || url.username || url.password) return null;
  const link = node('a',style,label || 'Read on ' + url.hostname);
  link.href = url.href;
  link.target = '_blank';
  link.rel = 'noopener noreferrer';
  return link;
}
function sourceDetails(doc,quoted) {
  const detail = node('div','source-detail');
  const meta = node('p','meta',[doc.topic,doc.source].filter(Boolean).join(' · '));
  if (doc.license) {
    const license = publicLink(doc.license_url,'license-link',doc.license);
    meta.append(' · ',license || doc.license);
  }
  const retrieved = doc.retrieved || doc.retrieved_at || doc.retrieved_date;
  if (doc.revision) meta.append(' · Revision ' + doc.revision);
  if (retrieved) meta.append(' · Retrieved ' + retrieved);
  if (doc.revision) meta.append(' · Introductory excerpt, formatting simplified');
  else meta.append(' · Short description');
  detail.append(meta,node(quoted ? 'blockquote' : 'p','passage',quoted ? doc.quote : doc.text));
  const link = publicLink(doc.url,'source-link');
  if (link) {
    link.append(icon('arrow'));
    detail.append(link);
  }
  if (doc.topic && [...topicFilter.options].some(o => o.value === doc.topic)) {
    const use = node('button','use-topic','Ask about ' + doc.topic);
    use.disabled = busy;
    use.onclick = () => {
      if (busy) return;
      scope.value = doc.topic;
      chooseScope();
      shelf.close();
      question.focus();
    };
    detail.append(use);
  }
  return detail;
}
function showReference(doc) {
  byId('evidence').replaceChildren(node('h3','',doc.title),sourceDetails(doc,true));
  showPanel('evidence');
}
async function browse(offset = 0) {
  const serial = ++browsing;
  const q = search.value.trim();
  const topic = topicFilter.value;
  const results = byId('library-results');
  const matches = byId('matches');
  results.replaceChildren();
  matches.textContent = 'Searching…';
  byId('previous').disabled = byId('next').disabled = true;
  shelf.scrollTop = 0;
  try {
    const page = !q && !topic && offset === 0 && firstPage ? firstPage : await fetchPage(q,topic,offset);
    if (serial !== browsing) return;
    if (!firstPage && !q && !topic && !offset) registerTopics(page);
    pageOffset = offset;
    const end = offset + page.documents.length;
    matches.textContent = page.documents.length ?
      (offset+1).toLocaleString('en-US') + '–' + end.toLocaleString('en-US') + ' of ' + page.count.toLocaleString('en-US') :
      'No matches';
    byId('previous').disabled = offset === 0;
    byId('next').disabled = end >= page.count || end === offset;
    for (const doc of page.documents) {
      const row = node('details','document');
      const caption = node('summary','',doc.title);
      caption.append(node('span','',doc.topic));
      row.append(caption,sourceDetails(doc,false));
      results.append(row);
    }
    if (!page.documents.length) results.append(node('p','','Try a shorter search or a different topic.'));
  } catch {
    if (serial !== browsing) return;
    matches.textContent = 'References unavailable';
    results.append(node('p','','Search again to retry, or open the game guides.'));
  }
}
function openCatalog() {
  if (isGame(scope.value) || !scope.value) topicFilter.value = '';
  else topicFilter.value = scope.value;
  search.value = '';
  showPanel('catalog');
  search.focus();
  browse();
}
byId('filter').onsubmit = event => { event.preventDefault(); browse(); };
topicFilter.onchange = () => browse();
search.addEventListener('input',() => { if (!search.value) browse(); });
byId('previous').onclick = () => browse(Math.max(0,pageOffset - pageSize));
byId('next').onclick = () => browse(pageOffset + pageSize);
byId('games').onclick = () => showBook(isGame(scope.value) ? scope.value : engine.guides[0].source);
byId('references').onclick = openCatalog;
byId('library').onclick = () => {
  if (apiEnabled && !isGame(scope.value)) openCatalog();
  else byId('games').click();
};
byId('close').onclick = () => shelf.close();
shelf.addEventListener('click',e => {
  if (e.target !== shelf) return;
  const bounds = shelf.getBoundingClientRect();
  if (e.clientX < bounds.left || e.clientX > bounds.right || e.clientY < bounds.top || e.clientY > bounds.bottom) shelf.close();
});
function renderAnswer(result) {
  const box = node('div','response');
  const label = node('div','from','Atlas');
  label.prepend(icon('compass'));
  box.append(label,node('p','answer',result.text));
  for (const line of result.lines || (result.line ? [result.line] : [])) {
    const citation = node('button','citation',line.source + ' guide');
    citation.prepend(icon('book'));
    citation.append(icon('arrow'));
    citation.setAttribute('aria-label','Open quoted line in '+line.source+' guide');
    citation.onclick = () => showBook(line.source,line.text);
    box.append(citation);
  }
  for (const doc of result.citations || []) {
    const citation = node('button','citation',doc.title);
    citation.prepend(icon('book'));
    citation.append(icon('arrow'));
    citation.setAttribute('aria-label','Open cited passage from ' + doc.title);
    citation.onclick = () => showReference(doc);
    box.append(citation);
  }
  const trace = node('details','trace');
  const caption = result.rounds ? result.rounds + (result.rounds === 1 ? ' search' : ' searches') +
    ' · ' + result.kept + (result.kept === 1 ? ' match' : ' matches') : (result.server ? 'View steps' : 'Clarification requested');
  trace.append(node('summary','',caption + (result.server ? ' · Agent' : ' · Browser')),node('p','',result.steps.join(' → ')));
  box.append(trace);
  return box;
}
async function ask(input) {
  if (busy) return;
  const text = input.trim();
  if (!engine || !text) {
    question.focus();
    return;
  }
  document.body.classList.add('started');
  byId('welcome').hidden = byId('starter').hidden = true;
  const turn = node('article','turn');
  turn.append(node('p','question',text));
  thread.append(turn);
  question.value = '';
  const serial = ++turnNumber;
  const rows = [];
  const parts = text.split(/\?\s+(?:and\s+)?(?=(?:how|what|who|when|where|which|can|does|is)\b)/i);
  if (parts.length > 4) {
    turn.append(node('p','answer','Ask up to four questions in one message.'));
  } else {
    if (apiEnabled) {
      const waiting = node('p','notice','Checking sources…');
      turn.append(waiting);
      setBusy(true);
      waiting.scrollIntoView({block:'center'});
      try {
        const result = await askApi(text);
        if (serial !== turnNumber) return;
        rows.push(result);
        engineLabel.textContent = publicNote;
      } catch {
        if (serial !== turnNumber) return;
        engineLabel.textContent = 'Server unavailable · Game guides are available in this browser.';
      } finally {
        waiting.remove();
        if (serial === turnNumber) setBusy(false);
      }
    }
    if (rows[0]?.rejected) {
      turn.append(node('p','answer',rows[0].text));
      question.focus();
      return;
    }
    if (!rows.length) {
      const canUseGuides = !apiEnabled || ((!scope.value || isGame(scope.value)) &&
        parts.every(part => engine.recognizesGame(part,scope.value)));
      if (canUseGuides) {
        if (apiEnabled) turn.append(node('p','notice','Server unavailable · Using browser search for this turn.'));
        rows.push(...parts.map(part => engine.ask(part,scope.value)));
      } else {
        turn.append(node('p','answer','Reference search is unavailable. Please try again later or ask about a game in the library.'));
        question.focus();
        return;
      }
    } else if (rows[0].lines.length && !rows[0].citations.length) {
      // Remember game context for a follow-up during a connection failure.
      for (const part of parts) engine.ask(part,scope.value);
    } else {
      engine.reset();
    }
    for (const row of rows) turn.append(renderAnswer(row));
    recentTurns = [...recentTurns,{question:text,answer:rows.map(r => r.text).join(' ').slice(0,750)}].slice(-3);
  }
  if (thread.childElementCount > 40) thread.firstElementChild.remove();
  question.placeholder = 'Ask a follow-up…';
  question.focus({preventScroll:true});
  const top = turn.getBoundingClientRect().top + window.scrollY - document.querySelector('header').offsetHeight - 14;
  window.scrollTo({top});
}
form.onsubmit = e => { e.preventDefault(); ask(question.value); };
question.addEventListener('keydown',e => {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    ask(question.value);
  }
});
scope.onchange = () => {
  chooseScope();
  question.focus();
};
byId('new-chat').onclick = () => {
  turnNumber++;
  thread.replaceChildren();
  scope.value = '';
  question.value = '';
  if (engine) {
    setBusy(false);
    chooseScope();
    engineLabel.textContent = publicNote;
    byId('starter').hidden = false;
  }
  byId('welcome').hidden = false;
  document.body.classList.remove('started');
  window.scrollTo({top:0});
  question.focus({preventScroll:true});
};
function addExample([name,prompt,color,paths]) {
  const button = node('button','example');
  if (isGame(name)) button.dataset.game = name;
  // Only inline, original icon constants enter this markup. All document and chat text use textContent.
  button.innerHTML = '<svg class="tile" aria-hidden="true" viewBox="-4 -4 28 28" shape-rendering="crispEdges"><rect x="-4" y="-4" width="28" height="28" fill="'+color+'"/>'+paths+'</svg>';
  const title = node('span','',prompt);
  title.prepend(node('b','',name));
  button.append(title,icon('arrow'));
  button.onclick = () => {
    scope.value = isGame(name) ? name : '';
    chooseScope();
    ask(prompt);
  };
  byId('examples').append(button);
}
async function load() {
  try {
    const response = await fetch('./guides.json',{credentials:'omit',redirect:'error'});
    if (!response.ok) throw new Error();
    const guides = await response.json();
    if (!Array.isArray(guides) || guides.length !== prompts.length ||
      !prompts.every(([name]) => guides.some(g => g.source === name && typeof g.text === 'string' && g.text.trim()))) {
      throw new Error();
    }
    engine = new GuideSearch(guides);
    const games = node('optgroup');
    games.label = 'Game guides';
    for (const [name] of prompts) games.append(new Option(name,name));
    scope.append(games);
    byId('collections').hidden = !apiEnabled;
    if (!apiEnabled) scope.options[0].text = 'All guides';
    const examples = apiEnabled ? [prompts[0],references[0],prompts[2],references[1],prompts[1],prompts[3]] : prompts;
    examples.forEach(addExample);
    chooseScope();
    byId('send').disabled = byId('library').disabled = scope.disabled = false;
  } catch {
    statusLine.textContent = 'Guides unavailable. Refresh to retry.';
    statusLine.className = 'error';
    byId('starter').hidden = true;
    return;
  }
  if (apiEnabled) {
    try {
      const page = await fetchPage('','',0);
      if (!firstPage) registerTopics(page);
    } catch {
      if (!firstPage) byId('intro').textContent = 'Reference list unavailable. Open the library to retry. Game guides are ready.';
    }
  }
}
load();
