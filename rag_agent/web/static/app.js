'use strict';

const byId = id => document.getElementById(id);
const question = byId('question');
let pcTicket = location.hash.match(/^#pc=([\w-]{43})$/)?.[1];
if (pcTicket) history.replaceState(null, '', location.pathname);
let pcSession = '';
// The chat mode is one of three tabs: general chat, your files or the LangChain guides.
const modeButtons = [...document.querySelectorAll('#modes [data-mode]')];
const source = { value: 'general' };
const ranking = byId('ranking');
const rankNames = { standard: 'Standard search', trained: 'Trained search', advanced: 'Advanced search', neural: 'Neural search' };
// One search preference for every document mode, kept only for this browser session.
let searchChoice = 'standard';
try {
  const saved = sessionStorage.getItem('atlas.ranking');
  if (Object.hasOwn(rankNames, saved)) searchChoice = saved;
} catch { /* Storage can be disabled. Keep the in-memory choice. */ }
const thread = byId('thread');
const library = byId('library');
const viewer = byId('viewer');
const confirmBox = byId('confirm');
const mobile = matchMedia('(max-width: 780px)');
const state = { csrf: '', chats: [], documents: [], ready: false, model: '', session: '' };
try { state.session = sessionStorage.getItem('atlas.session') || ''; } catch { /* Storage blocked. */ }
let currentId = null;
let busy = false;
let uploading = false;
let toastTimer;
// Set while a question is running, so Stop (or Esc) can cancel it.
let controller = null;
let retryTimer;
let retryDelay = 2000;

function node(tag, className, text) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  if (text != null) el.textContent = text;
  return el;
}

function icon(name) {
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  const use = document.createElementNS(ns, 'use');
  svg.setAttribute('aria-hidden', 'true');
  use.setAttribute('href', '#s-' + name);
  svg.append(use);
  return svg;
}

function button(label, handler, className, iconName) {
  const el = node('button', className);
  el.type = 'button';
  el.title = label;
  el.setAttribute('aria-label', label);
  if (iconName) el.append(icon(iconName));
  el.addEventListener('click', handler);
  return el;
}

function showMessage(id, text, isError = false) {
  const el = byId(id);
  el.hidden = !text;
  el.classList.toggle('error', isError);
  el.textContent = text;
}

function toast(message) {
  clearTimeout(toastTimer);
  showMessage('toast', message);
  toastTimer = setTimeout(() => { byId('toast').hidden = true; }, 3800);
}

const OFFLINE = 'Cannot connect to Atlas. Check that the local server is running.';

// Public demo only (ATLAS_DEMO=1): the server keeps this tab's chats under a session it issues.
// A header, not a cookie, so it also works when the demo is embedded in another site's page.
function demoSession(headers) {
  if (state.session) headers['X-Atlas-Session'] = state.session;
  return headers;
}

function rememberSession(response) {
  const issued = response.headers?.get?.('X-Atlas-Session');
  if (!issued) return;
  state.session = issued;
  try { sessionStorage.setItem('atlas.session', issued); } catch { /* Kept in memory only. */ }
}

async function api(path, method = 'GET', data, signal) {
  const headers = demoSession({ Accept: 'application/json' });
  if (path === 'pc/unlock' && pcTicket) headers['X-Atlas-Ticket'] = pcTicket;
  else if (path.startsWith('pc/') && pcSession) headers['X-Atlas-PC'] = pcSession;
  if (method !== 'GET') headers['X-CSRF-Token'] = state.csrf;
  if (data && !(data instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    data = JSON.stringify(data);
  }
  let response;
  try {
    response = await fetch('/api/' + path, { method, headers, body: data, cache: 'no-store', signal });
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new Error(OFFLINE);
  }
  rememberSession(response);
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    const detail = result?.detail;
    throw new Error(typeof detail === 'string' ? detail : 'Request failed (' + response.status + '). Please try again.');
  }
  return result;
}

// Ask with live progress: the server streams one JSON line per stage, then the answer.
// Falls back to the plain request when streaming is unavailable.
async function askStreaming(request, onStage, signal) {
  // Decide before sending: once the server accepts a question it runs and saves it,
  // so a question is never sent twice.
  if (!globalThis.TextDecoderStream || !globalThis.ReadableStream) return api('ask', 'POST', request, signal);
  const headers = demoSession({ Accept: 'application/x-ndjson', 'Content-Type': 'application/json',
    'X-CSRF-Token': state.csrf });
  let response;
  try {
    response = await fetch('/api/ask/stream', { method: 'POST', headers, body: JSON.stringify(request),
      cache: 'no-store', signal });
  } catch (err) {
    if (err?.name === 'AbortError') throw err;
    throw new Error(OFFLINE);
  }
  rememberSession(response);
  // Only a server without the streaming route (it ran nothing) gets the plain request.
  if (response.status === 404 || response.status === 405) return api('ask', 'POST', request, signal);
  if (!response.ok) {
    const detail = (await response.json().catch(() => null))?.detail;
    throw new Error(typeof detail === 'string' ? detail : 'Request failed (' + response.status + '). Please try again.');
  }
  if (!response.body) throw new Error('Atlas is answering, but this browser cannot show it. Reload to see the saved answer.');
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end;
    while ((end = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, end).trim();
      buffer = buffer.slice(end + 1);
      if (!line) continue;
      const event = JSON.parse(line);
      if (event.stage === 'done') return event.result;
      if (event.stage === 'error') throw new Error(event.detail || 'The request failed. Please try again.');
      onStage(event.stage);
    }
  }
  throw new Error('The connection closed before Atlas finished. Please try again.');
}

const isCSV = name => /\.csv$/i.test(name);
const searchable = doc => doc.kind !== 'Unreadable' && !isCSV(doc.name);
const needsDocument = () => source.value === 'local' && !state.documents.some(searchable);

function syncControls() {
  const prompt = question.value.trim();
  const send = byId('send');
  // While a question runs, the send button becomes Stop.
  const stoppable = busy && !!controller;
  send.disabled = stoppable ? false : busy || uploading || !state.csrf || !prompt ||
    (needsDocument() && !prompt.startsWith('/'));
  const look = stoppable ? 'stop' : 'send';
  if (send.dataset.icon !== look) {
    send.dataset.icon = look;
    send.replaceChildren(icon(look));
    const label = stoppable ? 'Stop answering (Esc)' : 'Send question (Enter)';
    send.title = label;
    send.setAttribute('aria-label', stoppable ? 'Stop answering' : 'Send question');
  }
  question.readOnly = busy;
  ranking.disabled = busy || byId('rankField').hidden;
  for (const id of ['attach', 'openLibrary', 'newChat', 'openReview', 'openMemory', 'openMetrics']) {
    byId(id).disabled = busy || !state.csrf;
  }
  for (const tab of modeButtons) tab.disabled = busy || !state.csrf;
  byId('openPC').disabled = busy || !state.csrf;
  const hint = byId('hint');
  const remaining = question.maxLength - question.value.length;
  hint.classList.toggle('limit', !busy && remaining <= 100);
  hint.textContent = stoppable ? 'Esc to stop' : busy ? 'Please wait…' : uploading ? 'Adding a document…' :
    remaining <= 100 ? remaining + ' left' : 'Shift + Enter for a new line';
  for (const el of byId('chats').querySelectorAll('button')) el.disabled = busy;
  for (const el of document.querySelectorAll('.remove')) el.disabled = busy || uploading;
  for (const el of thread.querySelectorAll('.proposal .actions button')) el.disabled = busy || uploading;
  byId('useLibrary').disabled = uploading || !state.documents.length;
}

function resizeInput() {
  question.style.height = 'auto';
  question.style.height = question.scrollHeight + 'px';
  syncControls();
}

function connectionStatus() {
  document.body.classList.add('ready');
  const status = byId('status');
  const general = source.value === 'general';
  const remote = general ? state.ready : state.document_model === 'gemini';
  const qwen = !general && state.document_model === 'qwen';
  status.textContent = remote ? 'Gemini' : qwen ? 'Local Qwen' : 'Local answers';
  status.parentElement.title = remote ? 'Configured model · ' + state.model :
    general ? 'Calculations and commands work offline' :
    qwen ? 'Qwen3-0.6B selects quotes on this PC' : 'Atlas selects quotes locally';
  if (state.warm?.state === 'warming') {
    status.textContent = 'Warming up…';
    status.parentElement.title = 'Loading the search models, so the first answer is quick';
  }
}

// Follow the startup model load without asking for the whole state again.
let warmTimer;
function watchWarmup() {
  clearTimeout(warmTimer);
  if (state.warm?.state !== 'warming') return;
  warmTimer = setTimeout(async () => {
    try {
      const health = await (await fetch('/health', { cache: 'no-store' })).json();
      if (health.warm && health.warm !== 'warming') {
        state.warm = { state: health.warm };
        connectionStatus();
      }
    } catch { /* Connection problems surface on the next request. */ }
    watchWarmup();
  }, 1500);
}

function renderRanking() {
  rankNames.standard = {'bge-m3': 'BGE-M3 search', 'my-model': 'My model search'}[state.default_search] ||
    'Standard search';
  const modes = Object.keys(rankNames).filter(mode =>
    mode === 'standard' || state[mode + '_ready'] === true);
  // Only show the setting when there is a real choice to make.
  const enabled = modes.length > 1 || ['bge-m3', 'my-model'].includes(state.default_search);
  byId('rankField').hidden = !enabled;
  ranking.replaceChildren(...modes.map(mode => new Option(rankNames[mode], mode)));
  ranking.value = modes.includes(searchChoice) ? searchChoice : 'standard';
  if (!enabled) return;
  const standard = {
    'bge-m3': 'local BGE-M3 multilingual embeddings',
    'my-model': 'the search model trained on your library',
    'local-tfidf': 'keyword matching',
    'local-bm25': 'BM25 keyword ranking',
    'local-semantic': 'semantic similarity',
    'local-hybrid': 'keywords and semantic similarity',
  }[state.default_search] || 'the configured search method';
  byId('rankHelp').textContent = 'Applies to My files and LangChain. Standard search uses ' + standard +
    '. Trained search learns from examples. Advanced adds graph search. Neural uses a trained network.';
}

function renderSource() {
  const general = source.value === 'general';
  const web = source.value === 'web';
  connectionStatus();
  renderRanking();
  const count = state.documents.filter(searchable).length;
  const commandsOnly = needsDocument();
  byId('docCount').textContent = state.documents.length;
  for (const tab of modeButtons) {
    const active = tab.dataset.mode === source.value;
    tab.classList.toggle('active', active);
    tab.setAttribute('aria-checked', String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  byId('modes').title = currentId ? 'Switching starts a new chat. This one stays in the sidebar.' : '';
  byId('attach').hidden = web;
  const documentPrivacy = {
    gemini: 'Gemini may receive your question and relevant passages. Notes and chat history stay local.',
    qwen: 'Qwen selects quotes on this PC. Your question and passages stay local.',
    'local-missing': 'Qwen is unavailable. Atlas selects quotes locally. Check the cited text.',
    extractive: 'Atlas answers locally. Check the cited text.',
  };
  byId('privacy').textContent = general ? (state.ready ?
    'Gemini receives your question and up to three recent exchanges from this chat. ' + ({
      on: 'It also gets short copies of earlier questions, tool results and your Chat memories. Files stay separate.',
      files: 'It can also search and read your Atlas files, and receives the passages it uses, plus your Chat memories.',
    }[state.chat_tools] || 'Files and saved notes stay separate.') :
    state.demo ? 'Chat with Gemini isn\u2019t available in this public demo. Calculations work; choose My files for the guides.' :
    'Set GEMINI_API_KEY in .env and restart Atlas for general chat. Calculations work offline.') :
    state.demo ? 'Public demo: answers come only from the bundled guides. Chats stay in this browser tab and are never saved.' :
    !web && state.chat_tools === 'files' ? 'Gemini receives your question, up to three recent exchanges, short copies of ' +
      'earlier questions, passages from your files and your Chat memories. It may add general knowledge.' :
    (web ? 'Atlas downloads public guides. ' : '') + (documentPrivacy[state.document_model] ||
      (state.ready ? documentPrivacy.gemini : documentPrivacy.extractive));
  byId('intro').textContent = general ? 'Ask a question, work through a problem or draft something together.' :
    web ? 'Explore the LangChain guides with links to the original pages.' :
    count ? 'Search ' + count + ' local document' + (count === 1 ? '' : 's') + ' and get answers with sources.' :
      'Add a document to start asking questions about your library.';
  question.placeholder = commandsOnly ? 'Enter /help to see commands…' :
    currentId ? 'Ask a follow-up…' : general ? 'Ask anything…' : web ? 'Ask about LangChain…' : 'Ask about your documents…';
  const examples = general && state.ready ? [
    ['chat', 'Help me write a polite follow-up email.'],
    ['books', 'Explain how Wi-Fi works in simple terms.'],
    ['code', 'Lập kế hoạch học Python trong 7 ngày.'],
  ] : commandsOnly ? [
    ['books', '/help'],
    ['code', '/forecast 10,12,14,16,18,20 steps=3'],
    ['archive', '/tutor linear algebra'],
  ] : web ? [
    ['web', 'How do Deep Agents use subagents?'],
    ['code', 'How can I stream tool results?'],
    ['books', 'How does RAG work in Deep Agents?'],
  ] : state.demo ? [
    ['books', 'Which file formats does Atlas support?', 'Atlas/atlas-help.md'],
    ['code', 'How do I craft a bed in Minecraft?', 'Game guides/minecraft.md'],
    ['chat', 'How long do parsnips take to grow?', 'Game guides/stardew_valley.md'],
  ] : [
    ['books', 'Which file formats does Atlas support?', 'Atlas/atlas-help.md'],
    ['web', 'What is machine learning?', 'Knowledge/Technology/Computing.md'],
    ['chat', 'Sao Mộc là hành tinh thứ mấy?', 'Knowledge/Science/Solar system.md'],
    ['code', 'What is 84 divided by 7, plus 5?'],
    ['chat', '/help'],
  ];
  byId('suggestions').replaceChildren();
  for (const [symbol, text, file] of examples) {
    if (file && (general || !state.documents.some(doc => doc.name === file))) continue;
    const el = button(text, () => {
      question.value = text;
      resizeInput();
      question.focus();
    }, '', symbol);
    el.append(icon('choice'), node('span', '', text));
    el.title = 'Use this question';
    byId('suggestions').append(el);
    if (byId('suggestions').childElementCount === 3) break;
  }
  showMessage('error', commandsOnly ? 'Add a document to search or use /help to see commands.' : '');
  syncControls();
}

function renderChats() {
  const nav = byId('chats');
  nav.replaceChildren();
  if (!state.chats.length) nav.append(node('p', 'empty', 'Your saved chats will appear here.'));
  for (const chat of state.chats) {
    const row = node('div', 'row');
    const open = button(chat.title, () => loadChat(chat), '', chat.source === 'web' ? 'web' : 'chat');
    open.append(node('span', 'truncate', chat.title));
    if (chat.id === currentId) {
      row.classList.add('active');
      open.setAttribute('aria-current', 'page');
    }
    const remove = button('Delete chat ' + chat.title, () => confirmDelete(chat, 'chats'), 'icon remove', 'trash');
    row.append(open, remove);
    nav.append(row);
  }
  syncControls();
}

// Public demo: hide everything that would upload, fetch the web, reach this PC or keep data.
function applyDemo() {
  document.body.classList.add('demo');
  for (const id of ['openPC', 'openMemory', 'openReview', 'openMetrics', 'dropzone']) {
    const el = byId(id);
    if (el) el.hidden = true;
  }
  for (const tab of modeButtons) if (tab.dataset.mode === 'web') tab.hidden = true;
  if (source.value === 'web') source.value = 'local';
  if (!byId('demoNote')) {
    const note = node('p', 'demo-note', 'Public demo · answers come from a small set of bundled guides · ' +
      'chats stay in this tab and are never saved');
    note.id = 'demoNote';
    byId('modes').before(note);
  }
}

async function refresh() {
  const response = await api('state');
  if (!state.csrf && !response.ready) source.value = 'local';
  Object.assign(state, { trained_ready: false, advanced_ready: false, neural_ready: false, default_search: '' }, response);
  byId('openPC').hidden = !state.pc_enabled;
  if (state.demo) applyDemo();
  renderSource();
  renderChats();
  renderDocuments();
  watchWarmup();
}

function toggleNav(open) {
  if (mobile.matches) {
    document.body.classList.toggle('navOpen', open);
    document.querySelector('main').inert = open;
    if (open) byId('hideNav').focus();
  } else {
    document.body.classList.toggle('collapsed', !open);
  }
}

function closeMobileNav() {
  if (mobile.matches) toggleNav(false);
}

function newChat(keepDraft = false) {
  currentId = null;
  closeMobileNav();
  thread.replaceChildren();
  document.body.classList.remove('thread');
  byId('title').textContent = 'New conversation';
  byId('stage').scrollTop = 0;
  if (!keepDraft) question.value = '';
  question.rows = 2;
  renderSource();
  renderChats();
  resizeInput();
  question.focus();
}

function enterThread(title) {
  document.body.classList.add('thread');
  byId('title').textContent = title;
  question.rows = 1;
  question.value = '';
  resizeInput();
}

async function loadChat(chat) {
  if (busy) return;
  closeMobileNav();
  busy = true;
  syncControls();
  try {
    const data = await api('chats/' + encodeURIComponent(chat.id));
    currentId = chat.id;
    source.value = data.source || chat.source || 'local';
    enterThread(chat.title);
    renderSavedMessages(data.messages);
    renderSource();
    renderChats();
  } catch (err) {
    showMessage('error', err.message, true);
  } finally {
    busy = false;
    syncControls();
  }
}

function changeSource(mode) {
  if (mode === source.value) return;
  source.value = mode;
  if (currentId) {
    newChat(true);
    toast('New chat started. Your previous chat is saved.');
  } else renderSource();
}

function citation(name) {
  let el;
  let label = name;
  if (/^https:\/\//i.test(name)) {
    let url;
    try { url = new URL(name); } catch { return node('span', '', name); }
    if (url.protocol !== 'https:') return node('span', '', name);
    el = node('a', 'cite');
    el.href = url.href;
    el.title = url.href;
    el.rel = 'noreferrer noopener';
    el.target = '_blank';
    el.append(icon('web'));
    label = url.hostname + ' / ' + (url.pathname.split('/').filter(Boolean).pop() || 'Home');
  } else {
    el = button(name, () => preview(name), 'cite', 'file');
  }
  el.append(node('span', 'truncate', label));
  return el;
}

// Render only simple Markdown from model output. Use text nodes for all untrusted content.
function formatAnswer(text, sources) {
  const out = node('div', 'answer');
  const inline = (parent, value) => {
    const pattern = /\*\*([^*\n]+)\*\*|\x60([^\x60\n]+)\x60|\[([^\]\n]+)\]\((https:\/\/[^\s)]+)\)/g;
    let end = 0;
    for (const match of value.matchAll(pattern)) {
      parent.append(value.slice(end, match.index));
      if (match[1]) parent.append(node('strong', '', match[1]));
      else if (match[2]) parent.append(node('code', '', match[2]));
      else if (sources.includes(match[4])) parent.append(citation(match[4]));
      else parent.append(match[0]);
      end = match.index + match[0].length;
    }
    parent.append(value.slice(end));
  };
  text.split(/\x60{3}/).forEach((part, index) => {
    if (index % 2) {
      out.append(node('pre', '', part.replace(/^[\w+-]*\n/, '').trimEnd()));
      return;
    }
    for (const block of part.trim().split(/\n{2,}/)) {
      if (!block) continue;
      const heading = block.match(/^#{1,6}\s+([^\n]+)/);
      if (heading) {
        const title = node('h3');
        inline(title, heading[1]);
        out.append(title);
      }
      const body = block.slice(heading ? heading[0].length : 0).trim().replace(/^[*-] /gm, '• ');
      if (body) {
        const p = node('p');
        inline(p, body);
        out.append(p);
      }
    }
  });
  return out;
}

// Chat can only propose. Show exactly what would be saved, as plain text.
function proposalCard(item) {
  const card = node('section', 'proposal');
  const isFile = item.kind === 'file';
  card.setAttribute('aria-label', isFile ? 'Proposed file ' + item.title : 'Proposed memory');
  card.append(node('span', 'eyebrow', isFile ? 'Create file' : 'Remember in Chat'));
  if (isFile) card.append(node('strong', '', item.title));
  const body = node('pre', '', item.body);
  body.tabIndex = 0;
  body.setAttribute('role', 'region');
  body.setAttribute('aria-label', 'Exact content to save');
  card.append(body);
  if (item.sources?.length) {
    const read = node('p', 'proposal-note', 'Atlas had read these files. Check that this is what you want: ');
    for (const name of item.sources) read.append(citation(name));
    card.append(read);
  }
  const status = node('p', 'proposal-note');
  status.tabIndex = -1;
  const choices = node('div', 'actions');
  const done = () => {
    status.textContent = item.status === 'discarded' ? 'Discarded. Nothing was saved.' :
      isFile ? 'Saved to your library.' : 'Saved. You can delete it under More, then Memory.';
    choices.replaceChildren();
  };
  const decide = async choice => {
    if (busy || uploading) return;
    busy = true;
    syncControls();
    status.textContent = '';
    status.classList.remove('error');
    try {
      item.status = (await api('actions/' + encodeURIComponent(item.id) + '/' + choice, 'POST', {})).status;
      done();
      status.focus();
    } catch (err) {
      status.textContent = err.message;
      status.classList.add('error');
    } finally {
      busy = false;
      syncControls();
    }
    if (isFile && item.status === 'approved') {
      try { await refresh(); } catch { toast('Reload to refresh the library.'); }
    }
  };
  if (item.status === 'pending') {
    for (const [word, choice, style] of [['Approve', 'approve', 'primary'], ['Discard', 'discard', '']]) {
      const control = button(word + ': ' + (isFile ? item.title : 'memory'), () => decide(choice), style);
      control.append(word);
      choices.append(control);
    }
  } else done();
  card.append(status, choices);
  return card;
}

function message({role, content, sources = [], mode, elapsed, confidence, checks, agent, actions = [], turn: savedTurn}) {
  const article = node('article', 'message');
  if (role === 'user') {
    article.setAttribute('aria-label', 'You');
    article.append(node('div', 'question', content));
    return article;
  }
  const byline = node('div', 'byline');
  byline.append(icon('atlas'), 'Atlas');
  article.append(byline, formatAnswer(content, sources));
  if (sources.length) {
    const links = node('div', 'sources');
    links.append(node('span', 'eyebrow', 'Sources'));
    for (const name of new Set(sources)) links.append(citation(name));
    article.append(links);
  }
  for (const item of actions) article.append(proposalCard(item));
  const meta = node('div', 'meta');
  const copy = button('Copy answer', async () => {
    try {
      await navigator.clipboard.writeText(content);
      toast('Answer copied');
    } catch { toast('Copy unavailable. Select the answer to copy it manually.'); }
  }, '', 'copy');
  copy.append('Copy');
  const chat = currentId;
  // Only a full history replay can infer the position from earlier messages.
  const turn = savedTurn ?? thread.querySelectorAll('.byline').length + 1;
  const rate = button('Give feedback on answer ' + turn, () => openFeedback(chat, turn), 'rate', 'review');
  rate.append('Feedback');
  // The public demo keeps no feedback.
  if (state.demo) meta.append(copy); else meta.append(copy, rate);
  // Keep the footer short. Technical details stay one hover or focus away.
  const modes = {general: 'Chat', agent: 'Chat with tools', calculator: 'Calculated', verified: 'Verified quotes',
    extractive: 'Local answer', fallback: 'Local answer · Quote selector unavailable'};
  const details = [];
  if (Number.isFinite(elapsed)) details.push(elapsed < 0.1 ? '<0.1 s' : elapsed.toFixed(1) + ' s');
  if (Number.isFinite(confidence)) details.push('Retrieval score ' + percent(confidence));
  if (checks) details.push('Citation checks: ' + checks.accepted + ' accepted, ' + checks.rejected + ' rejected');
  if (checks?.recovered) details.push('Recovered by graph search');
  if (agent?.parts) {
    const trace = node('details', 'agent-trace');
    trace.append(node('summary', '', 'How Atlas answered'));
    const names = {
      resolve: 'Resolved a follow-up', resume: 'Used your clarification', calculate: 'Calculated locally',
      search: 'Searched passages', graph_search: 'Searched related concepts', clarify: 'Asked for details',
      read_parent: 'Read surrounding text', compress: 'Kept strongest passages', rewrite: 'Refined search',
      heading: 'Used section headings', segment: 'Kept relevant sentences and neighbors',
      hyde: 'Searched with a hypothetical passage', hyde_fallback: 'Used the original question',
      scope: 'Applied file filters', question_index: 'Matched indexed questions',
      cache_hit: 'Rechecked cached quotes', grade: 'Checked relevance', filtered: 'Dropped weak matches', fusion: 'Combined keyword and excerpt searches',
      model_search: 'Model requested another search', abstain: 'Insufficient evidence',
      conflict: 'Found conflicting sources', verify: 'Checked quotes', local_fallback: 'Used local fallback',
    };
    for (const item of agent.parts) {
      trace.append(node('p', '', item.part + '. ' + item.steps.map(step => names[step] || step).join(' → ')));
    }
    const totals = agent.parts.reduce((t, item) => {
      t.searches += item.searches;
      t.parents += item.parents;
      t.retained += item.retained;
      t.filtered += (item.grades?.partial || 0) + (item.grades?.unrelated || 0);
      return t;
    }, {searches: 0, parents: 0, retained: 0, filtered: 0});
    trace.append(node('p', '', 'Search rounds ' + totals.searches + ' · Passages read ' + totals.parents +
      ' · Weak matches removed ' + totals.filtered + ' · Kept ' + totals.retained +
      ' · Model calls ' + agent.model_calls));
    article.append(trace);
  }
  if (agent?.tools?.length) {
    const trace = node('details', 'agent-trace');
    trace.append(node('summary', '', 'How Atlas answered'));
    const names = {calculate: 'Calculated', forecast: 'Made a forecast', lookup_reference: 'Checked the reference library',
      search_open_library: 'Searched the Open Library',
      search_files: 'Searched your files', list_files: 'Listed your files', open_file: 'Opened a file',
      save_memory: 'Suggested a memory', create_file: 'Suggested a file',
      unknown: 'Asked for an unavailable tool'};
    const notes = {done: '', proposed: ' (needs your approval)', failed: ' (no usable result)', refused: ' (not run)'};
    agent.tools.forEach((item, index) => trace.append(
      node('p', '', (index + 1) + '. ' + (names[item.tool] || item.tool) + (notes[item.status] ?? ''))));
    trace.append(node('p', '', 'Model rounds ' + agent.model_calls));
    article.append(trace);
  }
  if (mode) {
    const label = node('span', 'mode', (modes[mode] || mode) + (agent?.local ? ' · Backup model on this PC' : ''));
    if (details.length) {
      label.title = details.join(' · ');
      label.tabIndex = 0;
    }
    meta.append(label);
  }
  article.append(meta);
  return article;
}

// What the pending reply says at each stage the server reports.
const STAGES = {
  planning: 'Planning the search…', indexing: 'Preparing the document index…', retrying: 'Checking another search…',
  warming: 'Loading search models. Only the first question after a restart waits for this…',
  searching: 'Searching…', ranking: 'Ranking passages…', grading: 'Checking relevance…', answering: 'Choosing quotes…',
  checking: 'Checking citations…',
  local: 'Gemini is unavailable. Using the backup model on this PC, which is slower…',
  thinking: 'Thinking…', waiting: 'Gemini is busy. Trying again shortly…', tool_calculate: 'Calculating…', tool_forecast: 'Forecasting…',
  tool_search_open_library: 'Searching the Open Library…',
  tool_lookup_reference: 'Checking the reference library…', tool_search_files: 'Searching your files…',
  tool_list_files: 'Listing your files…', tool_open_file: 'Opening a file…',
  tool_save_memory: 'Preparing a memory for your approval…', tool_create_file: 'Preparing a file for your approval…',
};

function stopAnswer() {
  controller?.abort();
}

function renderSavedMessages(messages) {
  thread.replaceChildren();
  // Feedback numbering depends on the preceding replies already being in the thread.
  for (const msg of messages) thread.append(message(msg));
  thread.scrollTop = thread.scrollHeight;
}

async function savedAfterStop(chats, known, chatId, prompt, sourceName, previousTurns) {
  // Another tab may have created a newer chat. A matching title alone is insufficient.
  const title = Array.from(prompt.trim().replace(/\s+/gu, ' ')).slice(0, 80).join('');
  const candidates = chatId ? [{id: chatId}] :
    chats.filter(c => !known.has(c.id) && c.source === sourceName && c.title === title);
  for (const {id} of candidates) {
    const data = await api('chats/' + encodeURIComponent(id));
    if (data.source !== sourceName) continue;
    const messages = data.messages;
    const end = chatId ? messages.length : Math.min(2, messages.length);
    for (let i = chatId ? previousTurns * 2 : 0; i + 1 < end; i += 2) {
      if (messages[i].role === 'user' && messages[i].content === prompt && messages[i + 1].role === 'assistant') {
        return { id, messages };
      }
    }
  }
  return null;
}

async function checkStoppedTurn(snapshot, known, chatId, prompt, sourceName, previousTurns) {
  if (snapshot.writing) return {status: 'waiting'};
  if (chatId && !snapshot.chats.some(chat => chat.id === chatId)) {
    return {status: snapshot.writing === false ? 'deleted' : 'waiting'};
  }
  const data = await savedAfterStop(snapshot.chats, known, chatId, prompt, sourceName, previousTurns);
  if (data) return {status: 'saved', data};
  // Older servers don't report whether a turn is still being written.
  return {status: snapshot.writing === false ? 'missing' : 'waiting'};
}

// Stop ends the wait in this tab. Never resubmit a request on the user's behalf.
function resyncAfterStop(chatId, user, note, prompt, sourceName) {
  const known = new Set(state.chats.map(chat => chat.id));
  const previousTurns = thread.querySelectorAll('.byline').length;
  let tries = 0;
  let idleChecks = 0;
  const active = () => note.isConnected && thread.lastElementChild === note;
  const check = async () => {
    if (!active()) return;
    if (++tries > 60) {
      note.textContent = 'The answer hasn’t appeared yet. Check your saved chats before asking again.';
      note.classList.remove('pending');
      return;
    }
    if (!busy) {
      try {
        const snapshot = await api('state');
        const {status, data} = await checkStoppedTurn(snapshot, known, chatId, prompt, sourceName, previousTurns);
        if (!active()) return;
        if (status === 'waiting') idleChecks = 0;
        else if (status === 'saved' && !busy) {
          state.chats = snapshot.chats;
          currentId = data.id;
          renderSavedMessages(data.messages);
          renderChats();
          return;
        } else if (!busy && ++idleChecks >= 2) {
          // Allow a just-submitted request time to acquire the server lock.
          state.chats = snapshot.chats;
          const drafted = !!question.value;
          if (!drafted) question.value = prompt;
          if (status === 'deleted' || (!chatId && !drafted)) {
            newChat(true);
          } else if (!drafted) {
            user.remove();
            note.remove();
            renderChats();
            resizeInput();
          } else {
            note.textContent = 'No answer was saved. Your new draft is unchanged.';
            note.classList.remove('pending');
            return;
          }
          const reason = status === 'deleted' ? 'This chat was deleted.' : 'No answer was saved.';
          showMessage('error', reason + (drafted ? ' Your new draft is unchanged.' : ' Your question is back in the box.'), true);
          return;
        }
      } catch { idleChecks = 0; }
    }
    setTimeout(check, 2000);
  };
  setTimeout(check, 1500);
}

async function send(event) {
  event.preventDefault();
  const prompt = question.value.trim();
  if (!prompt || busy || byId('send').disabled) return;
  busy = true;
  controller = new AbortController();
  showMessage('error', '');
  enterThread(currentId ? byId('title').textContent : prompt);
  const user = message({role: 'user', content: prompt});
  const working = source.value === 'general' ? 'Thinking…' :
    source.value === 'web' ? 'Checking LangChain documentation…' : 'Checking the local library…';
  const loading = node('div', 'message pending');
  const label = node('span', '', working);
  // The timer is visual only, so screen readers hear stage changes, not every second.
  const clock = node('span', 'elapsed');
  clock.setAttribute('aria-hidden', 'true');
  loading.append(label, clock);
  const started = Date.now();
  const tick = setInterval(() => {
    const seconds = Math.floor((Date.now() - started) / 1000);
    clock.textContent = seconds >= 2 ? seconds + ' s' : '';
  }, 1000);
  thread.append(user, loading);
  thread.scrollTop = thread.scrollHeight;
  syncControls();
  try {
    const request = { question: prompt, chat_id: currentId, source: source.value };
    if (source.value !== 'general') {
      if (['advanced', 'neural'].includes(ranking.value)) request.ranking = ranking.value;
      else request.trained = ranking.value === 'trained';
    }
    const data = await askStreaming(request, stage => {
      label.textContent = STAGES[stage] || working;
    }, controller.signal);
    currentId = data.chat_id;
    const answer = message({role: 'assistant', content: data.answer, ...data});
    loading.replaceWith(answer);
    // Reveal short replies in full and start long replies at their first line.
    answer.scrollIntoView({block: answer.offsetHeight > thread.clientHeight ? 'start' : 'nearest'});
    if (state.warm?.state === 'warming') state.warm = { state: 'ready' };
    try { await refresh(); } catch { toast('Reload to refresh the conversation list.'); }
  } catch (err) {
    if (err?.name === 'AbortError') {
      const note = node('div', 'message pending stopped',
        'Stopped waiting. Checking whether Atlas saved the answer…');
      loading.replaceWith(note);
      resyncAfterStop(currentId, user, note, prompt, source.value);
    } else {
      loading.remove();
      user.remove();
      question.value = prompt;
      if (!currentId) newChat(true);
      showMessage('error', err.message, true);
    }
  } finally {
    clearInterval(tick);
    busy = false;
    controller = null;
    resizeInput();
    if (!mobile.matches) question.focus({preventScroll: true});
  }
}

function sizeLabel(bytes) {
  if (bytes >= 1048576) return (bytes / 1048576).toFixed(1) + ' MiB';
  return bytes >= 1024 ? Math.round(bytes / 1024) + ' KiB' : bytes + ' B';
}

function renderDocuments() {
  const list = byId('documents');
  const expanded = new Set([...list.querySelectorAll('details[open]')].map(el => el.dataset.folder));
  const query = byId('filterDocuments').value.trim().toLowerCase();
  const docs = state.documents.filter(doc => doc.name.toLowerCase().includes(query));
  const info = state.knowledge || {};
  const status = info.status === 'failed' ? 'Wikidata refresh failed. Saved documents are still available.' :
    info.status === 'checking' ? 'Checking for Wikidata updates…' :
    info.updated ? 'Wikidata · ' + info.items + ' entries in ' + info.topics + ' topics · ' +
      (info.refresh_minutes === 1 ? 'Every minute' : 'Every ' + info.refresh_minutes + ' minutes') +
      ' · Last synced ' + new Date(info.updated * 1000).toLocaleString() : '';
  showMessage('knowledgeStatus', status, info.status === 'failed');
  list.replaceChildren();
  byId('docHeading').textContent = 'Documents (' + docs.length + ')';
  if (!docs.length) list.append(node('p', 'empty', query ? 'No matching files.' : 'No documents yet.'));
  const groups = new Map();
  for (const doc of docs) {
    const folder = doc.removable ? 'Uploads' : doc.name.split('/').slice(0, -1).join('/') || 'Library';
    if (!groups.has(folder)) groups.set(folder, []);
    groups.get(folder).push(doc);
  }
  for (const [folder, files] of groups) {
    const group = node('details');
    group.dataset.folder = folder;
    group.open = !!query || groups.size === 1 || expanded.has(folder) || folder === 'Uploads';
    group.append(node('summary', '', folder.replaceAll('/', ' / ') + ' (' + files.length + ')'));
    for (const doc of files) group.append(documentRow(doc));
    list.append(group);
  }
}

function documentRow(doc) {
  const row = node('div', 'row');
  const open = button(doc.name, () => preview(doc.name), '', 'file');
  const title = node('span', 'truncate', doc.name.split('/').pop());
  title.append(node('small', '', (doc.kind ? doc.kind + ' · ' : '') + (doc.removable ? 'Uploaded' : 'Local file') +
    ' · ' + sizeLabel(doc.size) + (isCSV(doc.name) ? ' · Analysis only' : '')));
  open.append(title);
  row.append(open);
  if (doc.removable) row.append(button('Delete ' + doc.name, () => confirmDelete(doc, 'documents'), 'icon remove', 'trash'));
  return row;
}

byId('filterDocuments').oninput = renderDocuments;

function openLibrary() {
  closeMobileNav();
  byId('filterDocuments').value = '';
  renderDocuments();
  if (!uploading) showMessage('libraryFeedback', '');
  library.showModal();
  refresh().catch(err => showMessage('libraryFeedback', err.message, true));
}

function showDocument(name, content) {
  byId('fileTitle').textContent = name;
  const text = byId('fileText');
  text.replaceChildren(content);
  viewer.showModal();
  text.scrollTop = 0;
}

viewer.onclose = () => {
  if (viewer.open) return; // A new preview can open before the close event runs.
  byId('fileTitle').textContent = '';
  byId('fileText').replaceChildren();
};

async function preview(name) {
  // Each request writes to its own node, even when the same filename is reopened.
  const text = node('span', '', 'Loading…');
  showDocument(name, text);
  try {
    const data = await api('source?name=' + encodeURIComponent(name));
    text.replaceChildren();
    for (const part of data.text.split(/^(## https:\/\/www\.wikidata\.org\/wiki\/Q\d+)$/gm)) {
      text.append(/^## https:\/\/www\.wikidata\.org\/wiki\/Q\d+$/.test(part) ? citation(part.slice(3)) : part);
    }
  } catch (err) {
    text.textContent = err.message;
  }
}

async function upload(file) {
  if (!file || uploading || state.demo) return;
  if (file.size > 5 * 1024 * 1024) return showMessage('libraryFeedback', 'Choose a file no larger than 5 MiB.', true);
  if (!/\.(md|pdf|txt|docx|html?|json|csv)$/i.test(file.name)) return showMessage('libraryFeedback', 'Choose a PDF, DOCX, TXT, Markdown, HTML, JSON or CSV file.', true);
  const form = new FormData();
  form.append('file', file);
  showMessage('libraryFeedback', 'Adding ' + file.name + '…');
  uploading = true;
  syncControls();
  byId('dropzone').disabled = true;
  try {
    await api('documents', 'POST', form);
    await refresh();
    showMessage('libraryFeedback', file.name + (isCSV(file.name) ?
      ' is ready for /forecast and /simulate. CSV files stay out of document search.' : ' is ready to search.'));
  } catch (err) {
    showMessage('libraryFeedback', err.message, true);
  } finally {
    uploading = false;
    syncControls();
    byId('dropzone').disabled = false;
    if (!library.open) toast(byId('libraryFeedback').textContent);
  }
}

function confirmDelete(item, collection) {
  const isChat = collection === 'chats';
  const text = isChat ?
    'The chat “' + item.title + '” and its feedback will be permanently deleted.' :
    'Remove “' + item.name + '” from your library? Existing conversations may still include excerpts.';
  confirmRemoval(isChat ? 'Delete conversation?' : 'Remove document?', text, async () => {
    await api(collection + '/' + encodeURIComponent(item.id), 'DELETE');
    if (isChat && currentId === item.id) newChat();
    await refresh();
    if (!isChat) showMessage('libraryFeedback', 'Document removed.');
  }, isChat ? 'Delete' : 'Remove');
}

function confirmRemoval(title, text, remove, actionLabel = 'Delete') {
  byId('confirmTitle').textContent = title;
  byId('confirmText').textContent = text;
  const action = byId('delete');
  const cancel = confirmBox.querySelector('[data-close]');
  action.textContent = actionLabel;
  showMessage('deleteError', '');
  confirmBox.oncancel = event => { if (action.disabled) event.preventDefault(); };
  action.onclick = async () => {
    cancel.disabled = action.disabled = true;
    try {
      await remove();
      confirmBox.close();
    } catch (err) {
      showMessage('deleteError', err.message, true);
    } finally {
      cancel.disabled = action.disabled = false;
    }
  };
  confirmBox.showModal();
}

byId('hideNav').onclick = () => { toggleNav(false); byId('showNav').focus(); };
byId('showNav').onclick = () => { toggleNav(true); byId('hideNav').focus(); };
byId('scrim').onclick = closeMobileNav;
mobile.addEventListener('change', () => {
  document.body.classList.remove('navOpen', 'collapsed');
  document.querySelector('main').inert = false;
});
document.addEventListener('keydown', event => {
  if (event.key !== 'Escape' || document.querySelector('dialog[open]')) return;
  if (controller) stopAnswer();
  else closeMobileNav();
});
byId('newChat').onclick = () => newChat();
for (const tab of modeButtons) tab.onclick = () => changeSource(tab.dataset.mode);
byId('modes').onkeydown = event => {
  // Arrow keys move between tabs, as in any radio group.
  const step = {ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1}[event.key];
  if (!step || busy) return;
  event.preventDefault();
  const index = modeButtons.findIndex(tab => tab.dataset.mode === source.value);
  const next = modeButtons[(index + step + modeButtons.length) % modeButtons.length];
  changeSource(next.dataset.mode);
  next.focus();
};
ranking.onchange = () => {
  searchChoice = ranking.value;
  try { sessionStorage.setItem('atlas.ranking', ranking.value); }
  catch { /* This choice still applies until the page closes. */ }
};
question.oninput = resizeInput;
question.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    // Enter never stops a running answer; only Stop or Esc does.
    if (!busy) byId('composer').requestSubmit();
  }
};
byId('composer').onsubmit = send;
byId('send').onclick = event => {
  if (!controller) return;
  event.preventDefault();
  stopAnswer();
};
for (const close of document.querySelectorAll('[data-close]')) close.onclick = () => close.closest('dialog').close();
byId('attach').onclick = byId('openLibrary').onclick = openLibrary;
byId('useLibrary').onclick = () => {
  library.close();
  changeSource('local');
  question.focus();
};
const drop = byId('dropzone');
drop.onclick = () => byId('file').click();
drop.ondragover = event => { event.preventDefault(); drop.classList.add('drag'); };
drop.ondragleave = () => drop.classList.remove('drag');
drop.ondrop = event => {
  event.preventDefault();
  drop.classList.remove('drag');
  if (event.dataTransfer.files.length !== 1) return showMessage('libraryFeedback', 'Add one file at a time.', true);
  upload(event.dataTransfer.files[0]);
};
byId('file').onchange = event => {
  upload(event.target.files[0]);
  event.target.value = '';
};

// Review and approval are separate actions. An edited label needs fresh approval.
const review = byId('review');
const feedback = byId('feedback');
const feedbackForm = byId('feedbackForm');
const correction = byId('correction');
const scopeName = value => value === 'general' ? 'Chat' : value === 'web' ? 'LangChain' : 'My files';
let reviewOffset = 0;

async function loadQueue(offset = 0) {
  reviewOffset = offset;
  byId('queue').replaceChildren();
  byId('pages').hidden = true;
  showMessage('reviewStatus', 'Checking saved questions…');
  try {
    const data = await api('review?offset=' + offset);
    if (offset && !data.items.length) return loadQueue(0);
    const end = offset + data.items.length;
    showMessage('reviewStatus', data.total ? (offset + 1) + '–' + end + ' of ' + data.total + ' answers' :
      'Ask a question to start reviewing answers.');
    for (const row of data.items) {
      const entry = button(row.question, () => openFeedback(row.chat_id, row.turn));
      const body = node('span', 'truncate', row.question);
      body.append(node('small', '', row.reason + ' · ' + scopeName(row.source)));
      entry.append(body, icon('choice'));
      byId('queue').append(entry);
    }
    byId('pages').hidden = !offset && end === data.total;
    byId('previous').disabled = !offset;
    byId('next').disabled = end === data.total;
    review.scrollTop = 0;
  } catch (err) { showMessage('reviewStatus', err.message, true); }
}

byId('openReview').onclick = () => {
  closeMobileNav();
  review.showModal();
  loadQueue();
};
byId('previous').onclick = () => loadQueue(Math.max(0, reviewOffset - 20));
byId('next').onclick = () => loadQueue(reviewOffset + 20);

async function openFeedback(chat, turn) {
  feedbackForm.hidden = true;
  if (!feedback.open) feedback.showModal();
  showMessage('feedbackStatus', 'Loading answer…');
  const id = chat + '/' + turn;
  feedback.dataset.turn = id;
  try {
    const data = await api('review?' + new URLSearchParams({chat_id: chat, turn}));
    if (!feedback.open || feedback.dataset.turn !== id) return;
    const row = data.items[0];
    if (!row) throw new Error('This answer is no longer available.');
    const local = row.source === 'local';
    const stale = row.reason === 'Source changed';
    const approval = byId('approve');
    const save = byId('saveFeedback');
    feedbackForm.reset();
    feedbackForm.elements.rating.value = row.rating || '';
    byId('reviewQuestion').textContent = row.question;
    byId('reviewAnswer').replaceChildren(formatAnswer(row.answer, row.sources));
    byId('reviewAnswer').scrollTop = 0;
    correction.replaceChildren(new Option('No correction', ''));
    correction.hidden = correction.labels[0].hidden = row.source === 'general';
    for (const name of data.choices[row.source]) correction.add(new Option(name, name));
    if (row.correction && data.choices[row.source].includes(row.correction)) correction.value = row.correction;
    byId('approvalInfo').textContent = local ?
      'Only approved questions and source labels can be used for offline training. Saving or editing feedback requires separate approval.' :
      'Feedback is saved for your review only.';
    showMessage('feedbackStatus', stale ? 'The source changed. Choose the current source and save again.' :
      row.approved ? 'Approved for offline training.' : row.id ? 'Feedback saved.' : scopeName(row.source));
    const update = () => {
      const changed = !row.id || stale || feedbackForm.elements.rating.value !== row.rating ||
        correction.value !== (row.correction || '');
      save.hidden = !changed;
      approval.hidden = changed || row.approved || !local || !row.correction;
      byId('deleteFeedback').hidden = !row.id;
    };
    feedbackForm.onchange = update;
    update();
    const mutate = async (path, body, control) => {
      control.disabled = true;
      try {
        await api(path, 'POST', body);
        if (review.open) loadQueue(reviewOffset);
        if (feedback.open && feedback.dataset.turn === id) await openFeedback(chat, turn);
      } catch (err) { showMessage('feedbackStatus', err.message, true); }
      finally { control.disabled = false; }
    };
    feedbackForm.onsubmit = event => {
      event.preventDefault();
      mutate('feedback', {chat_id: chat, turn, rating: feedbackForm.elements.rating.value,
        correction: correction.value || null}, save);
    };
    approval.onclick = () => mutate('feedback/' + encodeURIComponent(row.id) + '/approve', {}, approval);
    byId('deleteFeedback').onclick = () => confirmRemoval('Delete feedback?',
      'Remove this rating and source correction from future training. The conversation will remain.', async () => {
        await api('feedback/' + encodeURIComponent(row.id), 'DELETE');
        feedback.close();
        if (review.open) loadQueue(reviewOffset);
        else toast('Feedback deleted.');
      });
    feedbackForm.hidden = false;
    feedback.scrollTop = 0;
  } catch (err) { showMessage('feedbackStatus', err.message, true); }
}

const note = byId('note');
const noteScope = byId('noteScope');
async function showNotes(status = '') {
  const list = byId('notes');
  list.replaceChildren();
  byId('memoryInfo').textContent = noteScope.value === 'general' ?
    'When Chat tools are on, Atlas may send these notes to Gemini with your Chat questions. Delete a note to stop using it.' :
    'Only Advanced and Neural search use matching notes from the selected source. Notes stay on this device. Delete a note to stop using it.';
  showMessage('memoryStatus', 'Loading notes…');
  try {
    const data = await api('memory');
    const notes = data.notes.filter(item => item.source === noteScope.value);
    list.replaceChildren();
    showMessage('memoryStatus', status);
    byId('noteHeading').textContent = 'Saved notes (' + notes.length + '/50)';
    if (!notes.length) list.append(node('p', 'empty', 'No notes saved for this source.'));
    for (const item of notes) {
      const row = node('div', 'row');
      const remove = button('Delete note ' + item.text.slice(0, 40), () => {
        confirmRemoval('Delete note?', 'Atlas will stop using this note. Existing chats may still contain it.', async () => {
          await api('memory/' + encodeURIComponent(item.id), 'DELETE');
          await showNotes('Note deleted.');
        });
      }, 'icon remove', 'trash');
      row.append(node('p', '', item.text), remove);
      list.append(row);
    }
  } catch (err) { showMessage('memoryStatus', err.message, true); }
}

byId('openMemory').onclick = () => {
  closeMobileNav();
  noteScope.value = source.value;
  note.value = '';
  byId('memory').showModal();
  showNotes();
};
noteScope.onchange = () => showNotes();
byId('memoryForm').onsubmit = async event => {
  event.preventDefault();
  if (!note.value.trim()) return showMessage('memoryStatus', 'Write a note first.', true);
  byId('saveNote').disabled = noteScope.disabled = note.disabled = true;
  try {
    await api('memory', 'POST', {source: noteScope.value, text: note.value.trim()});
    note.value = '';
    await showNotes('Saved for ' + scopeName(noteScope.value) + '.');
  } catch (err) { showMessage('memoryStatus', err.message, true); }
  finally { byId('saveNote').disabled = noteScope.disabled = note.disabled = false; }
};

function percent(value) {
  return Number.isFinite(value) ? (value * 100).toFixed(1) + '%' : '—';
}

function stats(title, entries) {
  const grid = node('dl', 'stats');
  for (const [label, value] of entries) {
    const item = node('div');
    item.append(node('dt', '', label), node('dd', '', value));
    grid.append(item);
  }
  byId('metricsBody').append(node('h3', 'eyebrow', title), grid);
}

function plotCurve(history, metric, caption) {
  const validation = 'val_' + metric;
  const rows = history.filter(row => Number.isFinite(row[metric]) && Number.isFinite(row[validation]));
  if (rows.length < 2) return;
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', '0 0 400 86');
  svg.setAttribute('aria-hidden', 'true');
  const ceiling = metric === 'accuracy' ? 1 : Math.max(0.001, ...rows.flatMap(row => [row[metric], row[validation]]));
  const show = value => metric === 'accuracy' ? percent(value) : value.toFixed(3);
  const legend = node('div', 'legend');
  for (const [field, label, style] of [[metric, 'Training', 'loss'], [validation, 'Validation', 'val_loss']]) {
    const points = rows.map((row, i) => (2 + i * 396 / (rows.length - 1)) + ',' + (83 - 80 * row[field] / ceiling));
    const line = document.createElementNS(ns, 'polyline');
    line.setAttribute('points', points.join(' '));
    line.setAttribute('class', style);
    svg.append(line);
    legend.append(node('span', style, label + ' ' + show(rows[0][field]) + ' → ' + show(rows.at(-1)[field])));
  }
  const figure = node('figure', 'curve');
  figure.append(node('figcaption', 'eyebrow', caption + ' · epochs 0–' + (rows.length - 1)), svg, legend);
  byId('metricsBody').append(figure);
}

async function loadMetrics() {
  const body = byId('metricsBody');
  body.replaceChildren();
  showMessage('metricsStatus', 'Loading performance…');
  byId('refreshMetrics').disabled = true;
  try {
    const data = await api('metrics');
    const number = value => Number.isFinite(value) ? value.toLocaleString() : '—';
    const duration = ms => !data.requests ? '—' : ms >= 1000 ? (ms / 1000).toFixed(2) + ' s' : Math.round(ms) + ' ms';
    showMessage('metricsStatus', data.requests ? 'Up to 500 recent requests since startup · ' +
      number(data.failed) + ' failed' : 'Ask a question to see response times.');
    stats('Chat activity', [
      ['Requests', number(data.requests)], ['Average time', duration(data.avg_ms)], ['95th percentile', duration(data.p95_ms)],
      ['Model calls', number(data.model_calls)], ['Gemini calls', number(data.remote_model_calls)],
      ['Local calls', number(data.local_model_calls)],
    ]);
    const estimate = Number.isFinite(data.estimated_usd) ? '$' + data.estimated_usd.toFixed(4) : 'Unavailable';
    const usage = node('p', 'cost', 'Gemini tokens · ' + number(data.input_tokens) + ' input · ' +
      number(data.output_tokens) + ' output');
    usage.append(node('br'), 'Estimated Gemini cost · ' + estimate);
    body.append(usage);
    const result = data.benchmark;
    if (result) {
      stats(result.method + ' ' + (result.split || 'benchmark') + ' · ' + number(result.questions) + ' questions', [
        ['First result correct', percent(result.top1)], ['Recall at 4', percent(result.recall)],
        ['Mean reciprocal rank', Number.isFinite(result.mrr) ? result.mrr.toFixed(3) : '—'],
        ['Empty on unknown', percent(result.abstention)],
      ]);
      if (Array.isArray(result.history)) {
        plotCurve(result.history, 'loss', 'Ranking loss');
        plotCurve(result.history, 'accuracy', 'First result accuracy before filtering');
      }
    } else {
      body.append(node('p', 'empty', 'No saved benchmark results yet.'));
    }
  } catch (err) { showMessage('metricsStatus', err.message, true); }
  finally { byId('refreshMetrics').disabled = false; }
}

byId('openMetrics').onclick = () => {
  closeMobileNav();
  byId('metrics').showModal();
  loadMetrics();
};
byId('refreshMetrics').onclick = loadMetrics;

// PC search has its own authorization, request endpoint and ephemeral display.
const pcPanel = byId('pc');
const pcAnswers = byId('pcAnswers');
let pcTimer;
let pcTurn = 0;
async function updatePC() {
  clearTimeout(pcTimer);
  if (!pcPanel.open) return;
  try {
    if (pcTicket) {
      pcSession = (await api('pc/unlock', 'POST', {})).session;
      pcTicket = '';
    }
    if (!pcSession) {
      showMessage('pcStatus', 'Double-click Open Atlas PC.cmd in the Atlas project folder to open a private tab.');
      return;
    }
    const info = await api('pc/status');
    if (!pcPanel.open) return;
    const summary = info.drives.join(' and ') + ' · ' + info.indexed.toLocaleString() + ' documents indexed';
    showMessage('pcStatus', summary + (info.state === 'ready' ? ' · Ready' :
      info.state === 'failed' ? ' · Scan interrupted, retrying automatically' : ' · Scanning…'));
    if (byId('pcForm').hidden) {
      byId('pcForm').hidden = false;
      byId('pcQuestion').focus();
    }
    pcTimer = setTimeout(updatePC, info.state === 'ready' ? 30000 : 3000);
  } catch (err) {
    showMessage('pcStatus', err.message, true);
  }
}
function openPC() {
  closeMobileNav();
  pcPanel.showModal();
  updatePC();
}
byId('openPC').onclick = openPC;
pcPanel.onclose = () => {
  pcTurn++;
  clearTimeout(pcTimer);
  pcAnswers.replaceChildren();
  byId('pcQuestion').value = '';
  byId('pcForm').hidden = true;
};
byId('pcForm').onsubmit = async event => {
  event.preventDefault();
  const input = byId('pcQuestion');
  const prompt = input.value.trim();
  if (!prompt || byId('pcAsk').disabled) return;
  const turn = ++pcTurn;
  const article = node('article');
  const answer = node('p', '', 'Searching local documents…');
  article.append(node('strong', '', prompt), answer);
  pcAnswers.append(article);
  pcAnswers.scrollTop = pcAnswers.scrollHeight;
  byId('pcAsk').disabled = true;
  input.value = '';
  try {
    const result = await api('pc/ask', 'POST', {question: prompt});
    if (turn !== pcTurn) return;
    answer.textContent = result.answer;
    for (const name of result.sources) {
      const link = button(name, () => {
        showDocument(name, result.excerpts[name].join('\n\n…\n\n'));
      }, 'cite', 'file');
      link.append(node('span', 'truncate', name));
      article.append(link);
    }
    article.scrollIntoView({block: 'nearest'});
  } catch (err) {
    answer.textContent = err.message;
    answer.classList.add('error');
  } finally {
    byId('pcAsk').disabled = false;
    if (turn === pcTurn) input.focus();
  }
};
byId('pcQuestion').onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId('pcForm').requestSubmit();
  }
};

async function connect() {
  clearTimeout(retryTimer);
  syncControls();
  try {
    // Clear an old connection error first; refresh() may show its own message.
    if (retryDelay > 2000) showMessage('error', '');
    await refresh();
    retryDelay = 2000;
    if (pcTicket) openPC();
  } catch (err) {
    byId('status').textContent = 'Disconnected';
    // Keep trying in the background, more slowly each time, until the server is back.
    const seconds = Math.round(retryDelay / 1000);
    showMessage('error', err.message + ' Retrying in ' + seconds + ' s.', true);
    const retry = button('Retry now', connect);
    retry.textContent = 'Retry now';
    byId('error').append(retry);
    retryTimer = setTimeout(connect, retryDelay);
    retryDelay = Math.min(retryDelay * 2, 30000);
  }
}

globalThis.addEventListener?.('offline', () => {
  byId('status').textContent = 'Offline';
});
globalThis.addEventListener?.('online', () => connect());

connect();

// Installable app: the worker caches only the page shell, never questions or answers.
if (globalThis.isSecureContext && globalThis.navigator?.serviceWorker) {
  navigator.serviceWorker.register('/sw.js').catch(() => { /* The app works without it. */ });
}
