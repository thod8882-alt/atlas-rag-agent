'use strict';

const byId = id => document.getElementById(id);
const question = byId('question');
const source = byId('source');
const ranking = byId('ranking');
const rankNames = { trained: 'Trained search', standard: 'Standard search', advanced: 'Advanced search', neural: 'Neural search' };
const rankingChoices = { local: 'standard', web: 'standard' };
// Preserve only search preferences across reloads, without saving chat data in the browser.
for (const scope of Object.keys(rankingChoices)) {
  try {
    const saved = sessionStorage.getItem('atlas.ranking.' + scope);
    if (Object.hasOwn(rankNames, saved)) rankingChoices[scope] = saved;
  } catch { /* Storage can be disabled. Keep the in-memory choice. */ }
}
const thread = byId('thread');
const library = byId('library');
const viewer = byId('viewer');
const confirmBox = byId('confirm');
const mobile = matchMedia('(max-width: 780px)');
const state = { csrf: '', chats: [], documents: [], ready: false, model: '' };
let currentId = null;
let busy = false;
let uploading = false;
let toastTimer;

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

async function api(path, method = 'GET', data) {
  const headers = { Accept: 'application/json' };
  if (method !== 'GET') headers['X-CSRF-Token'] = state.csrf;
  if (data && !(data instanceof FormData)) {
    headers['Content-Type'] = 'application/json';
    data = JSON.stringify(data);
  }
  let response;
  try {
    response = await fetch('/api/' + path, { method, headers, body: data, cache: 'no-store' });
  } catch {
    throw new Error('Cannot connect to Atlas. Check that the local server is running.');
  }
  const result = await response.json().catch(() => null);
  if (!response.ok || !result) {
    const detail = result?.detail;
    throw new Error(typeof detail === 'string' ? detail : 'Request failed (' + response.status + '). Please try again.');
  }
  return result;
}

const isCSV = name => /\.csv$/i.test(name);
const searchable = doc => doc.searchable !== false && !isCSV(doc.name);
const needsDocument = () => source.value === 'local' && !state.documents.some(searchable);

function syncControls() {
  const prompt = question.value.trim();
  byId('send').disabled = busy || uploading || !state.csrf || !prompt ||
    (needsDocument() && !prompt.startsWith('/'));
  question.readOnly = busy;
  ranking.disabled = busy || byId('rankField').hidden;
  for (const id of ['source', 'attach', 'openLibrary', 'newChat', 'openReview', 'openMemory', 'openMetrics']) {
    byId(id).disabled = busy || !state.csrf;
  }
  const hint = byId('hint');
  const remaining = question.maxLength - question.value.length;
  hint.classList.toggle('limit', !busy && remaining <= 100);
  hint.textContent = busy ? 'Please wait…' : uploading ? 'Adding a document…' :
    remaining <= 100 ? remaining + ' left' : 'Shift + Enter for a new line';
  for (const el of byId('chats').querySelectorAll('button')) el.disabled = busy;
  for (const el of document.querySelectorAll('.remove')) el.disabled = busy || uploading;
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
  status.textContent = state.ready ? 'Gemini' : 'Local answers';
  status.parentElement.title = state.ready ? 'Configured model · ' + state.model : 'Atlas selects quotes locally';
}

function renderRanking() {
  const modes = Object.keys(rankNames).filter(mode =>
    mode === 'standard' || state[mode + '_ready'] === true);
  const enabled = modes.length > 1;
  byId('rankField').hidden = !enabled;
  byId('composer').classList.toggle('has-ranking', enabled);
  ranking.replaceChildren(...modes.map(mode => new Option(rankNames[mode], mode)));
  const selected = rankingChoices[source.value];
  ranking.value = modes.includes(selected) ? selected : 'standard';
  if (!enabled) return;
  const standard = {
    'local-tfidf': 'keyword matching',
    'local-bm25': 'BM25 keyword ranking',
    'local-semantic': 'semantic similarity',
    'local-hybrid': 'keywords and semantic similarity',
  }[state.default_search] || 'the configured search method';
  ranking.title = 'Standard search uses ' + standard +
    '. Trained search learns from examples. Advanced uses graph search. Neural uses a trained network.';
  byId('rankHelp').textContent = ranking.title;
}

function renderSource() {
  const web = source.value === 'web';
  renderRanking();
  const count = state.documents.filter(searchable).length;
  const commandsOnly = needsDocument();
  byId('docCount').textContent = state.documents.length;
  byId('sourceIcon').setAttribute('href', web ? '#s-web' : '#s-books');
  source.title = currentId ? 'Changing sources starts a new chat' : 'Choose where to search';
  byId('attach').hidden = web;
  byId('privacy').textContent = (web ? 'Atlas downloads public guides. ' : '') +
    (state.ready ? 'Gemini may receive your question and relevant passages. Notes and chat history stay local.' :
      'Atlas answers locally. Check the cited text.');
  byId('intro').textContent = web ? 'Explore Minecraft Bedrock add-ons with Microsoft’s creator guides.' :
    count ? 'Ask about crafting, survival or farming. Open a citation to read the guide.' :
      'Add a game guide to start asking questions.';
  question.placeholder = commandsOnly ? 'Enter /help to see commands…' :
    currentId ? 'Ask a follow-up…' : web ? 'Ask about Minecraft add-ons…' : 'Ask about a game, item or quest…';
  const examples = commandsOnly ? [
    ['books', '/help'],
  ] : web ? [
    ['web', 'What is a behavior pack?'],
    ['code', 'Which pack changes appearance?'],
    ['books', 'What packs add new entity types?'],
  ] : [
    ['shield', 'How do I craft a bed in Minecraft?', 'minecraft.md'],
    ['books', 'How long do parsnips take to grow in Stardew Valley?', 'stardew_valley.md'],
    ['archive', 'How do I make a Work Bench in Terraria?', 'terraria.md'],
  ];
  byId('suggestions').replaceChildren();
  for (const [symbol, text, file] of examples) {
    if (file && !state.documents.some(doc => doc.name === file)) continue;
    const el = button(text, () => {
      question.value = text;
      resizeInput();
      question.focus();
    }, '', symbol);
    el.append(icon('choice'), node('span', '', text));
    el.title = 'Use this question';
    byId('suggestions').append(el);
  }
  showMessage('error', commandsOnly ? 'Add a game guide to search or use /help to see commands.' : '');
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

async function refresh() {
  const response = await api('state');
  Object.assign(state, { trained_ready: false, advanced_ready: false, neural_ready: false, default_search: '' }, response);
  connectionStatus();
  renderSource();
  renderChats();
  renderDocuments();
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
    thread.replaceChildren();
    for (const msg of data.messages) thread.append(message(msg));
    thread.scrollTop = thread.scrollHeight;
    renderSource();
    renderChats();
  } catch (err) {
    showMessage('error', err.message, true);
  } finally {
    busy = false;
    syncControls();
  }
}

function changeSource() {
  if (currentId) {
    newChat(true);
    toast('Source changed. Your previous chat is saved.');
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

function message({role, content, sources = [], mode, elapsed, confidence, checks}) {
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
  const meta = node('div', 'meta');
  const copy = button('Copy answer', async () => {
    try {
      await navigator.clipboard.writeText(content);
      toast('Answer copied');
    } catch { toast('Copy unavailable. Select the answer to copy it manually.'); }
  }, '', 'copy');
  copy.append('Copy');
  const chat = currentId;
  const turn = thread.querySelectorAll('.byline').length + 1;
  const rate = button('Give feedback on answer ' + turn, () => openFeedback(chat, turn), 'rate', 'review');
  rate.append('Feedback');
  meta.append(copy, rate);
  const modes = {verified: 'Verified quotes', extractive: 'Local answer', fallback: 'Local answer · Gemini unavailable'};
  if (mode) meta.append('· ', modes[mode] || mode);
  if (Number.isFinite(elapsed)) meta.append(' · ', elapsed < 0.1 ? '<0.1 s' : elapsed.toFixed(1) + ' s');
  if (Number.isFinite(confidence)) meta.append(' · Retrieval score ', percent(confidence));
  if (checks) meta.append(' · Citation checks ', String(checks.accepted), ' accepted, ', String(checks.rejected), ' rejected');
  if (checks?.recovered) meta.append(' · Recovered by graph search');
  article.append(meta);
  return article;
}

async function send(event) {
  event.preventDefault();
  const prompt = question.value.trim();
  if (!prompt || busy || byId('send').disabled) return;
  busy = true;
  showMessage('error', '');
  enterThread(currentId ? byId('title').textContent : prompt);
  const user = message({role: 'user', content: prompt});
  const loading = node('div', 'message pending', source.value === 'web' ? 'Checking Minecraft creator guides…' : 'Checking the local library…');
  thread.append(user, loading);
  thread.scrollTop = thread.scrollHeight;
  try {
    const request = { question: prompt, chat_id: currentId, source: source.value };
    if (['advanced', 'neural'].includes(ranking.value)) request.ranking = ranking.value;
    else request.trained = ranking.value === 'trained';
    const data = await api('ask', 'POST', request);
    currentId = data.chat_id;
    const answer = message({role: 'assistant', content: data.answer, ...data});
    loading.replaceWith(answer);
    // Reveal short replies in full and start long replies at their first line.
    answer.scrollIntoView({block: answer.offsetHeight > thread.clientHeight ? 'start' : 'nearest'});
    try { await refresh(); } catch { toast('Reload to refresh the conversation list.'); }
  } catch (err) {
    loading.remove();
    user.remove();
    question.value = prompt;
    if (!currentId) newChat(true);
    showMessage('error', err.message, true);
  } finally {
    busy = false;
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
  list.replaceChildren();
  byId('docHeading').textContent = 'Documents (' + state.documents.length + ')';
  if (!state.documents.length) list.append(node('p', 'empty', 'No documents yet.'));
  for (const doc of state.documents) {
    const row = node('div', 'row');
    const open = button(doc.name, () => preview(doc.name), '', 'file');
    const title = node('span', 'truncate', doc.name);
    title.append(node('small', '', (doc.removable ? 'Uploaded' : 'Built-in') + ' · ' + sizeLabel(doc.size) +
      (searchable(doc) ? '' : ' · Excluded from game search')));
    open.append(title);
    row.append(open);
    if (doc.removable) row.append(button('Delete ' + doc.name, () => confirmDelete(doc, 'documents'), 'icon remove', 'trash'));
    list.append(row);
  }
}

function openLibrary() {
  closeMobileNav();
  if (!uploading) showMessage('libraryFeedback', '');
  library.showModal();
}

async function preview(name) {
  byId('fileTitle').textContent = name;
  const text = byId('fileText');
  text.textContent = 'Loading…';
  viewer.showModal();
  try {
    const data = await api('source?name=' + encodeURIComponent(name));
    if (byId('fileTitle').textContent === name) text.textContent = data.text;
  } catch (err) {
    if (byId('fileTitle').textContent === name) text.textContent = err.message;
  }
  text.scrollTop = 0;
}

async function upload(file) {
  if (!file || uploading) return;
  if (file.size > 5 * 1024 * 1024) return showMessage('libraryFeedback', 'Choose a file no larger than 5 MiB.', true);
  if (!/\.(md|pdf|txt|docx)$/i.test(file.name)) return showMessage('libraryFeedback', 'Choose a PDF, DOCX, TXT or Markdown file.', true);
  const form = new FormData();
  form.append('file', file);
  showMessage('libraryFeedback', 'Adding ' + file.name + '…');
  uploading = true;
  syncControls();
  byId('dropzone').disabled = true;
  try {
    await api('documents', 'POST', form);
    await refresh();
    const added = state.documents.find(doc => doc.name === file.name);
    showMessage('libraryFeedback', added && !searchable(added) ?
      'Saved but excluded from search. Include “Game guide” and the game title in the text.' :
      file.name + ' added to your library.');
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
  if (event.key === 'Escape' && !document.querySelector('dialog[open]')) closeMobileNav();
});
byId('newChat').onclick = () => newChat();
source.onchange = changeSource;
ranking.onchange = () => {
  rankingChoices[source.value] = ranking.value;
  try { sessionStorage.setItem('atlas.ranking.' + source.value, ranking.value); }
  catch { /* This choice still applies until the page closes. */ }
};
question.oninput = resizeInput;
question.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    byId('composer').requestSubmit();
  }
};
byId('composer').onsubmit = send;
for (const close of document.querySelectorAll('[data-close]')) close.onclick = () => close.closest('dialog').close();
byId('attach').onclick = byId('openLibrary').onclick = openLibrary;
byId('useLibrary').onclick = () => {
  library.close();
  if (source.value !== 'local') {
    source.value = 'local';
    changeSource();
  }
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
const scopeName = value => value === 'web' ? 'Bedrock add-ons' : 'Local guides';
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
    for (const name of data.choices[row.source]) correction.add(new Option(name, name));
    if (row.correction && data.choices[row.source].includes(row.correction)) correction.value = row.correction;
    byId('approvalInfo').textContent = local ?
      'Only approved questions and source labels can be used for offline training. Saving or editing feedback requires separate approval.' :
      'Web feedback is saved for your review only.';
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
  showMessage('memoryStatus', 'Loading notes…');
  try {
    const data = await api('memory');
    const notes = data.notes.filter(item => item.source === noteScope.value);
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
      ['Model calls', number(data.model_calls)], ['Input tokens', number(data.input_tokens)], ['Output tokens', number(data.output_tokens)],
    ]);
    const estimate = Number.isFinite(data.estimated_usd) ? '$' + data.estimated_usd.toFixed(4) : 'Unavailable';
    body.append(node('p', 'cost', 'Estimated cost · ' + estimate));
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

async function connect() {
  syncControls();
  try {
    await refresh();
  } catch (err) {
    byId('status').textContent = 'Disconnected';
    showMessage('error', err.message, true);
    const retry = button('Retry', connect);
    retry.textContent = 'Retry';
    byId('error').append(retry);
  }
}

connect();
