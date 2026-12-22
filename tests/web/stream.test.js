// Run with node --test tests/web/stream.test.js. No browser, server or network.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const script = readFileSync(join(__dirname, '../../rag_agent/web/static/app.js'), 'utf8');

function page(routes, { streams = true } = {}) {
  class Element {
    value = '';
    children = [];
    dataset = {};
    classList = { toggle() {} };
    addEventListener(event, handler) { this['on' + event] = handler; }
    setAttribute(name, value) { this[name] = value; }
    querySelectorAll() { return []; }
    get textContent() { return this.children.map(child => child.textContent ?? child).join(''); }
    set textContent(value) { this.replaceChildren(value); }
    append(...items) { this.children.push(...items); }
    replaceChildren(...items) { this.children = items; }
  }
  const elements = {};
  const byId = id => elements[id] ??= new Element();
  const calls = [];
  const window = {
    document: {
      getElementById: byId, createElement: () => new Element(), createElementNS: () => new Element(),
      querySelectorAll: () => [], addEventListener() {},
    },
    URLSearchParams, FormData, setTimeout, clearTimeout, setInterval, clearInterval,
    ...(streams ? { TextDecoderStream, ReadableStream } : {}),
    location: { hash: '' },
    matchMedia: () => ({ addEventListener() {} }),
    fetch: (url, options) => {
      calls.push(url);
      // The startup state request stays pending; other routes answer from the test.
      return routes[url] ? Promise.resolve(routes[url](options)) : new Promise(() => {});
    },
  };
  vm.runInNewContext(script, window);
  return { askStreaming: window.askStreaming, savedAfterStop: window.savedAfterStop,
    checkStoppedTurn: window.checkStoppedTurn, calls };
}

test('Stop waits during a write and only identifies a missing reply on an idle server', async () => {
  const { checkStoppedTurn, calls } = page({});
  const read = writing => checkStoppedTurn({chats: [], writing}, new Set(), null, 'Question', 'local', 0);
  assert.equal((await read(true)).status, 'waiting');
  assert.equal((await read(undefined)).status, 'waiting'); // an older server
  assert.equal((await read(false)).status, 'missing');
  assert.equal((await checkStoppedTurn({chats: [], writing: false}, new Set(), 'removed',
    'Question', 'local', 1)).status, 'deleted');
  assert.equal(calls.filter(c => c.startsWith('/api/chats/')).length, 0);
});

test('Stop checks a saved answer before restoring a draft on an idle server', async () => {
  const messages = [{role: 'user', content: 'Question'}, {role: 'assistant', content: 'Reply'}];
  const { checkStoppedTurn } = page({
    '/api/chats/kept': () => new Response(JSON.stringify({source: 'local', messages})),
  });
  const result = await checkStoppedTurn({chats: [{id: 'kept'}], writing: false},
    new Set(), 'kept', 'Question', 'local', 0);
  assert.equal(result.status, 'saved');
  assert.equal(result.data.id, 'kept');
});

test('Stop only restores the new chat for this question and source, even with another tab', async () => {
  const prompt = 'What time?';
  const chat = text => new Response(JSON.stringify({
    source: 'local', messages: [{role: 'user', content: text}, {role: 'assistant', content: 'At ten.'}],
  }));
  const { savedAfterStop, calls } = page({
    '/api/chats/right': () => chat(prompt),
    '/api/chats/wrong': () => chat('Different question'),
  });
  const candidates = ['old', 'other', 'wrong', 'right'].map(id =>
    ({id, source: id === 'other' ? 'general' : 'local', title: prompt}));
  const result = await savedAfterStop(candidates, new Set(['old']), null, prompt, 'local', 0);
  assert.equal(result.id, 'right');
  assert.deepEqual(calls.filter(c => c.startsWith('/api/chats/')), ['/api/chats/wrong', '/api/chats/right']);
});

test('Stop ignores an older matching turn and a newer reply to another question', async () => {
  const messages = [{role:'user', content:'Same?'}, {role:'assistant', content:'Earlier.'},
    {role:'user', content:'Unrelated?'}, {role:'assistant', content:'Another tab.'}];
  const { savedAfterStop } = page({
    '/api/chats/existing': () => new Response(JSON.stringify({source:'local', messages})),
  });
  const read = () => savedAfterStop([], new Set(), 'existing', 'Same?', 'local', 1);
  assert.equal(await read(), null);
  messages.push({role:'user', content:'Same?'}, {role:'assistant', content:'New answer.'});
  const restored = await read();
  assert.equal(restored.id, 'existing');
  assert.equal(restored.messages.at(-1).content, 'New answer.');
});

// A streamed body that arrives in uneven chunks, as a real network would deliver it.
function ndjson(lines, status = 200) {
  const text = lines.map(line => JSON.stringify(line) + '\n').join('');
  const parts = [text.slice(0, 7), text.slice(7, 30), text.slice(30)];
  return new Response(new ReadableStream({
    start(controller) {
      for (const part of parts) controller.enqueue(new TextEncoder().encode(part));
      controller.close();
    },
  }), { status, headers: { 'Content-Type': 'application/x-ndjson' } });
}

test('streamed stages are reported in order and the final answer is returned', async () => {
  const { askStreaming } = page({ '/api/ask/stream': () => ndjson([
    { stage: 'warming' }, { stage: 'working' }, { stage: 'done', result: { answer: 'Four', chat_id: 'c1' } },
  ]) });
  const stages = [];
  const result = await askStreaming({ question: '2 + 2' }, stage => stages.push(stage));
  assert.deepEqual(stages, ['warming', 'working']);
  assert.equal(result.answer, 'Four');
});

test('an error line becomes the error message the user sees', async () => {
  const { askStreaming } = page({ '/api/ask/stream': () => ndjson([
    { stage: 'working' }, { stage: 'error', status: 400, detail: 'Add a document first.' },
  ]) });
  await assert.rejects(askStreaming({ question: 'x' }, () => {}), /Add a document first\./);
});

test('a busy server answers before streaming, with its own message', async () => {
  const { askStreaming } = page({ '/api/ask/stream': () => new Response(
    JSON.stringify({ detail: 'A request is already running. Try again when it finishes.' }), { status: 409 }) });
  await assert.rejects(askStreaming({ question: 'x' }, () => {}), /already running/);
});

test('an older server without streaming falls back to the plain request', async () => {
  const { askStreaming, calls } = page({
    '/api/ask/stream': () => new Response('{"detail":"Not Found"}', { status: 404 }),
    '/api/ask': () => new Response(JSON.stringify({ answer: 'Plain', chat_id: 'c2' }), { status: 200 }),
  });
  const result = await askStreaming({ question: 'x' }, () => {});
  assert.equal(result.answer, 'Plain');
  assert.deepEqual(calls.filter(url => url.startsWith('/api/ask')), ['/api/ask/stream', '/api/ask']);
});

test('a browser without stream support sends the question once, to the plain route', async () => {
  const { askStreaming, calls } = page({
    '/api/ask': () => new Response(JSON.stringify({ answer: 'Plain', chat_id: 'c3' }), { status: 200 }),
  }, { streams: false });
  assert.equal((await askStreaming({ question: 'x' }, () => {})).answer, 'Plain');
  assert.deepEqual(calls.filter(url => url.startsWith('/api/ask')), ['/api/ask']);
});

test('an accepted question is never sent again, even if the reply cannot be read', async () => {
  const { askStreaming, calls } = page({
    '/api/ask/stream': () => ({ ok: true, status: 200, body: null }),
    '/api/ask': () => assert.fail('the question was sent twice'),
  });
  await assert.rejects(askStreaming({ question: 'x' }, () => {}), /Reload to see the saved answer/);
  assert.deepEqual(calls.filter(url => url.startsWith('/api/ask')), ['/api/ask/stream']);
});

test('a stream that ends without an answer is an error, not a silent blank reply', async () => {
  const { askStreaming } = page({ '/api/ask/stream': () => ndjson([{ stage: 'working' }]) });
  await assert.rejects(askStreaming({ question: 'x' }, () => {}), /closed before Atlas finished/);
});
