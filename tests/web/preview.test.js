// Run with node --test tests/web/preview.test.js. No browser, server or network.
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { join } = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const script = readFileSync(join(__dirname, '../../rag_agent/web/static/app.js'), 'utf8');

function page(metrics) {
  // Exercise the actual handlers, with only the DOM operations they need.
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
    showModal() { this.open = true; }
    close() { this.open = false; this.onclose?.(); }
  }
  const elements = {};
  const byId = id => elements[id] ??= new Element();
  const pending = [];
  const reviews = [];
  const window = {
    document: {
      getElementById: byId, createElement: () => new Element(),
      createElementNS: () => new Element(),
      querySelectorAll: () => [], addEventListener() {},
    },
    URLSearchParams, setTimeout, clearTimeout, setInterval, clearInterval,
    location: { hash: '' },
    matchMedia: () => ({ addEventListener() {} }),
    fetch: url => new Promise(resolve => {
      // Leave the unrelated startup refresh pending.
      if (url.startsWith('/api/source?')) {
        pending.push(text => resolve({ ok: true, json: async () => ({ text }) }));
      } else if (url === '/api/metrics') {
        resolve({ ok: true, json: async () => metrics });
      } else if (url.startsWith('/api/review?')) {
        reviews.push(new URLSearchParams(url.split('?')[1]));
      }
    }),
  };
  vm.runInNewContext(script, window);
  return {
    preview: window.preview, pending, viewer: byId('viewer'), title: byId('fileTitle'), text: byId('fileText'),
    loadMetrics: window.loadMetrics, metricsBody: byId('metricsBody'),
    message: window.message, reviews,
  };
}

test('feedback uses the saved turn when another tab has added unseen replies', () => {
  const { message, reviews } = page();
  const reply = message({ role: 'assistant', content: 'Answer in this tab', turn: 3 });
  const actions = reply.children.find(el => el.className === 'meta');
  actions.children.find(el => el.className === 'rate').onclick();
  assert.equal(reviews[0].get('turn'), '3');
});

test('performance distinguishes local calls from Gemini usage and cost', async () => {
  const { loadMetrics, metricsBody } = page({
    requests: 5, failed: 0, avg_ms: 80, p95_ms: 110,
    model_calls: 5, local_model_calls: 3, remote_model_calls: 2,
    input_tokens: 1200, output_tokens: 90, estimated_usd: 0.0123, benchmark: null,
  });
  await loadMetrics();
  assert.match(metricsBody.textContent, /Local calls\s*3/);
  assert.match(metricsBody.textContent, /Gemini calls\s*2/);
  assert.match(metricsBody.textContent, /Estimated Gemini cost.*\$0\.0123/);
});

test('closing the shared document viewer clears the name and excerpts', async () => {
  const { preview, pending, viewer, title, text } = page();
  const request = preview('notes.md');
  pending[0]('Private excerpt');
  await request;
  assert.equal(text.textContent, 'Private excerpt');
  viewer.close();
  assert.equal(text.textContent, '');
  assert.equal(title.textContent, '');
});

test('reopening the same filename ignores a late response from the previous preview', async () => {
  const { preview, pending, viewer, text } = page();
  const old = preview('notes.md');
  viewer.close();
  const current = preview('notes.md');
  pending[1]('Current contents');
  await current;
  pending[0]('Obsolete contents');
  await old;
  assert.equal(text.textContent, 'Current contents');
});
