// Run with: node --test tests/frontend/test_task_event_lifecycle.cjs
// Offline checks for the ordered task event protocol handled by scripts.js.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const root = path.resolve(__dirname, '../..');
const showdown = require(path.join(root, 'frontend/vendor/js/showdown.min.js'));
const source = fs.readFileSync(path.join(root, 'frontend/scripts.js'), 'utf8');

function createClient() {
  const element = () => ({
    innerHTML: '',
    textContent: '',
    className: '',
    style: {},
    value: 'Test research',
    scrollHeight: 0,
    classList: { add() {}, remove() {}, contains() { return false; } },
    appendChild() {},
    removeChild() {},
    setAttribute() {},
    removeAttribute() {},
    addEventListener() {},
    querySelectorAll: () => [],
  });
  const elements = Object.fromEntries([
    'output', 'reportContainer', 'selectedImagesContainer', 'status',
    'reportActions', 'task', 'historyPanel', 'toast-notification',
  ].map((id) => [id, element()]));
  const sockets = [];
  const timers = [];
  const context = vm.createContext({
    window: {
      location: { protocol: 'http:', host: 'localhost:8000', pathname: '/' },
      addEventListener() {},
    },
    document: {
      getElementById: (id) => elements[id] || null,
      querySelector: (selector) => selector === 'select[name="report_type"]'
        ? { value: 'research_report' } : null,
      querySelectorAll: () => [],
      createElement: element,
      addEventListener() {},
    },
    WebSocket: class {
      constructor(url) { this.url = url; sockets.push(this); }
      close() {}
      send() {}
    },
    DOMPurify: { sanitize: (html) => html },
    showdown,
    console: { log() {}, debug() {}, warn() {}, error() {} },
    setTimeout(callback, delay) { timers.push({ callback, delay }); },
    clearTimeout() {},
  });
  vm.runInContext(source, context);

  return {
    start() { vm.runInContext('GPTResearcher.startResearch()', context); },
    sendEvent(data) {
      sockets.at(-1).onmessage({ data: JSON.stringify(data) });
    },
    send(type, output) { this.sendEvent({ type, output }); },
    status() { return elements.status; },
    html() { return elements.reportContainer.innerHTML; },
    socketUrl() { return sockets.at(-1).url; },
  };
}

test('stage start updates the visible stage before terminal success', () => {
  const client = createClient();
  client.start();
  assert.match(client.socketUrl(), /task_id=task_/);

  client.sendEvent({
    type: 'stage', event: 'stage_start', seq: 2,
    stage: 'writing_chapter_2', stage_label: '正在写第二章',
  });
  assert.equal(client.status().textContent, 'Research in progress: 正在写第二章');
  assert.equal(client.status().className, 'alert alert-info');

  client.send('report', 'Chapter two stream');
  assert.match(client.html(), /Chapter two stream/);

  client.sendEvent({
    type: 'path', event: 'task_succeeded', seq: 4,
    output: { md: '/outputs/test.md' }, report: '# Final report\n\nComplete body.\n',
  });
  assert.equal(client.status().innerHTML, 'Research finished!');
  assert.equal(client.status().className, 'alert alert-success');
  assert.match(client.html(), /<h1[^>]*>Final report<\/h1>/);
  assert.match(client.html(), /Complete body/);
  assert.doesNotMatch(client.html(), /Chapter two stream/);
});

test('task failure renders an explicit failed status and never enters success state', () => {
  const client = createClient();
  client.start();
  client.sendEvent({
    type: 'stage', event: 'stage_start', seq: 1,
    stage: 'writing_chapter_2', stage_label: '正在写第二章',
  });
  client.send('report', '# Chapter 2\n\nTruncated content');

  client.sendEvent({
    type: 'error', event: 'task_failed', seq: 3, status: 'failed',
    error: { type: 'RuntimeError', message: 'model stream disconnected' },
    output: 'Research task failed: model stream disconnected',
  });

  assert.equal(client.status().className, 'alert alert-danger');
  assert.match(client.status().textContent, /Research failed: model stream disconnected/);
  assert.match(client.html(), /Truncated content/);
});

test('legacy logs error frame is also treated as a terminal failure', () => {
  const client = createClient();
  client.start();
  client.sendEvent({
    type: 'logs', content: 'error', output: 'Unexpected pipeline failure', seq: 9,
  });
  assert.equal(client.status().className, 'alert alert-danger');
  assert.match(client.status().textContent, /Unexpected pipeline failure/);
});

test('top-level stage and task_failed event names use the same UI state', () => {
  const client = createClient();
  client.start();
  client.sendEvent({
    type: 'stage_start', stage: 'writing_chapter_3', stage_label: '正在写第三章', seq: 1,
  });
  assert.equal(client.status().textContent, 'Research in progress: 正在写第三章');

  client.sendEvent({
    type: 'task_failed', seq: 2, error: { type: 'Boom', message: 'top-level failure' },
  });
  assert.equal(client.status().className, 'alert alert-danger');
  assert.match(client.status().textContent, /top-level failure/);
});
