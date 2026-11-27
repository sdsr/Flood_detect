// Run the actual embedded UI functions with a small DOM/canvas test double.
// These tests cover state/save contracts, not browser rendering or pixel geometry.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

function ui() {
  const source = fs.readFileSync(path.join(__dirname, '../tools/manual_label_server.py'), 'utf8');
  const script = source.match(/<script>([\s\S]*?)<\/script>/)[1]
    .replace(/\nloadFrame\(index\);\s*$/, '\n');
  function element() {
    const context = {
      operations: [],
      clearRect() { this.operations = []; },
      fill() { this.operations.push('fill'); },
      save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
      drawImage() {}, stroke() {}, arc() {},
      getImageData() { return { width: 100, height: 100, data: [] }; },
      putImageData() {},
    };
    return {
      width: 100, height: 100, value: '', textContent: '', style: {}, dataset: {},
      getContext: () => context,
      toDataURL: () => 'data:image/png;base64,edited-mask',
      addEventListener() {}, appendChild() {}, classList: { toggle() {} },
    };
  }
  const nodes = new Map();
  const sandbox = vm.createContext({
    document: {
      getElementById(id) { if (!nodes.has(id)) nodes.set(id, element()); return nodes.get(id); },
      createElement: element, querySelector: element, querySelectorAll: () => [],
    },
    window: { addEventListener() {} },
    Image: class { constructor() { this.complete = false; } },
    location: { search: '' }, URLSearchParams,
    confirm: () => true,
    fetch: async () => { throw new Error('unexpected network request'); },
  });
  vm.runInContext(script, sandbox);
  // Avoid layout/network side effects, while retaining actual edit/save functions.
  vm.runInContext('draw = () => {}; loadStats = async () => {};', sandbox);
  return { sandbox, run: code => vm.runInContext(code, sandbox), nodes };
}

const polygon = '{class_id: 0, points: [[.1,.1],[.9,.1],[.9,.9],[.1,.9]]}';

test('Delete never discards unsaved brush pixels or pretends to delete stale polygons', () => {
  const { run, nodes } = ui();
  run(`labels = [${polygon}]; brushDirty = true; dirty = true; maskCtx.operations.push('erased'); deletePolygon(0);`);
  assert.equal(run('labels.length'), 1);
  assert.equal(run('brushDirty'), true);
  assert.equal(run('maskCtx.operations.join()'), 'erased');
  assert.match(nodes.get('status').textContent, /Save brush edits before deleting/);
});

test('Delete after brush save updates polygon rows and brush-tool preview', () => {
  const { run } = ui();
  run(`labels = [${polygon}]; setupBrushMaskFromLabels(); deletePolygon(0);`);
  assert.equal(run('labels.length'), 0);
  assert.equal(run('maskCtx.operations.length'), 0);
  assert.equal(run('overlayCtx.operations.length'), 0);
  assert.equal(run('dirty'), true);
});

test('Discarding brush edits and navigating resets frame-local tools and allows Delete', async () => {
  const { run, sandbox } = ui();
  sandbox.fetch = async () => ({
    ok: true,
    json: async () => ({
      index: 1, count: 2, name: 'next-frame.png',
      labels: [{ class_id: 0, points: [[.1,.1],[.9,.1],[.9,.9],[.1,.9]] }],
    }),
  });
  run(`labels = [${polygon}]; brushDirty = true; scribbleDirty = true; dirty = true;
    painting = true; lastPaint = [20, 20]; current = [[.1,.1]]; count = 2;
    maskCtx.operations.push('old-frame-edit'); applyZoom = () => {};`);
  await run('loadFrame(1)');
  assert.equal(run('index'), 1);
  assert.equal(run('dirty'), false);
  assert.equal(run('brushDirty'), false);
  assert.equal(run('scribbleDirty'), false);
  assert.equal(run('painting'), false);
  assert.equal(run('lastPaint'), null);
  assert.equal(run('current.length'), 0);
  run('image.naturalWidth = 100; image.naturalHeight = 100; image.onload();');
  assert.equal(run('maskCtx.operations.join()'), 'fill');
  run('deletePolygon(0)');
  assert.equal(run('labels.length'), 0);
  assert.equal(run('maskCtx.operations.length'), 0);
  assert.equal(run('dirty'), true);
});

test('Cancelling navigation retains the current frame brush edits', async () => {
  const { run, sandbox } = ui();
  sandbox.confirm = () => false;
  run(`labels = [${polygon}]; brushDirty = true; scribbleDirty = true; dirty = true;
    painting = true; lastPaint = [20, 20]; count = 2; maskCtx.operations.push('edited');`);
  await run('loadFrame(1)');
  assert.equal(run('index'), 0);
  assert.equal(run('brushDirty'), true);
  assert.equal(run('scribbleDirty'), true);
  assert.equal(run('maskCtx.operations.join()'), 'edited');
});

test('Finish preserves brush erasures and adds the polygon to both save/display masks', () => {
  const { run } = ui();
  run("brushDirty = true; maskCtx.operations.push('erased'); current = [[.1,.1],[.2,.1],[.2,.2]]; finishPolygon();");
  assert.equal(run('maskCtx.operations.join()'), 'erased,fill');
  assert.equal(run('overlayCtx.operations.join()'), 'fill');
  assert.equal(run('labels.length'), 1);
  assert.equal(run('current.length'), 0);
  assert.equal(run('brushDirty'), true);
});

for (const operation of ['expandScribble()', 'refineCurrent()']) {
  test(`${operation} updates an already-dirty brush mask`, async () => {
    const { run, sandbox } = ui();
    sandbox.fetch = async () => ({ ok: true, json: async () => ({ labels: [{ class_id: 0, points: [[.1,.1],[.2,.1],[.2,.2]] }] }) });
    run("brushDirty = true; scribbleDirty = true; current = [[.1,.1],[.2,.1],[.2,.2]]; maskCtx.operations.push('erased');");
    await run(operation);
    assert.equal(run('labels.length'), 1);
    assert.equal(run('maskCtx.operations.join()'), 'erased,fill');
    assert.equal(run('overlayCtx.operations.join()'), 'fill');
    assert.equal(run('brushDirty'), true);
  });
}

test('Smooth does not overwrite a dirty brush mask', async () => {
  const { run, nodes } = ui();
  run(`labels = [${polygon}]; brushDirty = true; maskCtx.operations.push('erased');`);
  await run('smoothAll()');
  assert.equal(run('maskCtx.operations.join()'), 'erased');
  assert.match(nodes.get('status').textContent, /Save brush edits before smoothing/);
});

for (const operation of ["propagate('next')", "setSaveDataset('other-folder')"]) {
  test(`${operation} stops if saving the brush mask fails`, async () => {
    const { run, sandbox, nodes } = ui();
    const requests = [];
    sandbox.fetch = async (url, options) => {
      requests.push({ url, body: JSON.parse(options.body) });
      return { ok: false, text: async () => JSON.stringify({ error: 'enclosed hole; nothing saved' }) };
    };
    run(`labels = [${polygon}]; dirty = true; brushDirty = true;`);
    await run(operation);
    assert.equal(requests.length, 1);
    assert.match(requests[0].url, /^\/api\/labels/);
    assert.equal(requests[0].body.mask_png, 'data:image/png;base64,edited-mask');
    assert.equal(run('brushDirty'), true);
    assert.equal(run('dirty'), true);
    assert.match(nodes.get('status').textContent, /Save failed.*enclosed hole/);
  });
}

test('Successful save clears dirty state and redraws from returned canonical labels', async () => {
  const { run, sandbox } = ui();
  sandbox.fetch = async () => ({ ok: true, json: async () => ({ labels: [] }) });
  run(`labels = [${polygon}]; dirty = true; brushDirty = true;`);
  assert.equal(await run('saveLabels(false)'), true);
  assert.equal(run('labels.length'), 0);
  assert.equal(run('brushDirty'), false);
  assert.equal(run('dirty'), false);
  assert.equal(run('maskCtx.operations.length'), 0);
});
