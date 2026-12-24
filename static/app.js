const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n; };
const clone = o => JSON.parse(JSON.stringify(o));

const S = { photo: null, params: {}, history: [], at: -1, tab: 'adjust', tool: 'object', brush: 40, variants: 2,
  zoom: 'fit', scale: 1, x: 0, y: 0, compare: false, split: .5, presets: [], preset: null, job: null, results: [], preview: null, sample: null };

// ------------------------------------------------------------------ server
async function api(path, opts = {}) {
  if (opts.json) opts = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(opts.json), raw: opts.raw };
  let r;
  try { r = await fetch('/api/' + path, opts); }
  catch (e) { if (e.name === 'AbortError') throw e; throw new Error('The editor is not running. Double-click Start Relight.bat to start it again.'); }
  if (!r.ok) { const d = await r.json().catch(() => ({})); throw new Error(typeof d.detail === 'string' ? d.detail : 'That did not work. Try again.'); }
  if (opts.raw) return r;
  return (r.headers.get('content-type') || '').includes('json') ? r.json() : r.blob();
}
let toastTimer;
function toast(msg, ms = 5000) { const t = $('#toast'); t.textContent = msg; t.hidden = false; clearTimeout(toastTimer); toastTimer = setTimeout(() => t.hidden = true, ms); }
const guard = fn => async (...a) => { try { return await fn(...a); } catch (e) { if (e.name !== 'AbortError') toast(e.message); } };
function download(blob, name) { const a = el('a', { href: URL.createObjectURL(blob), download: name }); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 4000); }

// ------------------------------------------------------------------ sliders
const BANDS = ['red', 'orange', 'yellow', 'green', 'aqua', 'blue', 'purple', 'magenta'];
const BAND_HEX = { red: '#e0483e', orange: '#e88a35', yellow: '#dcc53a', green: '#4fae4f', aqua: '#3fb5b5', blue: '#4778dd', purple: '#8a5bd6', magenta: '#d152a8' };
const HUES = 'linear-gradient(90deg,#e33,#ee3,#3e3,#3ee,#33e,#e3e,#e33)';
const GROUPS = [
  ['Light', [['exposure', 'Exposure', -4, 4, .05], ['contrast', 'Contrast'], ['highlights', 'Highlights'], ['shadows', 'Shadows'], ['whites', 'Whites'], ['blacks', 'Blacks']], true],
  ['Colour', [['temp', 'Temperature', -100, 100, 1, 'linear-gradient(90deg,#4a7fd6,#777,#e0a63a)'], ['tint', 'Tint', -100, 100, 1, 'linear-gradient(90deg,#4fae4f,#777,#d152a8)'], ['vibrance', 'Vibrance'], ['saturation', 'Saturation']], true],
  ['Curve', 'curve'],
  ['Colour mixer', 'mixer'],
  ['Colour grading', [['shadow_hue', 'Shadows hue', 0, 360, 1, HUES], ['shadow_sat', 'Shadows strength', 0], ['mid_hue', 'Midtones hue', 0, 360, 1, HUES], ['mid_sat', 'Midtones strength', 0], ['high_hue', 'Highlights hue', 0, 360, 1, HUES], ['high_sat', 'Highlights strength', 0], ['balance', 'Balance']]],
  ['Effects', [['texture', 'Texture'], ['clarity', 'Clarity'], ['dehaze', 'Dehaze'], ['fade', 'Fade', 0], ['vignette', 'Vignette']]],
  ['Glow and grain', [['glow', 'Glow', 0], ['bloom', 'Bloom', 0], ['halation', 'Halation', 0], ['glow_spread', 'Spread'], ['glow_warmth', 'Warmth'], ['grain', 'Grain', 0], ['grain_size', 'Grain size']]],
  ['Detail', [['sharpen', 'Sharpening', 0], ['denoise', 'Noise reduction', 0]]],
];
const inputs = {};
const whole = { prefix: 's-', inputs, store: () => S.params, moved: () => {}, name: '' };
function slider([key, label, min = -100, max = 100, step = 1, track], on = whole) {
  const id = on.prefix + key, out = el('output'), input = el('input', { id, type: 'range', min, max, step, value: 0 });
  if (track) input.style.setProperty('--track', track);
  const lab = el('label', { htmlFor: id, textContent: label, title: 'Double-click to reset' });
  const show = () => { const v = +input.value; out.textContent = key === 'exposure' ? (v > 0 ? '+' : '') + v.toFixed(2) : (v > 0 && min < 0 ? '+' : '') + v; };
  const set = v => { const p = on.store(); if (v) p[key] = v; else delete p[key]; show(); on.moved(); };
  input.oninput = () => { set(+input.value); render(true); };
  input.onchange = () => commit(on.name + label);
  const zero = () => { input.value = 0; set(0); render(); commit(on.name + label); };
  input.ondblclick = lab.ondblclick = zero;
  on.inputs[key] = { input, show };
  show();
  return el('div', { className: 'slider' }, lab, out, input);
}
function buildSliders() {
  for (const [name, items, open] of GROUPS) {
    const d = el('details', { open: !!open }, el('summary', { textContent: name }));
    if (items === 'curve') d.append(...curveEditor());
    else if (items === 'mixer') {
      const seg = el('div', { className: 'seg' }), pages = {};
      for (const [k, label] of [['hue', 'Hue'], ['sat', 'Saturation'], ['lum', 'Brightness']]) {
        pages[k] = el('div', { hidden: k !== 'hue' }, ...BANDS.map(b => slider([`${k}_${b}`, b[0].toUpperCase() + b.slice(1), -100, 100, 1, `linear-gradient(90deg,#444,${BAND_HEX[b]})`])));
        const btn = el('button', { textContent: label, onclick: () => { for (const p in pages) pages[p].hidden = p !== k; [...seg.children].forEach(c => c.setAttribute('aria-pressed', c === btn)); } });
        btn.setAttribute('aria-pressed', k === 'hue'); seg.append(btn);
      }
      d.append(seg, ...Object.values(pages));
    } else d.append(...items.map(i => slider(i)));
    if (name === 'Colour') {
      const bw = el('input', { type: 'checkbox', id: 's-bw', onchange: () => { if (bw.checked) S.params.bw = true; else delete S.params.bw; render(); commit('Black and white'); } });
      inputs.bw = { input: bw }; d.append(el('label', { htmlFor: 's-bw' }, bw, ' Black and white'));
    }
    $('#sliders').append(d);
  }
}
let drawCurve = () => {};
function curveEditor() {
  const keys = [['curve', 'All', '#eee'], ['curve_r', 'Red', '#ef5b51'], ['curve_g', 'Green', '#5fc15f'], ['curve_b', 'Blue', '#6a96ff']];
  let cur = keys[0], drag = -1, pts;
  const c = el('canvas', { className: 'curve', width: 576, height: 384, tabIndex: -1 }), g = c.getContext('2d'), seg = el('div', { className: 'seg' });
  const read = () => clone(S.params[cur[0]] || [[0, 0], [255, 255]]);
  const X = v => 12 + v / 255 * 552, Y = v => 372 - v / 255 * 360;
  drawCurve = () => {
    pts = drag >= 0 ? pts : read();
    g.clearRect(0, 0, 576, 384); g.strokeStyle = '#333'; g.lineWidth = 1; g.beginPath();
    for (let i = 0; i < 5; i++) { g.moveTo(X(i * 63.75), 12); g.lineTo(X(i * 63.75), 372); g.moveTo(12, Y(i * 63.75)); g.lineTo(564, Y(i * 63.75)); } g.stroke();
    g.strokeStyle = cur[2]; g.lineWidth = 3; g.beginPath();
    const f = spline(pts); for (let v = 0; v <= 255; v += 3) g.lineTo(X(v), Y(f(v))); g.stroke();
    g.fillStyle = cur[2]; for (const [x, y] of pts) { g.beginPath(); g.arc(X(x), Y(y), 7, 0, 7); g.fill(); }
  };
  const at = e => { const r = c.getBoundingClientRect(); return [Math.max(0, Math.min(255, ((e.clientX - r.left) / r.width * 576 - 12) / 552 * 255)), Math.max(0, Math.min(255, (372 - (e.clientY - r.top) / r.height * 384) / 360 * 255))]; };
  const near = p => pts.findIndex(q => Math.hypot(q[0] - p[0], (q[1] - p[1]) * .7) < 14);
  const store = () => { if (pts.length === 2 && pts[0][0] === 0 && pts[0][1] === 0 && pts[1][0] === 255 && pts[1][1] === 255) delete S.params[cur[0]]; else S.params[cur[0]] = pts.map(p => p.map(Math.round)); };
  c.onpointerdown = e => { pts = read(); const p = at(e); drag = near(p); if (drag < 0) { pts.push(p); pts.sort((a, b) => a[0] - b[0]); drag = pts.indexOf(p); } c.setPointerCapture(e.pointerId); store(); drawCurve(); render(true); };
  c.onpointermove = e => { if (drag < 0) return; const [x, y] = at(e); pts[drag] = [Math.max(drag ? pts[drag - 1][0] + 4 : 0, Math.min(drag < pts.length - 1 ? pts[drag + 1][0] - 4 : 255, x)), y]; store(); drawCurve(); render(true); };
  c.onpointerup = () => { if (drag >= 0) { drag = -1; commit('Curve'); } };
  c.ondblclick = e => { pts = read(); const i = near(at(e)); if (i > 0 && i < pts.length - 1) pts.splice(i, 1); else pts = [[0, 0], [255, 255]]; store(); drawCurve(); render(); commit('Curve'); };
  keys.forEach(k => { const b = el('button', { textContent: k[1], onclick: () => { cur = k; [...seg.children].forEach(n => n.setAttribute('aria-pressed', n === b)); drawCurve(); } }); b.setAttribute('aria-pressed', k === cur); seg.append(b); });
  return [seg, c, el('p', { className: 'hint', textContent: 'Click to add a point. Double-click a point to remove it.' })];
}
function spline(p) {
  const n = p.length, d = [], m = [];
  for (let i = 0; i < n - 1; i++) d.push((p[i + 1][1] - p[i][1]) / Math.max(1e-6, p[i + 1][0] - p[i][0]));
  for (let i = 0; i < n; i++) m.push(i === 0 ? d[0] : i === n - 1 ? d[n - 2] : (d[i - 1] + d[i]) / 2);
  d.forEach((s, i) => { if (!s) m[i] = m[i + 1] = 0; else { const q = Math.hypot(m[i] / s, m[i + 1] / s); if (q > 3) { m[i] *= 3 / q; m[i + 1] *= 3 / q; } } });
  return v => { let i = 0; while (i < n - 2 && v >= p[i + 1][0]) i++; const h = Math.max(1e-6, p[i + 1][0] - p[i][0]), t = Math.max(0, Math.min(1, (v - p[i][0]) / h)), t2 = t * t, t3 = t2 * t;
    return Math.max(0, Math.min(255, (2 * t3 - 3 * t2 + 1) * p[i][1] + (t3 - 2 * t2 + t) * h * m[i] + (3 * t2 - 2 * t3) * p[i + 1][1] + (t3 - t2) * h * m[i + 1])); };
}
function syncSliders() {
  for (const k in inputs) { const { input, show } = inputs[k]; if (k === 'bw') input.checked = !!S.params.bw; else { input.value = S.params[k] || 0; show(); } }
  drawCurve();
  $('#savePreset').disabled = !Object.keys(look()).length;
}
const travels = m => m.kind !== 'bitmap' || m.auto === 'subject';           // painted masks only fit the photo they were painted on
function look() {
  const { masks = [], ...rest } = S.params, keep = masks.filter(m => travels(m) && !m.off && Object.keys(m.params).length);
  return keep.length ? { ...rest, masks: keep } : rest;
}

// ------------------------------------------------------------------ render
let busy = false, next = null, shown;
function render(fast = false) { next = { fast }; pump(); }
async function pump() {
  if (busy || !next || !S.photo) return;
  busy = true;
  const { fast } = next; next = null;
  const v = S.preview || S.photo.version;
  const need = Math.max(S.photo.width, S.photo.height) * S.scale * devicePixelRatio;
  try {
    const blob = await api('render', { json: { version: v, params: S.params, size: fast ? 1000 : Math.round(Math.min(4096, Math.max(1000, need))) } });
    const url = URL.createObjectURL(blob), img = $('#after');
    img.src = url; await img.decode().catch(() => {});
    if (shown) URL.revokeObjectURL(shown); shown = url;
    histogram(img);
  } catch (e) { toast(e.message); }
  busy = false;
  if (next) pump(); else if (fast) { clearTimeout(pump.t); pump.t = setTimeout(() => !busy && !next && render(), 180); }
}
const hc = new OffscreenCanvas(160, 120).getContext('2d', { willReadFrequently: true });
function histogram(img) {
  hc.drawImage(img, 0, 0, 160, 120);
  const d = hc.getImageData(0, 0, 160, 120).data, bins = [0, 1, 2].map(() => new Float32Array(72));
  for (let i = 0; i < d.length; i += 4) for (let c = 0; c < 3; c++) bins[c][Math.min(71, d[i + c] * 72 / 256 | 0)]++;
  const max = Math.max(...bins.flatMap(b => [...b].slice(1, 71))) || 1, g = $('#histogram').getContext('2d');
  g.globalCompositeOperation = 'source-over'; g.clearRect(0, 0, 288, 72); g.globalCompositeOperation = 'lighter';
  ['#c33', '#3a3', '#46d'].forEach((col, c) => { g.fillStyle = col; g.beginPath(); g.moveTo(0, 72); bins[c].forEach((n, i) => g.lineTo(i * 4 + 2, 72 - Math.min(1, n / max) * 68)); g.lineTo(288, 72); g.fill(); });
}
async function loadBefore() {
  const blob = await api('render', { json: { version: S.photo.original, params: {}, size: 1600 } });
  $('#before').src = URL.createObjectURL(blob);
}

// ------------------------------------------------------------------ history
function commit(label) {
  if (!S.photo) return;
  const last = S.history[S.at], state = { version: S.photo.version, params: clone(S.params), preset: S.preset };
  if (last && last.version === state.version && JSON.stringify(last.params) === JSON.stringify(state.params)) return;
  S.history = [...S.history.slice(0, S.at + 1), { ...state, label }]; S.at = S.history.length - 1; syncHistory();
}
function syncHistory() {
  $('#undo').disabled = S.at <= 0; $('#redo').disabled = S.at >= S.history.length - 1;
  $('#undo').title = S.at > 0 ? `Undo ${S.history[S.at].label} (Ctrl+Z)` : 'Undo (Ctrl+Z)';
  $('#savePreset').disabled = !Object.keys(look()).length;
}
function travel(d) {
  if (S.job || !S.history[S.at + d]) return;
  dropResults(); S.at += d;
  const h = S.history[S.at], changed = h.version !== S.photo.version;
  S.photo.version = h.version; S.params = clone(h.params); S.preset = h.preset;
  syncSliders(); syncHistory(); markPreset(); syncMasks(); render(); if (changed) thumbs();
}

// ------------------------------------------------------------------ open
async function adopt(info, sample = null) {
  if (S.job) await api(`job/${S.job}/cancel`, { method: 'POST' });
  S.photo = { ...info, original: info.version }; S.params = {}; S.history = []; S.at = -1; S.preset = null; S.sample = sample; S.preview = null; S.mask = null; drawn = lastClick = null; S.results = [];
  $('#empty').hidden = true; $('#photo').hidden = false; mg.clearRect(0, 0, mask.width, mask.height); $('#filename').textContent = `${info.name.split('/').pop()}, ${info.width} × ${info.height}`;
  for (const id of ['compare', 'zoom', 'export', 'recCurrent']) $('#' + id).disabled = false;
  const s = Math.min(1, 1600 / Math.max(info.width, info.height)), m = $('#mask');
  m.width = Math.round(info.width * s); m.height = Math.round(info.height * s);
  fit(); syncSliders(); commit('Open'); dropResults(); render(); loadBefore().catch(() => {}); thumbs(); markPreset(); syncMasks(); refreshAI();
  $$('#film button').forEach(b => b.classList.toggle('on', b.dataset.name === sample));
  if (info.embedded && Object.keys(info.embedded.params).length) toast('Lightroom settings found in this file. Choose “Recognise a look” to turn them into a preset.');
}
const openFile = guard(async f => { const fd = new FormData(); fd.append('file', f); toast('Opening…'); const info = await api('open', { method: 'POST', body: fd }); $('#toast').hidden = true; await adopt(info); if (info.note) toast(info.note, 15000); });
const openSample = guard(async n => adopt(await api('open-sample?name=' + encodeURIComponent(n), { method: 'POST' }), n));
let picked;
function choose(accept, fn) { const f = $('#file'); f.accept = accept; f.value = ''; picked = fn; f.click(); }
$('#file').onchange = e => e.target.files[0] && (picked || openFile)(e.target.files[0]);
const IMAGES = 'image/*,.dng,.cr2,.cr3,.nef,.arw,.raf,.orf,.rw2,.pef,.srw';

// ------------------------------------------------------------------ view
function place() {
  const p = $('#photo'); p.style.width = S.photo.width * S.scale + 'px'; p.style.height = S.photo.height * S.scale + 'px';
  p.style.transform = `translate(${S.x}px,${S.y}px)`;
  $('#zoom').textContent = S.zoom === 'fit' ? 'Fit' : Math.round(S.scale * 100) + '%';
}
function fit() {
  if (!S.photo) return;
  const r = $('#stage').getBoundingClientRect(), pad = 24;
  S.zoom = 'fit'; S.scale = Math.min((r.width - pad * 2) / S.photo.width, (r.height - pad * 2) / S.photo.height, 2);
  S.x = (r.width - S.photo.width * S.scale) / 2; S.y = (r.height - S.photo.height * S.scale) / 2; place();
}
function zoomAt(scale, cx, cy) { const k = scale / S.scale; S.x = cx - (cx - S.x) * k; S.y = cy - (cy - S.y) * k; S.scale = scale; S.zoom = 'free'; place(); clearTimeout(zoomAt.t); zoomAt.t = setTimeout(() => render(), 200); }
new ResizeObserver(() => S.zoom === 'fit' && fit()).observe($('#stage'));
$('#stage').addEventListener('wheel', e => { if (!S.photo) return; e.preventDefault(); const r = $('#stage').getBoundingClientRect(); zoomAt(Math.min(6, Math.max(.03, S.scale * Math.exp(-e.deltaY * .0015))), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
$('#zoom').onclick = () => { const r = $('#stage').getBoundingClientRect(); if (S.zoom === 'fit') zoomAt(1, r.width / 2, r.height / 2); else { fit(); render(); } };
function setCompare(on) {
  S.compare = on; $('#compare').setAttribute('aria-pressed', on); $('#before').hidden = $('#split').hidden = !on;
  $('#before').style.clipPath = `inset(0 ${100 - S.split * 100}% 0 0)`; $('#split').style.left = S.split * 100 + '%';
}
$('#compare').onclick = () => setCompare(!S.compare);

// ------------------------------------------------------------------ selection
const mask = $('#mask'), mg = mask.getContext('2d', { willReadFrequently: true });
const TINT = [255, 90, 40];
let space = false;
const hasMask = () => { const d = mg.getImageData(0, 0, mask.width, mask.height).data; for (let i = 3; i < d.length; i += 4) if (d[i] > 127) return true; return false; };
let lastClick = null;          // clicking the same spot again steps from part to whole
async function click(p, subtract) {
  const v = S.photo.version, near = lastClick && lastClick.v === v && lastClick.sub === subtract && Math.hypot((p[0] - lastClick.p[0]) * S.photo.width, (p[1] - lastClick.p[1]) * S.photo.height) * S.scale < 14;
  if (near) mg.putImageData(lastClick.under, 0, 0);
  const mine = near ? { ...lastClick } : { v, p, sub: subtract, under: mg.getImageData(0, 0, mask.width, mask.height) };
  const level = await segment({ points: [mine.p], labels: [1], level: near ? (lastClick.level + 1) % 3 : null }, subtract);
  lastClick = level === undefined ? null : { ...mine, level };
}
async function segment(body, subtract = false) {
  lastClick = null;
  $('#aiState').textContent = 'Selecting…';
  try {
    const v = S.photo.version, r = await api('segment', { json: { version: v, ...body }, raw: true }), bmp = await createImageBitmap(await r.blob());
    if (!S.photo || v !== S.photo.version) return;
    stamp(bmp, subtract ? 'destination-out' : 'source-over');
    return +r.headers.get('X-Level');
  } finally { selectionChanged(); }
}
function stamp(bmp, op) {          // grey picture -> orange overlay
  const c = new OffscreenCanvas(mask.width, mask.height), g = c.getContext('2d'); g.drawImage(bmp, 0, 0, mask.width, mask.height);
  const d = g.getImageData(0, 0, mask.width, mask.height), a = d.data;
  for (let i = 0; i < a.length; i += 4) { a[i + 3] = a[i]; [a[i], a[i + 1], a[i + 2]] = TINT; }
  g.putImageData(d, 0, 0); mg.globalCompositeOperation = op; mg.drawImage(c, 0, 0); mg.globalCompositeOperation = 'source-over';
}
const selectionChanged = () => S.tab === 'masks' ? storeMask() : refreshAI();
function maskBlob(invert) {
  const c = new OffscreenCanvas(mask.width, mask.height), g = c.getContext('2d'), d = mg.getImageData(0, 0, mask.width, mask.height), a = d.data;
  for (let i = 0; i < a.length; i += 4) { const v = invert ? 255 - a[i + 3] : a[i + 3]; a[i] = a[i + 1] = a[i + 2] = v; a[i + 3] = 255; }
  g.putImageData(d, 0, 0); return c.convertToBlob({ type: 'image/png' });
}
function stroke(a, b) {
  mg.globalCompositeOperation = S.tool === 'erase' ? 'destination-out' : 'source-over';
  mg.strokeStyle = `rgb(${TINT})`; mg.lineCap = 'round'; mg.lineWidth = S.brush / S.scale * mask.width / S.photo.width;
  mg.beginPath(); mg.moveTo(a[0] * mask.width, a[1] * mask.height); mg.lineTo(b[0] * mask.width, b[1] * mask.height + .01); mg.stroke(); mg.globalCompositeOperation = 'source-over';
}
let act = null;
const stage = $('#stage');
const pos = e => { const r = stage.getBoundingClientRect(); return [(e.clientX - r.left - S.x) / (S.photo.width * S.scale), (e.clientY - r.top - S.y) / (S.photo.height * S.scale)]; };
const AI_TABS = ['remove', 'replace', 'background'];
const picking = () => S.photo && (AI_TABS.includes(S.tab) ? !S.job && !S.results.length : S.tab === 'masks' && ['bitmap', 'colour'].includes(current()?.kind));
const toolNow = () => S.tab === 'masks' && current()?.kind === 'colour' ? 'pick' : S.tool;
stage.addEventListener('pointerdown', e => {
  if (!S.photo || e.target.closest('.toast')) return;
  stage.setPointerCapture(e.pointerId); const p = pos(e);
  if (e.target === $('#split')) act = { kind: 'split' };
  else if (e.target.classList.contains('handle')) act = { kind: 'handle', i: +e.target.dataset.i };
  else if (space || e.button === 1 || !picking()) act = { kind: 'pan', x: e.clientX - S.x, y: e.clientY - S.y };
  else if (toolNow() === 'pick') act = { kind: 'pick', at: p };
  else if (S.tool === 'object') act = { kind: 'object', from: p, to: p, sub: e.altKey };
  else { act = { kind: 'paint', last: p }; lastClick = null; if (S.tab === 'masks') showOverlay(true); stroke(p, p); }
});
stage.addEventListener('pointermove', e => {
  if (!S.photo) return;
  const r = stage.getBoundingClientRect(), cur = $('#cursor'), brush = picking() && !['object', 'pick'].includes(toolNow()) && !space;
  cur.hidden = !brush; stage.style.cursor = brush ? 'none' : picking() && !space ? 'crosshair' : 'grab';
  if (brush) Object.assign(cur.style, { left: e.clientX - r.left + 'px', top: e.clientY - r.top + 'px', width: S.brush + 'px', height: S.brush + 'px' });
  if (!act) return;
  const p = pos(e);
  if (act.kind === 'split') { S.split = Math.max(0, Math.min(1, p[0])); setCompare(true); }
  else if (act.kind === 'handle') moveHandle(act.i, p);
  else if (act.kind === 'pick') act.at = p;
  else if (act.kind === 'pan') { S.x = e.clientX - act.x; S.y = e.clientY - act.y; S.zoom = 'free'; place(); }
  else if (act.kind === 'paint') { stroke(act.last, p); act.last = p; }
  else { act.to = p; const b = $('#boxsel'), [a, c] = [act.from, p]; b.hidden = !isBox(); Object.assign(b.style, { left: Math.min(a[0], c[0]) * 100 + '%', top: Math.min(a[1], c[1]) * 100 + '%', width: Math.abs(a[0] - c[0]) * 100 + '%', height: Math.abs(a[1] - c[1]) * 100 + '%' }); }
});
const isBox = () => Math.hypot((act.from[0] - act.to[0]) * S.photo.width, (act.from[1] - act.to[1]) * S.photo.height) * S.scale > 8;
stage.addEventListener('pointerup', guard(async () => {
  const a = act; if (!a) return; const box = a.kind === 'object' && isBox(); act = null; $('#boxsel').hidden = true;
  if (a.kind === 'paint') selectionChanged();
  if (a.kind === 'handle') { commit('Move mask'); refreshOverlay(); }
  if (a.kind === 'pick') { const p = a.at; if (p.every(v => v >= 0 && v <= 1)) { const m = current(); m.color = (await api('pick', { json: { version: S.photo.version, x: p[0], y: p[1] } })).color; showOverlay(true); refreshOverlay(); render(); commit('Pick colour'); } }
  if (a.kind !== 'object') return;
  const cl = v => Math.max(0, Math.min(1, v)), [f, t] = [a.from.map(cl), a.to.map(cl)];
  if (box) await segment({ box: [Math.min(f[0], t[0]), Math.min(f[1], t[1]), Math.max(f[0], t[0]), Math.max(f[1], t[1])] }, a.sub);
  else if (a.from.every(v => v >= 0 && v <= 1)) await click(f, a.sub);
}));
stage.addEventListener('pointercancel', () => { act = null; $('#boxsel').hidden = true; });
stage.addEventListener('pointerleave', () => $('#cursor').hidden = true);
$('#clearMask').onclick = () => { mg.clearRect(0, 0, mask.width, mask.height); lastClick = null; selectionChanged(); };
$('#invertMask').onclick = () => { if (!S.photo) return; const d = mg.getImageData(0, 0, mask.width, mask.height), a = d.data; for (let i = 0; i < a.length; i += 4) { a[i + 3] = 255 - a[i + 3]; [a[i], a[i + 1], a[i + 2]] = TINT; } mg.putImageData(d, 0, 0); selectionChanged(); };
$('#subject').onclick = guard(async () => { if (!S.photo) return; mg.clearRect(0, 0, mask.width, mask.height); await segment({ subject: true }); if (S.tab === 'masks' && current()) current().auto = 'subject'; });

// ------------------------------------------------------------------ masks (local adjustments)
S.mask = null; S.overlay = true;
const LOCAL = [['exposure', 'Exposure', -4, 4, .05], ['contrast', 'Contrast'], ['highlights', 'Highlights'], ['shadows', 'Shadows'], ['whites', 'Whites'], ['blacks', 'Blacks'],
  ['temp', 'Temperature', -100, 100, 1, 'linear-gradient(90deg,#4a7fd6,#777,#e0a63a)'], ['tint', 'Tint', -100, 100, 1, 'linear-gradient(90deg,#4fae4f,#777,#d152a8)'], ['vibrance', 'Vibrance'], ['saturation', 'Saturation'],
  ['texture', 'Texture'], ['clarity', 'Clarity'], ['dehaze', 'Dehaze'], ['sharpen', 'Sharpening', 0], ['denoise', 'Noise reduction', 0]];
const local = { prefix: 'm-', inputs: {}, store: () => current().params, moved: () => showOverlay(false), name: 'Mask ' };
const MASKS = {
  subject: { kind: 'bitmap', name: 'Subject' }, object: { kind: 'bitmap', name: 'Object' }, brush: { kind: 'bitmap', name: 'Brush' },
  linear: { kind: 'linear', name: 'Linear gradient', x0: .5, y0: .02, x1: .5, y1: .5, hint: 'Full strength at the first dot, fading to nothing at the second. Drag the dots.' },
  radial: { kind: 'radial', name: 'Radial gradient', cx: .5, cy: .5, rx: .25, ry: .3, feather: .5, hint: 'Drag the middle dot to move it and the outer dots to resize it.', shape: [['feather', 'Feather', 1]] },
  luminance: { kind: 'luminance', name: 'Brightness range', lo: .65, hi: 1, hint: 'Selects by brightness, for example only the bright sky.', shape: [['lo', 'From', 0], ['hi', 'To', 0]] },
  colour: { kind: 'colour', name: 'Colour range', color: null, range: .4, hint: 'Click a colour in the photo to select everything like it.', shape: [['range', 'Range', 2]] },
};
const list = () => S.params.masks || [];
const current = () => list().find(m => m.id === S.mask);
const typeOf = m => m.kind === 'bitmap' ? MASKS.object : MASKS[m.kind];
function showOverlay(on) { S.overlay = on; $('#overlay').checked = on; if (S.tab === 'masks') { mask.hidden = !on; $('#handles').hidden = false; } }
$('#overlay').onchange = e => showOverlay(e.target.checked);

$('#addMask').onclick = guard(async e => {
  const b = e.target.closest('button'); if (!b) return;
  if (!S.photo) return toast('Open a photo first.');
  const { hint, shape, ...m } = clone(MASKS[b.dataset.add]), n = list().filter(x => x.name.startsWith(m.name)).length;
  Object.assign(m, { id: crypto.randomUUID(), params: {}, name: n ? `${m.name} ${n + 1}` : m.name });
  S.params.masks = [...list(), m]; S.mask = m.id; S.overlay = true; mg.clearRect(0, 0, mask.width, mask.height); lastClick = null;
  if (m.kind === 'bitmap') setTool(b.dataset.add === 'brush' ? 'brush' : 'object');
  syncMasks(); commit('Add mask');
  if (b.dataset.add === 'subject') await segment({ subject: true }).then(() => m.auto = 'subject');
});
let drawn = null;               // which stored picture the canvas shows
function syncMasks() {
  if (S.tab !== 'masks') { $('#handles').replaceChildren(); return; }
  if (!current()) S.mask = list().at(-1)?.id || null;
  const m = current();
  $('#maskList').replaceChildren(...list().map(x => {
    const name = el('button', { textContent: x.name, onclick: () => { S.mask = x.id; S.overlay = true; drawn = null; syncMasks(); } });
    const flip = (label, key) => { const b = el('button', { textContent: label, onclick: () => { x[key] = !x[key]; syncMasks(); render(); commit(label + ' mask'); } }); b.setAttribute('aria-pressed', !!x[key]); b.setAttribute('aria-label', `${label} ${x.name}`); return b; };
    const del = el('button', { textContent: '×', title: 'Delete mask', onclick: () => { S.params.masks = list().filter(y => y !== x); if (!S.params.masks.length) delete S.params.masks; drawn = null; syncMasks(); render(); commit('Delete mask'); } }); del.setAttribute('aria-label', 'Delete ' + x.name);
    return el('div', { className: `maskrow${x === m ? ' on' : ''}${x.off ? ' off' : ''}` }, name, flip('Invert', 'invert'), flip('Hide', 'off'), del);
  }));
  $('#maskEdit').hidden = !m; showOverlay(S.overlay && !!m);
  if (!m) { mg.clearRect(0, 0, mask.width, mask.height); $('#handles').replaceChildren(); drawn = null; return; }
  const t = typeOf(m);
  $('#maskTools').hidden = m.kind !== 'bitmap'; $('#maskHint').textContent = m.kind === 'bitmap' ? '' : t.hint;
  $('#maskShape').replaceChildren(...(t.shape || []).map(([k, label, min]) => {
    const id = 'shape-' + k, o = el('output', { textContent: Math.round(m[k] * 100) }), i = el('input', { id, type: 'range', min, max: 100, value: m[k] * 100 });
    i.oninput = () => { m[k] = i.value / 100; o.textContent = i.value; showOverlay(true); refreshOverlay(); render(true); }; i.onchange = () => commit('Mask shape');
    return el('div', { className: 'slider' }, el('label', { htmlFor: id, textContent: label }), o, i);
  }));
  for (const k in local.inputs) { const { input, show } = local.inputs[k]; input.value = m.params[k] || 0; show(); }
  placeHandles(); refreshOverlay(); refreshAI();
}
let overlayBusy = false, overlayAgain = false;
const refreshOverlay = guard(async () => {
  const m = current(); if (!m || S.tab !== 'masks') return;
  const key = m.kind === 'bitmap' ? m.id + m.bitmap : null;
  if (m.kind === 'bitmap' && drawn === key) return;
  if (overlayBusy) { overlayAgain = true; return; }
  overlayBusy = true;
  try {
    if (m.kind === 'bitmap' && !m.bitmap) { mg.clearRect(0, 0, mask.width, mask.height); drawn = key; }
    else {
      const send = m.kind === 'bitmap' ? { ...m, invert: false } : m;      // painting works on the plain shape
      const bmp = await createImageBitmap(await api('mask/preview', { json: { version: S.photo.version, mask: send } }));
      if (S.tab === 'masks' && current()?.id === m.id && !(act && act.kind === 'paint')) { mg.clearRect(0, 0, mask.width, mask.height); stamp(bmp, 'source-over'); drawn = key; }
    }
  } finally { overlayBusy = false; if (overlayAgain) { overlayAgain = false; refreshOverlay(); } }
});
let storing = 0;
const storeMask = guard(async () => {
  const m = current(); if (!m || m.kind !== 'bitmap') return;
  delete m.auto; refreshAI(); $('#aiState').textContent = '';
  const turn = ++storing, fd = new FormData(); fd.append('mask', await maskBlob(false), 'mask.png');
  const { bitmap } = await api('mask', { method: 'POST', body: fd });
  const now = list().find(x => x.id === m.id); if (turn !== storing || !now) return;      // a newer stroke won
  now.bitmap = bitmap; drawn = now.id + bitmap; showOverlay(true); render(); commit('Paint mask');
});
const HANDLES = { linear: m => [[m.x0, m.y0], [m.x1, m.y1]], radial: m => [[m.cx, m.cy], [m.cx + m.rx, m.cy], [m.cx, m.cy + m.ry]] };
function placeHandles() {
  const m = current(), pts = m && HANDLES[m.kind] ? HANDLES[m.kind](m) : [];
  if ($('#handles').children.length !== pts.length) $('#handles').replaceChildren(...pts.map((_, i) => { const h = el('div', { className: 'handle' }); h.dataset.i = i; return h; }));
  pts.forEach(([x, y], i) => Object.assign($('#handles').children[i].style, { left: x * 100 + '%', top: y * 100 + '%' }));
}
function moveHandle(i, [x, y]) {
  const m = current(); if (!m) return;
  if (m.kind === 'linear') Object.assign(m, i ? { x1: x, y1: y } : { x0: x, y0: y });
  else if (i === 0) Object.assign(m, { cx: x, cy: y }); else if (i === 1) m.rx = Math.max(.01, Math.abs(x - m.cx)); else m.ry = Math.max(.01, Math.abs(y - m.cy));
  placeHandles(); refreshOverlay(); render(true);
}

// ------------------------------------------------------------------ AI tools
const KINDS = {
  remove: { intro: 'Select what should go. The gap is rebuilt from the scene around it. For the cleanest result, brush over its shadow and reflection too.', run: 'Remove selection', label: 'What is behind it? (optional)', ph: 'Helps in busy scenes, for example: an empty pink tablecloth', ideas: [] },
  replace: { intro: 'Select an object and swap it for something else, lit and placed to suit the scene.', run: 'Replace selection', label: 'What should be there instead?', ph: 'Leave empty for a different version of the same object', ideas: ['a potted plant', 'a sleeping cat', 'a stack of books', 'a vintage lamp'] },
  background: { intro: 'Select what to keep. Everything else becomes a new background.', run: 'Create background', label: 'Describe the new background', ph: 'For example: a quiet beach at sunset', ideas: ['soft grey studio backdrop', 'quiet beach at sunset', 'misty pine forest', 'city street at night with blurred lights', 'bright minimalist living room'] },
};
const HINTS = { object: 'Click an object. Click it again to grow from a part to the whole thing, or drag a box around it. Alt+click takes away.', brush: 'Paint over the area. Press [ or ] to change the size.', erase: 'Paint to take away from the selection.' };
let ai = {};
function setTab(tab) {
  if (S.job) return toast('Wait for the current edit to finish, or cancel it.');
  const from = S.tab; dropResults(); S.tab = tab;
  $$('.tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === tab));
  $('#adjust').hidden = tab !== 'adjust'; $('#masks').hidden = tab !== 'masks'; $('#ai').hidden = !KINDS[tab]; mask.hidden = tab === 'adjust';
  if (tab === 'masks' || from === 'masks') { mg.clearRect(0, 0, mask.width, mask.height); lastClick = drawn = null; }
  $(tab === 'masks' ? '#maskTools' : '#ai').insertBefore($('#pick'), tab === 'masks' ? null : $('#promptRow')); $('#invertMask').hidden = tab === 'masks';
  syncMasks();
  const k = KINDS[tab]; if (!k) return;
  $('#aiIntro').textContent = k.intro; $('#promptRow').hidden = !k.label; $('#prompt').value = '';
  if (k.label) { $('#promptLabel').textContent = k.label; $('#prompt').placeholder = k.ph; $('#ideas').replaceChildren(...k.ideas.map(t => el('button', { textContent: t, onclick: () => { $('#prompt').value = t; refreshAI(); } }))); }
  refreshAI();
}
function refreshAI() {
  $('#toolHint').textContent = HINTS[S.tool]; $('#brushRow').hidden = S.tool === 'object';
  const k = KINDS[S.tab]; if (!k) return;
  const sel = S.photo && hasMask(), gen = ai.generate || 'waiting', needText = S.tab === 'background' && !$('#prompt').value.trim();
  $('#run').textContent = S.job ? 'Cancel' : S.results.length ? 'Make different versions' : k.run;
  $('#run').disabled = !S.job && (!sel || needText || gen !== 'ready');
  $('#aiState').textContent = S.job ? 'Working…' : gen.startsWith('error') ? 'AI generation is off. ' + gen.slice(7) : gen !== 'ready' ? 'The image model is loading. This takes about a minute after start.' : !S.photo ? 'Open a photo first.' : !sel ? 'Nothing selected yet.' : needText ? 'Describe the background to continue.' : '';
  $('#resultActions').hidden = !S.results.length || !!S.job;
}
function dropResults() { S.results = []; if (S.preview) { S.preview = null; render(); } $('#results').replaceChildren(); mask.hidden = S.tab === 'adjust' || (S.tab === 'masks' && !S.overlay); refreshAI(); }
function showResult(v) { S.preview = v; mask.hidden = true; $$('#results button').forEach(b => b.classList.toggle('on', b.dataset.v === v)); render(); }
let seed = Math.random() * 1e6 | 0;
$('#run').onclick = guard(async () => {
  if (S.job) { await api(`job/${S.job}/cancel`, { method: 'POST' }); $('#aiState').textContent = 'Cancelling…'; return; }
  dropResults();
  const fd = new FormData(); fd.append('version_id', S.photo.version); fd.append('mask', await maskBlob(S.tab === 'background'), 'mask.png');
  fd.append('prompt', $('#prompt').value); fd.append('variants', S.variants); fd.append('seed', seed += 10);
  const photo = S.photo, { job } = await api('ai/' + S.tab, { method: 'POST', body: fd });
  S.job = job; $('#progress').hidden = false; $('#progress i').style.width = '3%'; refreshAI();
  try {
    for (;;) {
      await new Promise(r => setTimeout(r, 350));
      const j = await api('job/' + job); if (S.photo !== photo) return;
      $('#progress i').style.width = Math.max(3, j.progress * 100) + '%';
      for (const r of j.results.slice(S.results.length)) {
        S.results.push(r); const img = el('img', { alt: 'Version ' + S.results.length }), b = el('button', { onclick: () => showResult(r.version) }, img); b.dataset.v = r.version; $('#results').append(b);
        api('render', { json: { version: r.version, params: S.params, size: 300 } }).then(x => img.src = URL.createObjectURL(x));
        if (S.results.length === 1) showResult(r.version);
      }
      if (j.status === 'error') throw new Error(j.error);
      if (j.status === 'done' || j.status === 'cancelled') break;
    }
  } finally { S.job = null; $('#progress').hidden = true; refreshAI(); }
});
$('#keep').onclick = () => {
  if (!S.preview || S.job) return;
  S.photo.version = S.preview; S.preview = null; S.results = []; $('#results').replaceChildren(); mg.clearRect(0, 0, mask.width, mask.height); mask.hidden = false;
  commit({ remove: 'Remove', replace: 'Replace', background: 'Background' }[S.tab]); thumbs(); refreshAI();
};
$('#discard').onclick = dropResults;
$('#prompt').oninput = refreshAI;
$('#pick .seg').onclick = e => { const b = e.target.closest('button'); if (!b) return; setTool(b.dataset.tool); };
function setTool(t) { S.tool = t; $$('#pick .seg button').forEach(n => n.setAttribute('aria-pressed', n.dataset.tool === t)); refreshAI(); }
$('#variants').onclick = e => { const b = e.target.closest('button'); if (!b) return; S.variants = +b.dataset.n; $$('#variants button').forEach(n => n.setAttribute('aria-pressed', n === b)); };
const setBrush = v => { S.brush = Math.max(4, Math.min(200, v)); $('#brush').value = S.brush; $('#brushOut').textContent = S.brush; };
$('#brush').oninput = e => setBrush(+e.target.value);
$$('.tabs button').forEach(b => b.onclick = () => setTab(b.dataset.tab));

// ------------------------------------------------------------------ presets
function scaled(p, k) {
  const out = {};
  for (const [n, v] of Object.entries(p)) out[n] = n === 'masks' ? v.map(m => ({ ...m, params: scaled(m.params, k) })) : n === 'bw' || n.endsWith('_hue') ? v : n.startsWith('curve') ? v.map(([x, y]) => [x, Math.max(0, Math.min(255, x + (y - x) * k))]) : Math.round(v * k * 100) / 100;
  return k ? out : {};
}
// A look brings its own masks. They replace the previous look's masks and leave yours alone.
function withMasks({ masks = [], ...p }) {
  const all = [...list().filter(m => !m.look), ...clone(masks)];
  return all.length ? { ...p, masks: all } : p;
}
const applyLook = guard(async (params, id = null, name = 'look') => {
  if (!S.photo) return toast('Open a photo first, then apply a look.');
  params = clone(params);
  if (params.masks) params.masks = params.masks.map(m => ({ ...m, id: crypto.randomUUID(), look: true }));
  const preset = S.preset = { id, params }, v = S.photo.version;
  $('#amount').value = 100; $('#amountOut').textContent = 100;
  S.params = withMasks(params); syncSliders(); render(); markPreset(); syncMasks();
  const wants = (params.masks || []).filter(m => m.auto === 'subject');
  if (wants.length) {                                      // find this photo's own subject
    try { const { bitmap } = await api('subject', { json: { version: v } }); wants.forEach(m => m.bitmap = bitmap); }
    catch (e) { toast('The subject mask was skipped: ' + e.message); }
    if (S.preset !== preset || S.photo.version !== v) return;
    S.params = withMasks(scaled(params, $('#amount').value / 100)); render(); syncMasks();
  }
  commit(name);
});
$('#amount').oninput = e => { $('#amountOut').textContent = e.target.value; S.params = withMasks(scaled(S.preset.params, e.target.value / 100)); syncSliders(); render(true); };
$('#amount').onchange = () => { syncMasks(); commit('Amount'); };
function markPreset() { $('#amountRow').hidden = !S.preset; $$('.preset').forEach(n => n.classList.toggle('on', !!S.preset && n.dataset.id === S.preset.id)); }
async function loadPresets() {
  S.presets = await api('presets');
  $('#presets').replaceChildren(...S.presets.map(p => {
    const card = el('div', { className: 'preset' }, el('button', { title: p.name, onclick: () => applyLook(p.params, p.id, p.name) }, el('div', { className: 'ph' }), el('span', { textContent: p.name })));
    card.dataset.id = p.id;
    if (!p.builtin) { const d = el('button', { className: 'del', textContent: '×', title: 'Delete ' + p.name, onclick: guard(async () => { if (!confirm(`Delete “${p.name}”?`)) return; await api('presets/' + p.id, { method: 'DELETE' }); await loadPresets(); }) }); d.setAttribute('aria-label', 'Delete ' + p.name); card.append(d); }
    return card;
  }));
  thumbs(); markPreset();
}
function thumbs() {
  if (!S.photo) return;
  $$('.preset').forEach(n => { const b = n.firstElementChild, img = el('img', { alt: '', loading: 'lazy', src: `/api/thumb/${S.photo.version}/${n.dataset.id}` }); b.firstElementChild.replaceWith(img); });
}
let naming;
function saveLook(params, name = '') { naming = params; $('#lookName').value = name; $('#nameDialog').showModal(); $('#lookName').select(); }
$('#nameForm').onsubmit = e => { e.preventDefault(); guard(async () => { await api('presets', { json: { name: $('#lookName').value, params: naming } }); $('#nameDialog').close(); await loadPresets(); toast('Look saved.'); })(); };
$('#savePreset').onclick = () => { saveLook(look()); const left = list().filter(m => !travels(m) && Object.keys(m.params).length).length; if (left) toast(`${left} painted or clicked mask${left > 1 ? 's were' : ' was'} left out: ${left > 1 ? 'they only fit' : 'it only fits'} this photo.`); };
$('#importPreset').onclick = () => choose('.xmp', guard(async f => { const fd = new FormData(); fd.append('file', f); const p = await api('presets/import', { method: 'POST', body: fd }); await loadPresets(); toast(`Imported “${p.name}”.`); }));

// ------------------------------------------------------------------ recognise
const slots = { reference: null, before: null };
function setSlot(slot, src) {
  slots[slot] = src; const d = $(`.drop[data-slot=${slot}]`), url = typeof src === 'string' ? '/api/sample?thumb=true&name=' + encodeURIComponent(src) : src && URL.createObjectURL(src);
  d.classList.toggle('full', !!src); d.style.backgroundImage = src ? `url("${url}")` : ''; $('#recRun').disabled = !slots.reference;
}
$$('.drop').forEach(d => {
  d.onclick = () => choose(IMAGES, f => setSlot(d.dataset.slot, f));
  d.ondragover = e => { e.preventDefault(); d.classList.add('over'); }; d.ondragleave = () => d.classList.remove('over');
  d.ondrop = e => { e.preventDefault(); e.stopPropagation(); d.classList.remove('over'); if (e.dataTransfer.files[0]) setSlot(d.dataset.slot, e.dataTransfer.files[0]); };
});
$('#recognise').onclick = () => $('#recDialog').showModal();
const NAMES = {}; GROUPS.forEach(([, i]) => Array.isArray(i) && i.forEach(([k, l]) => NAMES[k] = l)); for (const b of BANDS) for (const [k, l] of [['hue', 'hue'], ['sat', 'saturation'], ['lum', 'brightness']]) NAMES[`${k}_${b}`] = b[0].toUpperCase() + b.slice(1) + ' ' + l;
Object.assign(NAMES, { bw: 'Black and white', curve: 'Curve', curve_r: 'Red curve', curve_g: 'Green curve', curve_b: 'Blue curve' });
const describe = p => Object.entries(p).filter(([k]) => !k.endsWith('_hue') && k !== 'masks').map(([k, v]) => k === 'bw' || k.startsWith('curve') ? NAMES[k] : `${NAMES[k]} ${v > 0 ? '+' : ''}${Math.round(v * 100) / 100}`).join(', ');
const CURVE_INK = { curve: '#ddd', curve_r: '#ff6b5e', curve_g: '#5fd07a', curve_b: '#6aa5ff' };
function drawCurves(p) {
  const keys = Object.keys(CURVE_INK).filter(k => p[k]); if (!keys.length) return [];
  const line = (pts, ink, w) => `<polyline points="${pts.map(([x, y]) => `${x},${255 - y}`).join(' ')}" fill="none" stroke="${ink}" stroke-width="${w}"/>`;
  const box = el('div', { className: 'curves' }); box.innerHTML = `<svg viewBox="0 0 255 255" role="img" aria-label="Curves">${line([[0, 0], [255, 255]], '#444', 2)}${keys.map(k => line(p[k].map(q => q.map(Number)), CURVE_INK[k], 4)).join('')}</svg>`;
  box.append(el('span', { textContent: keys.map(k => NAMES[k]).join(', ') })); return [box];
}
const drawMasks = p => (p.masks || []).map(m => el('p', { className: 'found' }, el('b', { textContent: m.name }), ' ' + describe(m.params)));
const recognise = guard(async current => {
  const out = $('#recOut'), fd = new FormData(); out.textContent = !current && slots.before ? 'Working out sliders, curves and masks. This takes about 20 seconds…' : 'Reading the look…';
  if (current) fd.append('current', S.photo.version);
  else for (const k in slots) if (slots[k]) fd.append(typeof slots[k] === 'string' ? k + '_sample' : k, slots[k]);
  let r; try { r = await api('recognise', { method: 'POST', body: fd }); } catch (e) { out.textContent = e.message; return; }
  const top = r.matches[0], pct = n => Math.round(n * 100) + '%';
  const title = r.how === 'metadata' ? !Object.keys(r.params).length ? 'This photo has no preset on it' : `Exact settings found${r.name ? ': ' + r.name : ''}` : r.how === 'pair' ? (r.changed ? `Settings solved, ${pct(r.fit)} of the change explained` : 'These two photos look the same') : !top.id ? 'No clear preset on this photo' : top.score > .6 ? `This looks like ${top.name}` : `Closest guess: ${top.name}`;
  const note = { metadata: (Object.keys(r.params).length ? 'Lightroom left the original settings inside this file.' : 'Lightroom recorded its settings inside this file, and every slider is at zero.') + (r.skipped?.length ? ` It also used settings I can’t copy: ${r.skipped.join(', ')}.` : ''), pair: 'Worked out from the difference between your two photos.', estimate: 'Judged from this photo alone, so treat it as an estimate. Add the original for precise values.' }[r.how];
  out.replaceChildren(el('h3', { textContent: title }), el('p', { textContent: note }),
    ...r.matches.slice(0, 4).filter(m => m.score > .01).map(m => { const bar = el('i'); bar.style.setProperty('--w', pct(m.score)); const p = S.presets.find(x => x.id === m.id);
      return el('div', { className: 'match' }, el('span', { textContent: m.name }), bar, el('output', { textContent: pct(m.score) }), p ? el('button', { className: 'btn quiet', textContent: 'Apply', onclick: () => { applyLook(p.params, p.id, p.name); if (S.photo) $('#recDialog').close(); } }) : el('span')); }),
    ...(r.params.masks ? [el('h4', { textContent: `Masks found: ${r.params.masks.length}` }), ...drawMasks(r.params)] : []), ...drawCurves(r.params),
    el('p', { className: 'settings', textContent: Object.keys(r.params).length ? 'Settings: ' + describe(r.params) : 'No measurable adjustments.' }));
  if (Object.keys(r.params).length) out.append(el('div', { className: 'row' },
    el('button', { className: 'btn primary', textContent: 'Apply these settings', onclick: () => { applyLook(r.params, null, 'recognised look'); if (S.photo) $('#recDialog').close(); } }),
    el('button', { className: 'btn quiet', textContent: 'Save as look', onclick: () => saveLook(r.params, r.name || '') }),
    el('button', { className: 'btn quiet', textContent: 'Get .xmp for Lightroom', onclick: guard(async () => { if (r.params.masks) toast('Lightroom gets the sliders and curves. The masks stay in this editor.'); download(await api('presets/xmp', { json: { name: r.name || 'Recognised look', params: r.params } }), (r.name || 'Recognised look') + '.xmp'); }) })));
});
$('#recRun').onclick = () => recognise(false); $('#recCurrent').onclick = () => recognise(true);

// ------------------------------------------------------------------ export, keys, start
$('#export').onclick = () => $('#exportDialog').showModal();
$('#exRun').onclick = guard(async () => {
  const b = $('#exRun'), format = $('#exFormat').value; b.disabled = true; b.textContent = 'Saving…';
  try { download(await api('export', { json: { version: S.photo.version, params: S.params, format, size: +$('#exSize').value, quality: +$('#exQuality').value || 92 } }), `${S.photo.name.split('/').pop().replace(/\.[^.]+$/, '')}-edited.${format === 'jpeg' ? 'jpg' : format}`); $('#exportDialog').close(); toast('Photo saved to your downloads.'); }
  finally { b.disabled = false; b.textContent = 'Save photo'; }
});
$('#open').onclick = () => choose(IMAGES, openFile);
$('#undo').onclick = () => travel(-1); $('#redo').onclick = () => travel(1);
$('#reset').onclick = () => { S.params = withMasks({}); S.preset = null; syncSliders(); markPreset(); render(); commit('Reset'); };
addEventListener('dragover', e => { e.preventDefault(); if (!$('dialog[open]')) stage.classList.add('over'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) stage.classList.remove('over'); });
addEventListener('drop', e => { e.preventDefault(); stage.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f && !$('dialog[open]')) openFile(f); });
addEventListener('keydown', e => {
  if (e.target.matches('textarea,select,input:not([type=range]):not([type=checkbox])') || $('dialog[open]')) return;
  const k = e.key.toLowerCase();
  if ((e.ctrlKey || e.metaKey) && k === 'z') { e.preventDefault(); travel(e.shiftKey ? 1 : -1); }
  else if ((e.ctrlKey || e.metaKey) && k === 'y') { e.preventDefault(); travel(1); }
  else if (k === '\\' && S.photo) setCompare(!S.compare);
  else if (k === '[') setBrush(S.brush - 8); else if (k === ']') setBrush(S.brush + 8);
  else if (k === ' ' && !e.target.closest('button,summary')) { space = true; e.preventDefault(); }
});
addEventListener('keyup', e => { if (e.key === ' ') space = false; });

const LABELS = { remove: 'Remove', replace: 'Replace', background: 'Background', looks: 'Recognise' };
async function start() {
  buildSliders(); $('#maskSliders').append(...LOCAL.map(i => slider(i, local))); syncSliders(); setTab('adjust');
  await loadPresets();
  $('#film').replaceChildren(...(await api('samples')).map(n => { const [dir] = n.split('/'), title = `${LABELS[dir] || 'Test'}: ${n.split('/').pop().replace(/\.\w+$/, '').replace(/[-_]/g, ' ')}`; const b = el('button', { title, onclick: () => openSample(n) }, el('img', { alt: title, loading: 'lazy', src: '/api/sample?thumb=true&name=' + encodeURIComponent(n) })); b.dataset.name = n; return b; }));
  const poll = async () => { try { const s = await api('status'); ai = s.ai; if (!S.job) refreshAI(); if (Object.values(ai).some(v => v === 'waiting' || v === 'loading')) setTimeout(poll, 2000); } catch { setTimeout(poll, 4000); } };
  poll();
}
guard(start)();
