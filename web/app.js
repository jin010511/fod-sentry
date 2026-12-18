/* FOD-SENTRY — 활주로 이물질 자동 판정
 * 브라우저 안에서만 동작한다(사진 업로드 없음). 모델은 YOLOv8n 파인튜닝 → ONNX.
 */
'use strict';

const SZ = 384;                       // 모델 입력 크기
const { CLASSES, ACTION, decode: coreDecode, severity: coreSeverity, decide: coreDecide,
        qualityFromStats } = globalThis.FOD;
const KOR = {
  metal_fastener: '금속 체결류',
  metal_object: '금속 부품·판재',
  tool: '공구류',
  plastic_debris: '플라스틱·생활류',
  natural: '자연물·도장편',
};
const COLOR = { metal_fastener: '#ff5c5c', metal_object: '#ff8a3d', tool: '#ffb020', plastic_debris: '#4fd1c5', natural: '#7f9bff' };

let session = null;
let modelMeta = null;
const items = [];   // {file, url, dets, quality, action, score, name}

const el = (id) => document.getElementById(id);
const drop = el('drop'), fileInput = el('file'), results = el('results');
const statusEl = el('status'), thr = el('thr'), thrOut = el('thrOut');

/* ---------- 모델 ---------- */
async function initModel() {
  try {
    ort.env.wasm.numThreads = 1;           // iOS Safari 안정성
    ort.env.wasm.simd = true;
    session = await ort.InferenceSession.create('model.onnx', {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    setStatus('ok', `모델 준비 완료 (입력 ${SZ}×${SZ}, 클래스 5종)`);
    const names = session.outputNames;
    console.info('model outputs', names, session.inputNames);
    await loadMeta();
  } catch (e) {
    console.error(e);
    setStatus('err', '모델을 불러오지 못했습니다: ' + e.message);
  }
}

async function loadMeta() {
  try {
    const res = await fetch('metrics.json', { cache: 'no-store' });
    if (res.ok) {
      modelMeta = await res.json();
      renderAbout();
      if (modelMeta.model) el('footModel').textContent = '모델: ' + modelMeta.model;
    }
  } catch (e) { /* metrics.json 없으면 기본 문구 유지 */ }
}

function setStatus(kind, text) {
  statusEl.className = 'status ' + kind;
  statusEl.innerHTML = `<span class="dot"></span>${text}`;
}

/* ---------- 전처리 / 추론 ---------- */
function loadImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('이미지를 읽을 수 없습니다'));
    img.src = URL.createObjectURL(file);
  });
}

function letterbox(img) {
  const scale = Math.min(SZ / img.width, SZ / img.height);
  const w = Math.round(img.width * scale), h = Math.round(img.height * scale);
  const dx = Math.round((SZ - w) / 2), dy = Math.round((SZ - h) / 2);
  const canvas = document.createElement('canvas');
  canvas.width = SZ; canvas.height = SZ;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  ctx.fillStyle = '#727272';                       // ultralytics 기본 letterbox pad 값
  ctx.fillRect(0, 0, SZ, SZ);
  ctx.drawImage(img, dx, dy, w, h);
  const data = ctx.getImageData(0, 0, SZ, SZ);
  const chw = new Float32Array(3 * SZ * SZ);
  for (let i = 0, p = 0; i < data.data.length; i += 4, p++) {
    chw[p] = data.data[i] / 255;
    chw[SZ * SZ + p] = data.data[i + 1] / 255;
    chw[2 * SZ * SZ + p] = data.data[i + 2] / 255;
  }
  return { tensor: new ort.Tensor('float32', chw, [1, 3, SZ, SZ]), scale, dx, dy, w, h };
}

const decode = (tensor, confThr) => coreDecode(tensor.dims, tensor.data, confThr);

/* ---------- 촬영 품질 게이트 ---------- */
function qualityGate(img) {
  const S = 160;
  const scale = Math.min(S / img.width, S / img.height);
  const w = Math.max(1, Math.round(img.width * scale)), h = Math.max(1, Math.round(img.height * scale));
  const c = document.createElement('canvas');
  c.width = w; c.height = h;
  const ctx = c.getContext('2d', { willReadFrequently: true });
  ctx.drawImage(img, 0, 0, w, h);
  const px = ctx.getImageData(0, 0, w, h).data;
  const g = new Float32Array(w * h);
  let sum = 0;
  for (let i = 0, p = 0; i < px.length; i += 4, p++) {
    const v = 0.299 * px[i] + 0.587 * px[i + 1] + 0.114 * px[i + 2];
    g[p] = v; sum += v;
  }
  const mean = sum / g.length;
  let varSum = 0;
  for (let p = 0; p < g.length; p++) varSum += (g[p] - mean) ** 2;
  const std = Math.sqrt(varSum / g.length);
  // 라플라시안 분산 (흐림 지표)
  let lapSum = 0, lapSq = 0, cnt = 0;
  for (let y = 1; y < h - 1; y++) {
    for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      const v = 4 * g[i] - g[i - 1] - g[i + 1] - g[i - w] - g[i + w];
      lapSum += v; lapSq += v * v; cnt++;
    }
  }
  const lapVar = cnt ? lapSq / cnt - (lapSum / cnt) ** 2 : 0;
  const q = qualityFromStats(mean, lapVar);
  return { state: q.state, note: q.note, factor: q.factor,
           mean: +mean.toFixed(1), std: +std.toFixed(1), lapVar: +lapVar.toFixed(2) };
}

/* ---------- 판정 ---------- */
function severity(det, areaRatio, qFactor) {
  return coreSeverity(det.cls, areaRatio, det.conf, qFactor);
}

function decide(score) {
  return coreDecide(score);
}

/* ---------- 렌더 ---------- */
function renderCard(item) {
  const card = document.createElement('article');
  card.className = 'card';
  const head = document.createElement('div');
  head.className = 'card-head';
  const nm = document.createElement('span');
  nm.className = 'fname';
  nm.textContent = item.name;
  const badge = document.createElement('span');
  badge.className = 'badge ' + (item.dets.length ? item.action.key : 'clean');
  badge.textContent = item.dets.length ? item.action.label : '탐지 없음';
  head.append(nm, badge);

  const body = document.createElement('div');
  body.className = 'card-body';

  const thumb = document.createElement('div');
  thumb.className = 'thumb';
  const canvas = document.createElement('canvas');
  canvas.width = item.width;
  canvas.height = item.height;
  drawOverlay(canvas, item);
  thumb.append(canvas);

  const meta = document.createElement('div');
  meta.className = 'meta';

  const chips = document.createElement('div');
  chips.className = 'chips';
  const q = item.quality;
  const qc = document.createElement('span');
  qc.className = 'chip ' + (q.state === 'good' ? '' : q.state === 'dark' ? 'warn' : 'bad');
  qc.textContent = q.note;
  const qm = document.createElement('span');
  qm.className = 'chip';
  qm.textContent = `휘도 ${q.mean} · 선명도 ${q.lapVar}`;
  const qs = document.createElement('span');
  qs.className = 'chip';
  qs.textContent = `최고 위험점수 ${item.score.toFixed(2)}`;
  chips.append(qc, qm, qs);

  const list = document.createElement('ul');
  list.className = 'dets';
  if (!item.dets.length) {
    const li = document.createElement('li');
    li.className = 'empty';
    li.textContent = '이 사진에서는 FOD가 탐지되지 않았습니다. (임계값을 낮춰 확인할 수 있습니다)';
    list.append(li);
  } else {
    item.dets.slice(0, 8).forEach((d) => {
      const li = document.createElement('li');
      const sw = document.createElement('span');
      sw.className = 'swatch';
      sw.style.background = COLOR[d.cls];
      const nm2 = document.createElement('span');
      nm2.textContent = KOR[d.cls];
      const sc = document.createElement('span');
      sc.className = 'sc';
      sc.textContent = '위험 ' + d.score.toFixed(1);
      const cf = document.createElement('span');
      cf.className = 'conf';
      cf.textContent = (d.conf * 100).toFixed(0) + '%';
      li.append(sw, nm2, sc, cf);
      list.append(li);
    });
  }

  meta.append(chips, list);
  body.append(thumb, meta);
  card.append(head, body);
  return card;
}

function drawOverlay(canvas, item) {
  const ctx = canvas.getContext('2d');
  const img = item.img;
  canvas.width = img.width; canvas.height = img.height;
  ctx.drawImage(img, 0, 0);
  /* 모델 좌표(320 letterbox) → 원본 좌표 */
  const { scale, dx, dy } = item.box;
  item.dets.forEach((d) => {
    const x1 = (d.x1 - dx) / scale, y1 = (d.y1 - dy) / scale;
    const x2 = (d.x2 - dx) / scale, y2 = (d.y2 - dy) / scale;
    ctx.lineWidth = Math.max(2, Math.round(canvas.width / 300));
    ctx.strokeStyle = COLOR[d.cls];
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    const label = `${KOR[d.cls]} ${(d.conf * 100).toFixed(0)}%`;
    const fs = Math.max(11, Math.round(canvas.width / 40));
    ctx.font = `600 ${fs}px system-ui, sans-serif`;
    const tw = ctx.measureText(label).width + 8;
    ctx.fillStyle = COLOR[d.cls];
    ctx.fillRect(x1, Math.max(0, y1 - fs - 6), tw, fs + 6);
    ctx.fillStyle = '#06131a';
    ctx.fillText(label, x1 + 4, Math.max(fs, y1 - 5));
  });
}

function summarize() {
  const counts = { now: 0, send: 0, watch: 0 };
  items.forEach((it) => {
    if (it.dets.length) counts[it.action.key] += 1;
  });
  el('livebar').hidden = items.length === 0;
  el('cntNow').textContent = counts.now;
  el('cntSend').textContent = counts.send;
  el('cntWatch').textContent = counts.watch;
  el('cntImg').textContent = items.length;
  el('btnCsv').disabled = items.length === 0;
  el('btnClear').disabled = items.length === 0;
}

/* ---------- 처리 파이프라인 ---------- */
async function handleFiles(files) {
  const list = Array.from(files).filter((f) => f.type.startsWith('image/')).slice(0, 20);
  if (!list.length) return;
  if (!session) { setStatus('err', '모델이 준비되지 않았습니다. 잠시 후 다시 시도해 주세요.'); return; }
  setStatus('', `${list.length}장 처리 중…`);
  for (const file of list) {
    try {
      const img = await loadImage(file);
      const q = qualityGate(img);
      const lb = letterbox(img);
      const out = await session.run({ [session.inputNames[0]]: lb.tensor });
      const raw = out[session.outputNames[0]];
      const dets = decode(raw, parseFloat(thr.value));
      const area = (img.width * img.height);
      dets.forEach((d) => {
        const s = ((d.x2 - d.x1) * (d.y2 - d.y1)) / (SZ * SZ);
        d.score = severity(d, s, q.factor);
      });
      dets.sort((a, b) => b.score - a.score);
      const top = dets.length ? dets[0].score : 0;
      const item = {
        name: file.name, img, width: img.width, height: img.height,
        quality: q, dets, score: top, action: decide(top), box: lb,
      };
      items.push(item);
      results.prepend(renderCard(item));
      summarize();
    } catch (e) {
      console.error(e);
      setStatus('err', `${file.name}: ${e.message}`);
    }
  }
  setStatus('ok', `${items.length}장 판정 완료 · 모델 ${SZ}px · 임계값 ${thr.value}`);
  summarize();
}

/* ---------- CSV ---------- */
function toCsv() {
  const rows = [['file', 'action', 'top_score', 'quality', 'luminance', 'sharpness',
    'class', 'confidence', 'risk_score', 'x1', 'y1', 'x2', 'y2']];
  items.forEach((it) => {
    if (!it.dets.length) {
      rows.push([it.name, 'clean', '0', it.quality.state, it.quality.mean, it.quality.lapVar, '', '', '', '', '', '', '']);
      return;
    }
    it.dets.forEach((d) => {
      const { scale, dx, dy } = it.box;
      rows.push([
        it.name, it.action.label, it.score.toFixed(2), it.quality.state,
        it.quality.mean, it.quality.lapVar, d.cls, d.conf.toFixed(3), d.score,
        Math.round((d.x1 - dx) / scale), Math.round((d.y1 - dy) / scale),
        Math.round((d.x2 - dx) / scale), Math.round((d.y2 - dy) / scale),
      ]);
    });
  });
  const csv = '\ufeff' + rows.map((r) => r.map((v) => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\r\n');
  const blob = new Blob([csv], { type: 'text/csv;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `fod-workorder-${new Date().toISOString().slice(0, 10)}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ---------- 정보 창 ---------- */
function renderAbout() {
  if (!modelMeta) return;
  const rows = (modelMeta.classes || []).map(
    (c) => `<tr><td>${KOR[c.name] || c.name}</td><td>${c.ap50 ?? '-'}</td><td>${c.recall ?? '-'}</td></tr>`
  ).join('');
  el('aboutBody').innerHTML = `
    <p>${modelMeta.summary || ''}</p>
    <table><thead><tr><th>위험군</th><th>AP@0.5</th><th>재현율</th></tr></thead><tbody>${rows}</tbody></table>
    <ul>${(modelMeta.limitations || []).map((l) => `<li>${l}</li>`).join('')}</ul>
    <p class="empty">${modelMeta.provenance || ''}</p>`;
}

/* ---------- 이벤트 ---------- */
drop.addEventListener('click', () => fileInput.click());
drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') fileInput.click(); });
fileInput.addEventListener('change', (e) => handleFiles(e.target.files));
['dragenter', 'dragover'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave', 'drop'].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files));
thr.addEventListener('input', () => { thrOut.textContent = thr.value; });
el('btnCsv').addEventListener('click', toCsv);
el('btnSample').addEventListener('click', async () => {
  const names = ['sample-1.jpg', 'sample-2.jpg', 'sample-3.jpg'];
  const files = [];
  for (const n of names) {
    const r = await fetch('samples/' + n);
    const b = await r.blob();
    files.push(new File([b], n, { type: 'image/jpeg' }));
  }
  handleFiles(files);
});
el('btnClear').addEventListener('click', () => {
  items.length = 0; results.innerHTML = ''; summarize();
  setStatus('ok', `모델 준비 완료 (입력 ${SZ}×${SZ}, 클래스 5종)`);
});
el('btnAbout').addEventListener('click', () => { renderAbout(); el('about').showModal(); });

initModel();
