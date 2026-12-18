/* jsdom 기반 UI 배선 테스트: 실제 index.html + app.js 를 그대로 실행해
 * 모델 로드 → 파일 선택 → 추론 → 카드 렌더 → 요약 → CSV 활성화까지 확인한다.
 * 실행: node src/test_app.js  (jsdom 필요)
 */
const fs = require('fs');
const path = require('path');
const assert = require('assert');

const ROOT = path.join(__dirname, '..');
const JSDOM_PATH = process.env.JSDOM_PATH || '/workspace/tmp/apptest/node_modules/jsdom';
const { JSDOM } = require(JSDOM_PATH);

const html = fs.readFileSync(path.join(ROOT, 'web', 'index.html'), 'utf8')
  .replace(/<script src="https:\/\/cdn[^>]+><\/script>/, '')
  .replace(/<script src="app.js"><\/script>/, '');

const dom = new JSDOM(html, { url: 'http://localhost/', pretendToBeVisual: true, runScripts: 'outside-only' });
const { window } = dom;

/* ---- 최소 스텁: canvas / Image / URL / ort ---- */
const N = 12; // anchor 수 (384px 모델은 3024이지만 로직 검증에는 작은 값으로 충분)
const SZ = 384;
function fakeOutput() {
  const ch = 9;
  const data = new Float32Array(ch * N);
  // anchor 0: 중심 부근, tool(2) 0.9
  data[0] = SZ * 0.5; data[N] = SZ * 0.5; data[2 * N] = SZ * 0.3; data[3 * N] = SZ * 0.3;
  data[(4 + 2) * N + 0] = 0.9;
  return { dims: [1, ch, N], data };
}

function stubCtx() {
  return {
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '',
    fillRect() {}, strokeRect() {}, fillText() {}, drawImage() {}, save() {}, restore() {},
    measureText: (t) => ({ width: (t || '').length * 7 }),
    getImageData: (x, y, w, h) => ({
      data: new Uint8ClampedArray(w * h * 4).fill(140),
      width: w, height: h,
    }),
  };
}
window.HTMLCanvasElement.prototype.getContext = function () { return stubCtx(); };
window.URL.createObjectURL = () => 'blob:mock';
window.URL.revokeObjectURL = () => {};
window.fetch = async (u) => ({ ok: true, json: async () => ({ model: 'stub', classes: [], summary: '', limitations: [], provenance: '' }) });

window.ort = {
  env: { wasm: {} },
  Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
  InferenceSession: {
    create: async () => ({
      inputNames: ['images'], outputNames: ['output0'],
      run: async () => ({ output0: fakeOutput() }),
    }),
  },
};

/* Image 로더 스텁: 실제 파일 대신 320x300 이미지 */
const RealImage = window.Image;
window.Image = class {
  constructor() {
    this.width = 320; this.height = 300;
    setTimeout(() => this.onload && this.onload(), 0);
  }
  set src(v) { this._src = v; }
  get src() { return this._src; }
};

/* ---- 스크립트 주입 (index.html의 순서와 동일) ---- */
const run = (f) => window.eval(fs.readFileSync(path.join(ROOT, 'web', f), 'utf8'));
run('fod-core.js');
run('app.js');

(async () => {
  // 1) 모델 초기화 대기
  await new Promise((r) => setTimeout(r, 300));
  const status = window.document.getElementById('status').textContent;
  assert.ok(status.includes('모델 준비 완료'), 'model status: ' + status);
  console.log('ok   모델 초기화: ' + status);

  // 2) 파일 선택 이벤트 → 파이프라인 실행
  const fileInput = window.document.getElementById('file');
  const file = new window.File([new Uint8Array([0xff, 0xd8])], 'apron-01.jpg', { type: 'image/jpeg' });
  Object.defineProperty(fileInput, 'files', { value: [file], configurable: true });
  fileInput.dispatchEvent(new window.Event('change'));

  for (let i = 0; i < 40 && window.document.querySelectorAll('.card').length === 0; i++) {
    await new Promise((r) => setTimeout(r, 50));
  }

  const cards = window.document.querySelectorAll('.card');
  assert.strictEqual(cards.length, 1, 'card count ' + cards.length);
  console.log('ok   카드 렌더 1장');

  const badge = window.document.querySelector('.card .badge').textContent;
  assert.ok(badge.length > 0, 'badge empty');
  console.log('ok   판정 배지: ' + badge);

  const nums = [...window.document.querySelectorAll('.livebar .num')].map((e) => e.textContent);
  assert.strictEqual(nums[3], '1', 'image counter ' + nums);
  console.log('ok   요약 카운터: ' + nums.join(' / '));

  assert.strictEqual(window.document.getElementById('btnCsv').disabled, false, 'csv disabled');
  console.log('ok   CSV 버튼 활성화');

  const dets = window.document.querySelectorAll('.dets li').length;
  assert.ok(dets >= 1, 'dets ' + dets);
  console.log('ok   검출 목록 ' + dets + '행');

  // 3) 임계값 변경 → 표시 갱신
  const thr = window.document.getElementById('thr');
  thr.value = '0.6';
  thr.dispatchEvent(new window.Event('input'));
  assert.strictEqual(window.document.getElementById('thrOut').textContent, '0.6');
  console.log('ok   임계값 표시 갱신');

  // 4) 초기화
  window.document.getElementById('btnClear').dispatchEvent(new window.Event('click'));
  assert.strictEqual(window.document.querySelectorAll('.card').length, 0);
  console.log('ok   비우기 동작');

  console.log('\nAPP WIRING TEST PASSED');
  process.exit(0);
})().catch((e) => {
  console.error('APP WIRING TEST FAILED:', e.message);
  process.exit(1);
});
