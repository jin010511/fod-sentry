/* Node 테스트: 브라우저와 같은 fod-core.js 를 그대로 불러 검증한다.
 *  1) 단위 테스트 (decode / NMS / 위험점수 / 조치 판정 / 품질 게이트)
 *  2) 파이썬 참조 구현과의 패리티 (같은 ONNX 원출력 → 같은 검출)
 * 실행: node src/test_core.js
 */
const fs = require('fs');
const path = require('path');
const assert = require('assert');

const FOD = require(path.join(__dirname, '..', 'web', 'fod-core.js'));

let pass = 0, fail = 0;
function t(name, fn) {
  try { fn(); console.log('ok   ' + name); pass++; }
  catch (e) { console.log('FAIL ' + name + ' :: ' + e.message); fail++; }
}

/* ---------- 1) 단위 테스트 ---------- */
t('decode: 한 물체를 정확한 좌표로 읽는다', () => {
  const dims = [1, 9, 2];              // 4 box + 5 class, anchor 2개
  const data = new Float32Array(9 * 2);
  const n = 2;
  // anchor 0: cx=100, cy=120, w=40, h=20, class tool(2)=0.9
  data[0] = 100; data[n] = 120; data[2 * n] = 40; data[3 * n] = 20;
  data[(4 + 2) * n + 0] = 0.9;
  // anchor 1: 낮은 점수
  data[0 * 1 + 1] = 10; data[n + 1] = 10; data[2 * n + 1] = 5; data[3 * n + 1] = 5;
  data[(4 + 0) * n + 1] = 0.2;
  const dets = FOD.decode(dims, data, 0.35);
  assert.strictEqual(dets.length, 1);
  assert.strictEqual(dets[0].cls, 'tool');
  assert.ok(Math.abs(dets[0].x1 - 80) < 1e-6 && Math.abs(dets[0].y1 - 110) < 1e-6);
  assert.ok(Math.abs(dets[0].x2 - 120) < 1e-6 && Math.abs(dets[0].y2 - 130) < 1e-6);
});

t('NMS: 겹치는 두 박스 중 높은 점수만 남는다', () => {
  const a = { cls: 'tool', conf: 0.9, x1: 0, y1: 0, x2: 100, y2: 100 };
  const b = { cls: 'tool', conf: 0.5, x1: 5, y1: 5, x2: 105, y2: 105 };
  const keep = FOD.nms([a, b], 0.45);
  assert.strictEqual(keep.length, 1);
  assert.strictEqual(keep[0].conf, 0.9);
});

t('NMS: 떨어진 박스는 둘 다 남는다', () => {
  const a = { cls: 'tool', conf: 0.9, x1: 0, y1: 0, x2: 50, y2: 50 };
  const b = { cls: 'tool', conf: 0.5, x1: 200, y1: 200, x2: 250, y2: 250 };
  assert.strictEqual(FOD.nms([a, b], 0.45).length, 2);
});

t('위험점수: 금속 체결류 큰 물체는 5.0 이상', () => {
  const s = FOD.severity('metal_fastener', 0.03, 0.9, 1.0);
  assert.ok(s >= 5.0, 'got ' + s);
});

t('위험점수: 자연물 작은 물체는 2.5 미만(모니터링)', () => {
  const s = FOD.severity('natural', 0.001, 0.5, 0.7);
  assert.ok(s < 2.5, 'got ' + s);
  assert.strictEqual(FOD.decide(s).key, 'watch');
});

t('조치 판정 경계값', () => {
  assert.strictEqual(FOD.decide(4.0).key, 'now');
  assert.strictEqual(FOD.decide(3.99).key, 'send');
  assert.strictEqual(FOD.decide(2.5).key, 'send');
  assert.strictEqual(FOD.decide(2.49).key, 'watch');
});

t('품질 게이트: 어두운 사진은 저조도, 흐린 사진은 흐림', () => {
  assert.strictEqual(FOD.qualityFromStats(40, 500).state, 'dark');
  assert.strictEqual(FOD.qualityFromStats(150, 5).state, 'blur');
  assert.strictEqual(FOD.qualityFromStats(150, 500).state, 'good');
});

/* ---------- 2) 파이썬 참조 구현과의 패리티 ---------- */
function readNpyFloat32(buf, name) {
  assert.strictEqual(buf.toString('latin1', 1, 6), 'NUMPY', name + ': npy 매직 없음');
  const major = buf[6];
  let headerLen, start;
  if (major === 1) {
    headerLen = buf.readUInt16LE(8);
    start = 10 + headerLen;
  } else {
    headerLen = buf.readUInt32LE(8);
    start = 12 + headerLen;
  }
  const header = buf.toString('latin1', major === 1 ? 10 : 12, start);
  assert.ok(header.includes("'<f4'"), name + ': float32 little-endian 아님 -> ' + header.slice(0, 60));
  const bytes = buf.subarray(start);
  const copy = new Float32Array(bytes.length / 4);
  for (let i = 0; i < copy.length; i++) copy[i] = bytes.readFloatLE(i * 4);
  return copy;
}
const parityPath = path.join(__dirname, '..', 'evidence', 'parity.json');
if (fs.existsSync(parityPath)) {
  const parity = JSON.parse(fs.readFileSync(parityPath, 'utf8'));
  t('패리티: ' + parity.cases.length + '개 이미지에서 파이썬과 같은 검출', () => {
    for (const c of parity.cases) {
      const buf = fs.readFileSync(path.join(__dirname, '..', c.npy));
      const arr = readNpyFloat32(buf, c.file);
      const dets = FOD.decode(c.shape, arr, c.conf);
      assert.strictEqual(dets.length, c.dets.length,
        c.file + ' count ' + dets.length + ' vs ' + c.dets.length);
      dets.forEach((d, i) => {
        const ref = c.dets[i];
        for (let k = 0; k < 4; k++) {
          const v = [d.x1, d.y1, d.x2, d.y2][k];
          assert.ok(Math.abs(v - ref[k]) < 0.01,
            c.file + ' box' + k + ' ' + v + ' vs ' + ref[k]);
        }
        assert.strictEqual(d.cls, FOD.CLASSES[ref[5]]);
      });
    }
  });
} else {
  console.log('skip parity (evidence/parity.json 없음)');
}

console.log(`\n${pass} passed, ${fail} failed`);
process.exit(fail ? 1 : 0);
