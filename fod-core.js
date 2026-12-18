/* FOD-SENTRY core logic — DOM 없이 돌아가는 순수 함수.
 * 브라우저(app.js)와 Node 테스트(src/test_core.js)가 같은 코드를 쓴다.
 */
(function (root) {
  'use strict';

  const CLASSES = ['metal_fastener', 'metal_object', 'tool', 'plastic_debris', 'natural'];
  const WEIGHT = { metal_fastener: 5, metal_object: 4, tool: 4, plastic_debris: 3, natural: 2 };
  const ACTION = [
    { min: 4.0, key: 'now', label: '즉시 폐쇄·회수' },
    { min: 2.5, key: 'send', label: '회수 출동' },
    { min: -1, key: 'watch', label: '모니터링' },
  ];

  function boxIou(a, b) {
    const x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
    const x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
    const ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return ua <= 0 ? 0 : inter / ua;
  }

  function nms(dets, iouThr) {
    const thr = iouThr === undefined ? 0.45 : iouThr;
    const sorted = dets.slice().sort((a, b) => b.conf - a.conf);
    const keep = [];
    for (const d of sorted) {
      let ok = true;
      for (const k of keep) {
        if (boxIou(d, k) >= thr) { ok = false; break; }
      }
      if (ok) keep.push(d);
    }
    return keep;
  }

  /* YOLO 출력 [1, 4+nc, N] (dims) + 평탄화 배열 → 검출 목록 (모델 입력 픽셀 좌표) */
  function decode(dims, data, confThr) {
    const nc = dims[1] - 4;
    const n = dims[2];
    const dets = [];
    for (let i = 0; i < n; i++) {
      let best = -1, bestC = -1;
      for (let c = 0; c < nc; c++) {
        const v = data[(4 + c) * n + i];
        if (v > bestC) { bestC = v; best = c; }
      }
      if (bestC < confThr) continue;
      const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
      dets.push({
        cls: CLASSES[best], conf: bestC,
        x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2,
      });
    }
    return nms(dets);
  }

  /* 위험 점수: 위험군 가중치 × 크기 × 신뢰도 × 촬영품질 */
  function severity(cls, areaRatio, conf, qFactor) {
    const size = areaRatio < 0.005 ? 0.8 : areaRatio < 0.02 ? 1.0 : 1.2;
    const confF = conf < 0.6 ? 0.9 : 1.0;
    return +(WEIGHT[cls] * size * confF * qFactor).toFixed(2);
  }

  function decide(score) {
    return ACTION.find((a) => score >= a.min);
  }

  /* 촬영 품질 지표 → 상태 */
  function qualityFromStats(mean, lapVar) {
    if (mean < 55) return { state: 'dark', note: '저조도 — 탐지 신뢰 낮음', factor: 0.85 };
    if (lapVar < 12) return { state: 'blur', note: '흐림 — 재촬영 권장', factor: 0.7 };
    return { state: 'good', note: '촬영 양호', factor: 1.0 };
  }

  const FOD = { CLASSES, WEIGHT, ACTION, boxIou, nms, decode, severity, decide, qualityFromStats };
  root.FOD = FOD;
  if (typeof module !== 'undefined' && module.exports) module.exports = FOD;
})(typeof globalThis !== 'undefined' ? globalThis : this);
