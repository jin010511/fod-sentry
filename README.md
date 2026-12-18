# FOD-SENTRY — 활주로 이물질 자동 판정 (2027 Superb AI × BDAI Vision AI 해커톤)

**라이브 데모**: https://jin010511.github.io/fod-sentry/ — 사진 없이도 **샘플 3장으로 체험** 버튼으로 바로 확인할 수 있습니다.

## 이 폴더가 담는 것

| 경로 | 내용 |
|---|---|
| `docs/01-공식요강-확인.md` | 공식 페이지에서 확인한 자격·일정·배점·리스크 (출처·확인시각 포함) |
| `docs/02-아이디어-선정.md` | 12개 아이디어 평가표, 중복 조사 결과, 선정 이유 |
| `docs/03-서비스정의.md` | 제품 정의, 화면, 위험 점수/조치 규칙, 성공 지표 |
| `docs/04-라벨기준서.md` | 5개 위험군 분류 규칙, 데이터 선별·검수 절차 |
| `docs/05-실험-결과.md` | 학습·평가 결과(지표, 실패 사례) — 평가 후 작성 |
| `docs/06-자체심사.md` | 5관점 × 3회 자체 심사 점수와 수정 내역 |
| `web/` | 브라우저 추론 웹앱 (`index.html`, `app.js`, `model.onnx`, `metrics.json`) |
| `src/` | 데이터 구축·학습·평가·오류분석·내보내기 스크립트, 코어/UI 테스트 |
| `data/` | FOD-A 원본과 파생 데이터셋(대용량, 리포지토리에는 제외) |
| `evidence/` | 학습 로그, 지표 JSON |

## 재현 방법

```bash
# 1) 데이터: FOD-A v2.1 Pascal VOC (MIT) 내려받아 data/에 풀기
python3 -m gdown 1RdErcq8PGRXZUOGuaaACkQG44T-QyZ4x -O data/foda_voc.zip

# 2) 위험군 5종으로 재분류 + 중복 제거 + 분할
python3 src/build_dataset.py

# 3) 학습 (CPU, 40 iteration 단위 체크포인트 / 총 2,400 iteration)
TOTAL_ITERS=2400 python3 src/train_loop.py 240 320 8 0.01

# 4) ONNX 내보내기 → 5) 평가 → 6) 오류 분석
python3 src/export_onnx.py
python3 src/evaluate.py
python3 src/error_analysis.py

# 7) 앱 코어 로직/패리티 테스트 (Node) + UI 배선 테스트 (jsdom)
node src/test_core.js          # 8 passed
node src/test_app.js           # APP WIRING TEST PASSED

# 8) 웹앱 실행
python3 -m http.server -d web 8080   # http://localhost:8080
```

## 데이터 출처와 라이선스

- **FOD-A: A Dataset for Foreign Object Debris in Airports** — Travis Munyer, Pei-Chi Huang,
  Chenyu Huang, Xin Zhong (2021). 저장소: https://github.com/FOD-UNOmaha/FOD-data (MIT License).
  사용 버전: v2.1 Pascal VOC, 300×300, 33,793장 / 34,472 박스 / 31 클래스.
- 본 프로젝트가 추가한 것: 31→5 위험군 재분류, dHash 중복 제거, train/val/test 재분할.

## 검증 기록 (2026-12-18)

| 검증 | 명령 | 결과 |
|---|---|---|
| 코어 로직 단위테스트 | `node src/test_core.js` | 8 passed (decode·NMS·위험점수·조치경계·품질게이트 + 파이썬 대조 패리티 5장) |
| 앱 배선(실제 index.html+app.js) | `node src/test_app.js` | 통과 — 모델 초기화 → 파일 → 추론 → 카드/배지/카운터 → CSV 활성 → 비우기 |
| 모델 성능 | `python3 src/evaluate.py` | test 600장 mAP@0.5 0.420 |
| 오류 분석 | `python3 src/error_analysis.py` | 표본 200장 박스 재현율 0.769 |

**아직 검증하지 못한 것**: 실제 브라우저(모바일 Safari·데스크톱 Chrome)에서의 렌더링과
`model.onnx` 로딩. 이 작업 환경에는 브라우저가 없고(GitHub 토큰 무효로 공개 호스팅도 불가),
공개 URL이 생기는 즉시 5단계(데스크톱 1280px·모바일 390px·CSV 다운로드)를 다시 확인한다.

## 알려진 한계 (제출물에 그대로 기재)

1. 학습은 GPU 없이 3코어 CPU 샌드박스에서 제한된 iteration만 수행 → 절대 성능은 운영 수준이 아니다.
   본선용 모델은 Superb AI 플랫폼(또는 Colab) 학습으로 재현·고도화한다.
2. FOD-A는 중국의 한 공항·UAV/휴대 카메라 촬영이다. 국내 공항의 노면 색·재질과 다를 수 있다.
3. 학습에 없는 물체(새, 얼음, 고무 잔해 등)는 탐지하지 못한다.
4. 야간·저조도에서 재현율이 떨어진다(지표로 공개).
