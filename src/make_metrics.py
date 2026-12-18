"""Turn evidence/metrics_raw.json into web/metrics.json (model card for the app)."""
import json

raw = json.load(open("evidence/metrics_raw.json"))
m = raw["mAP50"]
classes = raw["classes"]

dark = raw["dark_image_ratio"]

payload = {
    "model": (f"{raw['model']} · iter 5,200 · test {raw['images']}장 · "
              f"mAP@0.5 {m:.3f}"),
    "split": raw["split"],
    "images": raw["images"],
    "conf_threshold": raw["conf_threshold"],
    "iou_threshold": raw["iou_threshold"],
    "mAP50": m,
    "classes": classes,
    "summary": (
        f"활주로·유도로 FOD 5개 위험군 검출기입니다. 공식 test {raw['images']}장(학습 미사용)에서 "
        f"mAP@0.5 = {m:.3f}, 이미지 단위 '무엇이든 1개 이상 탐지' 재현율 = "
        f"{raw['recall_any_normal']:.3f}입니다."
    ),
    "limitations": [
        "학습은 GPU 없이 3코어 CPU 샌드박스에서 4,000 iteration만 수행했습니다. 운영 수준 성능이 아니며, 본선용 모델은 Superb AI 플랫폼/Colab에서 재학습합니다.",
        "FOD-A는 300×300 단일 공항·UAV/휴대 카메라 촬영 데이터입니다. 국내 공항 노면과 조도·색이 다를 수 있습니다.",
        "학습에 없는 물체(새, 얼음, 고무 잔해 등)는 탐지하지 못합니다.",
        f"저조도 이미지 비율이 test에서 {dark:.1%}로 낮아, 야간 성능은 이 지표로 검증되지 않았습니다(추가 야간 촬영 필요).",
        "위험 점수·조치 판정은 규칙 기반이며, 실제 폐쇄 결정을 대체하지 않습니다.",
    ],
    "provenance": (
        "데이터: FOD-A v2.1 Pascal VOC (Munyer, Huang, Huang, Zhong, 2021; github.com/FOD-UNOmaha/FOD-data, MIT). "
        "33,793장 중 dHash 중복 제거·클래스 균형으로 3,000장을 선별해 5개 위험군으로 재분류. "
        "모델: YOLOv8n 파인튜닝 → ONNX(opset 12, 320×320), 브라우저 WASM 추론."
    ),
}

json.dump(payload, open("web/metrics.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(payload, indent=2, ensure_ascii=False)[:900])
