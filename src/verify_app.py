"""Headless verification of the FOD-SENTRY web app.

Starts nothing itself: a static server must already run on 127.0.0.1:8080.
Uploads three test images, waits for inference, screenshots the page, and
writes evidence/app-verify.json.
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

IMAGES = sys.argv[1:] or [
    "data/ds_fod/images/test/China_Drone_000002.jpg",
]
OUT = Path("evidence")
OUT.mkdir(exist_ok=True)

logs = []
with sync_playwright() as p:
    browser = p.chromium.launch(args=["--no-sandbox"])
    page = browser.new_page(viewport={"width": 1280, "height": 1000})
    page.on("console", lambda m: logs.append(f"{m.type}: {m.text}"))
    page.on("pageerror", lambda e: logs.append(f"pageerror: {e}"))
    page.goto("http://127.0.0.1:8080/", wait_until="load")
    page.wait_for_function(
        "() => document.getElementById('status').textContent.includes('모델 준비 완료')",
        timeout=60000,
    )
    status_before = page.inner_text("#status")
    page.set_input_files("#file", IMAGES)
    page.wait_for_function("() => document.querySelectorAll('.card').length > 0", timeout=120000)
    page.wait_for_timeout(1500)
    cards = page.eval_on_selector_all(".card", "els => els.map(e => e.innerText)")
    badges = page.eval_on_selector_all(".card .badge", "els => els.map(e => e.textContent)")
    summary = page.eval_on_selector_all(".livebar .num", "els => els.map(e => e.textContent)")
    page.screenshot(path=str(OUT / "app-desktop.png"), full_page=True)
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_timeout(400)
    page.screenshot(path=str(OUT / "app-mobile.png"), full_page=True)

    # 임계값 변경과 CSV 생성 동작 확인
    page.eval_on_selector("#thr", "el => { el.value='0.6'; el.dispatchEvent(new Event('input')); }")
    thr_out = page.inner_text("#thrOut")
    csv_enabled = page.eval_on_selector("#btnCsv", "el => !el.disabled")
    browser.close()

result = {
    "status_before": status_before,
    "cards": len(cards),
    "badges": badges,
    "summary": summary,
    "threshold_display": thr_out,
    "csv_enabled": csv_enabled,
    "console": logs[:40],
    "first_card_text": cards[0][:600] if cards else "",
}
json.dump(result, open(OUT / "app-verify.json", "w"), indent=2, ensure_ascii=False)
print(json.dumps(result, indent=2, ensure_ascii=False))
