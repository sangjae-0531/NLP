"""API 호출 비용 기록.

호출 1번마다 data/extract_test/cost_log.csv에 한 줄씩 남긴다 (스레드 안전).
단가는 USD / 1M 토큰. OpenAI 가격 페이지 기준으로 확인 후 고칠 것 (마지막 확인: 2026-11-17, 미확인).

사용:
  python extract/costlog.py            # 누적 비용 요약 (run별, 모델별, 날짜별)
  python extract/costlog.py backfill   # 이미 저장된 결과 JSON의 usage로 과거 호출 비용 채우기 (1회)
"""
import csv
import json
import re
import sys
import threading
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG = ROOT / "data" / "extract_test" / "cost_log.csv"
COLS = ["time", "script", "prompt_version", "run", "model", "video_id", "stage",
        "prompt_tokens", "cached_tokens", "completion_tokens", "reasoning_tokens", "cost_usd"]

# input, cached input, output
PRICE = {
    "gpt-4o-mini":  (0.15, 0.075, 0.60),
    "gpt-4.1-mini": (0.40, 0.10, 1.60),
    "gpt-4.1":      (2.00, 0.50, 8.00),
    "gpt-5-mini":   (0.25, 0.025, 2.00),
}

_lock = threading.Lock()


def base_model(m: str) -> str:
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", m)


def cost(model: str, prompt: int, cached: int, completion: int) -> float:
    p_in, p_cache, p_out = PRICE[base_model(model)]
    return ((prompt - cached) * p_in + cached * p_cache + completion * p_out) / 1e6


def log(usage, *, script: str, prompt_version: str, run: str, model: str, video_id: str, stage: str) -> float:
    """usage: OpenAI 응답의 resp.usage (또는 같은 키를 가진 dict). 이번 호출 비용(USD)을 돌려준다."""
    u = usage if isinstance(usage, dict) else usage.model_dump()
    prompt, completion = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    reasoning = ((u.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
    c = cost(model, prompt, cached, completion)
    row = {"time": datetime.now().isoformat(timespec="seconds"), "script": script,
           "prompt_version": prompt_version, "run": run, "model": model, "video_id": video_id, "stage": stage,
           "prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": completion,
           "reasoning_tokens": reasoning, "cost_usd": round(c, 6)}
    with _lock:
        new = not LOG.exists()
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8-sig" if new else "utf-8", newline="") as f:
            w = csv.DictWriter(f, COLS)
            if new:
                w.writeheader()
            w.writerow(row)
    return c


def backfill() -> None:
    """cost_log.csv가 생기기 전에 저장된 결과 파일들의 usage를 'backfill' 줄로 넣는다."""
    seen = set()
    if LOG.exists():
        for r in csv.DictReader(open(LOG, encoding="utf-8-sig")):
            seen.add((r["prompt_version"], r["run"], r["video_id"]))
    n = 0
    for f in sorted((ROOT / "data" / "extract_test" / "runs").glob("*/*/*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        key = (d["prompt_version"], d["run"], d["video_id"])
        if key in seen:
            continue
        log(d["usage"], script="backfill", prompt_version=d["prompt_version"], run=d["run"],
            model=d["config"]["model"], video_id=d["video_id"], stage="all")
        n += 1
    print(f"{n}개 결과 파일의 비용을 채움 → {LOG}")
    print("※ 연결 오류로 실패한 호출, 중단된 첫 v1 실행의 미완료 호출은 기록이 없어 빠짐")


def summary() -> None:
    rows = list(csv.DictReader(open(LOG, encoding="utf-8-sig")))
    total = sum(float(r["cost_usd"]) for r in rows)
    print(f"총 {len(rows)}회 호출, ${total:.3f}\n")
    for key, label in [(lambda r: f"{r['prompt_version']} / {r['run']}", "버전 / run"),
                       (lambda r: base_model(r["model"]), "모델"), (lambda r: r["time"][:10], "날짜")]:
        agg = defaultdict(lambda: [0, 0, 0.0])
        for r in rows:
            a = agg[key(r)]
            a[0] += 1
            a[1] += int(r["prompt_tokens"]) + int(r["completion_tokens"])
            a[2] += float(r["cost_usd"])
        print(f"[{label}]")
        for k, (calls, toks, c) in sorted(agg.items()):
            print(f"  {k:<32} 호출 {calls:>5}  토큰 {toks:>10,}  ${c:.3f}")
        print()


if __name__ == "__main__":
    backfill() if sys.argv[1:] == ["backfill"] else summary()
