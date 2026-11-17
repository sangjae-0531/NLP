"""영상 단위 LLM 발언 추출 — 모델 비교용 소규모 시험.

사용:
  python extract/run_extract.py sample            # 시험 영상 20개 선정 → data/extract_test/sample.csv
  python extract/run_extract.py run [run 이름 ...] # 선정된 영상에 모델 실행 (이름 생략 시 전체)

출력: data/extract_test/runs/{prompt 버전}/{run}/{video_id}.json  (원본 응답, 사용량, 파싱 결과)
이미 있는 파일은 건너뛴다.
"""
import csv
import json
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from prompt import PROMPT_VERSION, SCHEMA, SYSTEM, USER_TMPL  # noqa: E402
import costlog  # noqa: E402


ROOT = Path(__file__).resolve().parent.parent
PILOT = ROOT / "data" / "pilot"
OUT = ROOT / "data" / "extract_test"

CHANNELS = ["경제 읽어주는 남자(김광석TV)", "이효석아카데미"]
PER_CHANNEL = 10
SEED = 42

# 스냅샷 버전 고정
RUNS = {
    "gpt-4.1-mini_t0":   {"model": "gpt-4.1-mini-2025-04-14", "temperature": 0},
    "gpt-4.1-mini_t0.5": {"model": "gpt-4.1-mini-2025-04-14", "temperature": 0.5},
    "gpt-4o-mini_t0":    {"model": "gpt-4o-mini-2024-07-18", "temperature": 0},
    "gpt-4.1_t0":        {"model": "gpt-4.1-2025-04-14", "temperature": 0},
    "gpt-5-mini":        {"model": "gpt-5-mini-2025-08-07"},  # 추론 모델: temperature 미지원
}


def load_key() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        return
    for line in open(ROOT / ".env", encoding="utf-8"):
        if line.startswith("OPENAI_API_KEY="):
            os.environ["OPENAI_API_KEY"] = line.split("=", 1)[1].strip()


def transcript(video_id: str) -> str:
    path = PILOT / "subs" / f"{video_id}.ko-orig.json3"
    out = []
    for e in json.loads(path.read_text(encoding="utf-8"))["events"]:
        text = "".join(s.get("utf8", "") for s in e.get("segs", [])).replace("\n", " ").strip()
        if text:
            t = e["tStartMs"] // 1000
            out.append(f"[{t // 60:02d}:{t % 60:02d}] {text}")
    return "\n".join(out)


def sample() -> None:
    rows = list(csv.DictReader(open(PILOT / "pilot_videos.csv", encoding="utf-8-sig")))
    rng = random.Random(SEED)
    picked = []
    for ch in CHANNELS:
        pool = sorted((r for r in rows if r["channel"] == ch and r["has_subs"] == "1"), key=lambda r: r["video_id"])
        picked += rng.sample(pool, PER_CHANNEL)
    OUT.mkdir(parents=True, exist_ok=True)
    cols = ["video_id", "channel", "upload_date", "duration", "market_title", "tokens", "title"]
    with open(OUT / "sample.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(picked)
    print(f"{len(picked)}개 → {OUT / 'sample.csv'}")
    for r in picked:
        print(f"  {r['channel'][:8]} {r['upload_date']} {int(r['tokens']):>6}tok  {r['title'][:50]}")


def call(client, run: str, cfg: dict, row: dict) -> str:
    dest = OUT / "runs" / PROMPT_VERSION / run / f"{row['video_id']}.json"
    if dest.exists():
        return f"skip {run} {row['video_id']}"
    d = row["upload_date"]
    user = USER_TMPL.format(channel=row["channel"], title=row["title"],
                            upload_date=f"{d[:4]}-{d[4:6]}-{d[6:]}", transcript=transcript(row["video_id"]))
    kwargs = {"model": cfg["model"],
              "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
              "response_format": {"type": "json_schema", "json_schema": SCHEMA}}
    if "temperature" in cfg:
        kwargs["temperature"] = cfg["temperature"]
    for attempt in range(4):
        try:
            t0 = time.time()
            resp = client.chat.completions.create(**kwargs)
            break
        except Exception as e:  # noqa: BLE001 — 재시도 후 기록
            if attempt == 3:
                return f"FAIL {run} {row['video_id']}: {e}"
            time.sleep(5 * (attempt + 1))
    costlog.log(resp.usage, script="run_extract", prompt_version=PROMPT_VERSION, run=run,
                model=cfg["model"], video_id=row["video_id"], stage="single")
    msg = resp.choices[0].message
    try:
        calls = json.loads(msg.content)["calls"]
    except Exception:  # noqa: BLE001
        calls = None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({
        "video_id": row["video_id"], "run": run, "config": cfg, "prompt_version": PROMPT_VERSION,
        "seconds": round(time.time() - t0, 1), "usage": resp.usage.model_dump(),
        "finish_reason": resp.choices[0].finish_reason, "raw": msg.content, "calls": calls,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    n = "PARSE_ERR" if calls is None else len(calls)
    return f"ok   {run} {row['video_id']} calls={n} in={resp.usage.prompt_tokens} out={resp.usage.completion_tokens}"


def run(names: list[str]) -> None:
    load_key()
    from openai import OpenAI
    client = OpenAI(timeout=600, max_retries=1)
    rows = list(csv.DictReader(open(OUT / "sample.csv", encoding="utf-8-sig")))
    jobs = [(n, RUNS[n], r) for n in (names or RUNS) for r in rows]
    with ThreadPoolExecutor(8) as ex:
        for line in ex.map(lambda j: call(client, *j), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sample":
        sample()
    elif cmd == "run":
        run(sys.argv[2:])
    else:
        print(__doc__)
