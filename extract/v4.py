"""v4~v6 실행 (--prompt로 프롬프트 버전 선택): 전처리 자막 → 영상당 호출 1번(v6b는 대상 목록 → 추출 2번) → 코드가 판정 칸으로 거르고 quote로 시각을 붙임.

사용: python extract/v4.py [--prompt v5] [--video ID,ID] [run 이름 ...]   (생략 시 v4, 전체 run)
출력: data/extract_test/runs/{프롬프트 버전}/{run}/{video_id}.json
  calls[*]: 모델 출력 칸 + is_call(코드 판정) + located_time + quote_match
  compare.py / 뷰어 호환을 위해 is_call=false인 항목은 direction을 "none"으로, 원래 방향은 model_direction에 둔다.
"""
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import costlog  # noqa: E402
from preprocess import clean, locate  # noqa: E402
import importlib  # noqa: E402

# 프롬프트 버전 선택: python extract/v4.py --prompt v5 [run ...]  (기본 v4)
_ver = "v4"
if "--prompt" in sys.argv:
    i = sys.argv.index("--prompt")
    _ver = sys.argv[i + 1]
    del sys.argv[i:i + 2]
_p = importlib.import_module(f"prompt_{_ver}")
PROMPT_VERSION, SCHEMA, SYSTEM, USER_TMPL, is_call = _p.PROMPT_VERSION, _p.SCHEMA, _p.SYSTEM, _p.USER_TMPL, _p.is_call
TWO_STAGE = hasattr(_p, "INV_SYSTEM")  # v6b처럼 대상 목록 단계가 있는 프롬프트
# 영상 일부만: --video ID[,ID...]
_only = None
if "--video" in sys.argv:
    i = sys.argv.index("--video")
    _only = set(sys.argv[i + 1].split(","))
    del sys.argv[i:i + 2]
# 영상 목록 파일: --videos data/gold/videos_60.csv  (기본 data/extract_test/sample.csv)
_videos = None
if "--videos" in sys.argv:
    i = sys.argv.index("--videos")
    _videos = Path(sys.argv[i + 1])
    del sys.argv[i:i + 2]
from run_extract import OUT, load_key  # noqa: E402

RUNS = {
    "gpt-4.1-mini_t0": {"model": "gpt-4.1-mini-2025-04-14", "temperature": 0},
    # 추론 모델: temperature 미지원, 추론 강도 low
    "gpt-5-mini_low": {"model": "gpt-5-mini-2025-08-07", "reasoning_effort": "low"},
}


def fmt(t):
    return None if t is None else f"{t // 60:02d}:{t % 60:02d}"


def _stream(client, cfg: dict, system: str, user: str, schema: dict):
    """한 번 호출. (raw, usage, finish) 또는 3번 실패 시 예외."""
    kw = {"model": cfg["model"], "response_format": {"type": "json_schema", "json_schema": schema},
          "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if "temperature" in cfg:
        kw["temperature"] = cfg["temperature"]
    if "reasoning_effort" in cfg:
        kw["reasoning_effort"] = cfg["reasoning_effort"]
    # 스트리밍으로 받는다: 긴 영상에서 비스트리밍 요청은 응답 없이 시간 초과되는 일이 반복됐음 (2026-11-17)
    kw["stream"] = True
    kw["stream_options"] = {"include_usage": True}
    for attempt in range(3):
        try:
            parts, usage, finish = [], None, None
            for ch in client.chat.completions.create(**kw):
                if ch.usage:
                    usage = ch.usage
                if ch.choices:
                    parts.append(ch.choices[0].delta.content or "")
                    finish = ch.choices[0].finish_reason or finish
            return "".join(parts), usage, finish
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
            time.sleep(5 * (attempt + 1))


def _anchor_times(c, items: list[dict]):
    """목차·목록 항목의 anchor를 자막에서 찾아 시각을 붙인다 (뒷부분까지 훑었는지 확인용)."""
    for x in items:
        t, kind = locate(c, x["anchor"])
        x["anchor_time"] = fmt(t) or ""
        x["anchor_match"] = kind


def process(client, run: str, cfg: dict, row: dict) -> str:
    vid = row["video_id"]
    dest = OUT / "runs" / PROMPT_VERSION / run / f"{vid}.json"
    if dest.exists():
        return f"skip {run} {vid}"
    c = clean(vid)
    d = row["upload_date"].replace("-", "")  # 20250406·2025-04-06 둘 다 받기
    meta = dict(channel=row["channel"], title=row["title"],
                upload_date=f"{d[:4]}-{d[4:6]}-{d[6:]}", transcript=c.text)
    log = dict(script=f"v4.py/{PROMPT_VERSION}", prompt_version=PROMPT_VERSION, run=run, model=cfg["model"],
               video_id=vid)
    t0 = time.time()
    extra, usages = {}, []
    try:
        if TWO_STAGE:  # v6b: ① 대상 목록 → ② 목록 + 자막으로 칸 채우기
            raw1, u1, f1 = _stream(client, cfg, _p.INV_SYSTEM, _p.INV_USER_TMPL.format(**meta), _p.INV_SCHEMA)
            costlog.log(u1, **log, stage="inventory")
            inv = json.loads(raw1)["items"]
            _anchor_times(c, inv)
            extra = {"inventory": inv, "raw_inventory": raw1, "finish_reason_inventory": f1}
            usages.append(u1)
            user = USER_TMPL.format(**meta, inventory=_p.format_inventory(inv))
            raw, usage, finish = _stream(client, cfg, SYSTEM, user, SCHEMA)
            costlog.log(usage, **log, stage="extract")
        elif hasattr(_p, "prepare"):  # v7: 사전으로 찾은 대상 목록을 넣고, 영상마다 스키마(enum)가 다름
            fields, info = _p.prepare(c.text)
            extra = {"target_list": fields["target_list"], "context_only": info["context_only"]}
            raw, usage, finish = _stream(client, cfg, SYSTEM, USER_TMPL.format(**meta, **fields), info.get("schema", SCHEMA))
            costlog.log(usage, **log, stage="single")
        else:
            raw, usage, finish = _stream(client, cfg, SYSTEM, USER_TMPL.format(**meta), SCHEMA)
            costlog.log(usage, **log, stage="single")
    except Exception as e:  # noqa: BLE001
        return f"FAIL {run} {vid}: {e}"
    usages.append(usage)
    out = json.loads(raw)
    if hasattr(_p, "flatten"):  # v7: 대상별 출력 → v5 calls 형태
        calls, skipped, unknown = _p.flatten(out, info)
        extra["skipped_targets"] = skipped
        extra["unknown_targets"] = unknown
    else:
        calls = out["calls"]
    if "outline" in out:  # v6a
        _anchor_times(c, out["outline"])
        extra["outline"] = out["outline"]
    for x in calls:
        t, kind = locate(c, x["quote"])
        x["located_time"] = fmt(t) or ""
        x["time"] = x["located_time"]
        x["quote_match"] = kind
        x["is_call"] = is_call(x)
        x["model_direction"] = x["direction"]
        if not x["is_call"]:
            x["direction"] = "none"
        x.setdefault("confidence", None)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tin = sum(u.prompt_tokens for u in usages)
    tout = sum(u.completion_tokens for u in usages)
    dest.write_text(json.dumps({
        "video_id": vid, "run": run, "config": cfg, "prompt_version": PROMPT_VERSION,
        "seconds": round(time.time() - t0, 1), "usage": usage.model_dump(),
        "usage_total": {"prompt_tokens": tin, "completion_tokens": tout},
        "finish_reason": finish, "input_chars": len(c.text), "raw": raw, **extra, "calls": calls,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    kept = sum(x["is_call"] for x in calls)
    n_inv = f" inv={len(extra['inventory'])}" if "inventory" in extra else ""
    n_out = f" outline={len(extra['outline'])}" if "outline" in extra else ""
    n_tl = (f" list={len(extra['target_list'].splitlines())} skipped={len(extra['skipped_targets'])}"
            f" unknown={len(extra['unknown_targets'])}") if "skipped_targets" in extra else ""
    return f"ok   {run} {vid}{n_inv}{n_out}{n_tl} items={len(calls)} calls={kept} in={tin} out={tout}"


def main(names):
    load_key()
    from openai import OpenAI
    client = OpenAI(timeout=120, max_retries=1)  # 스트리밍: 토큰 사이 대기 시간 기준
    rows = list(csv.DictReader(open(_videos or OUT / "sample.csv", encoding="utf-8-sig")))
    if _only:
        rows = [r for r in rows if r["video_id"] in _only]
    jobs = [(n, RUNS[n], r) for n in (names or RUNS) for r in rows]
    with ThreadPoolExecutor(8) as ex:
        for line in ex.map(lambda j: process(client, *j), jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
