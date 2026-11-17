"""v3: 2단계 추출 + logprobs confidence.

1단계 (후보 추출): 영상 전체 → 투자 대상의 앞으로 방향과 관련 있을 수 있는 구간을 느슨하게 많이 뽑음.
2단계 (분류):     후보마다 앞뒤 자막을 붙여 up / down / neutral / none 중 한 단어만 답하게 하고,
                  logprobs로 네 라벨의 확률을 받음 → confidence = 확률 (모델이 써 준 숫자가 아님).

교수님 피드백 (2026-11-10): "상승·하락·아무것도 아님으로 분류하고 confidence를 내라".
temperature는 0으로 고정하고, 엄격함은 확률 임계값으로 조절한다.
logprobs를 지원하지 않는 추론 모델(gpt-5 계열)은 이 방식에 쓸 수 없다.

사용: python extract/v3.py [run 이름 ...]   (생략 시 전체)
출력: data/extract_test/runs/v3/{run}/{video_id}.json  — compare.py와 같은 형식 (calls) + 후보별 확률
"""
import csv
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_extract import OUT, PILOT, load_key  # noqa: E402
import costlog  # noqa: E402

VERSION = "v3"
LABELS = ["up", "down", "neutral", "none"]  # o200k에서 모두 1토큰
CTX_BEFORE, CTX_AFTER = 40, 60  # 2단계에 붙이는 앞뒤 자막 (초)

RUNS = {
    "gpt-4.1-mini_t0": "gpt-4.1-mini-2025-04-14",
    "gpt-4o-mini_t0": "gpt-4o-mini-2024-07-18",
    "gpt-4.1_t0": "gpt-4.1-2025-04-14",
}

# ---------------------------------------------------------------- 1단계
STAGE1 = """너는 한국 경제 유튜브 영상의 자동 자막에서 '투자 발언 후보' 구간을 찾는 연구 보조원이다.
여기서는 **빠뜨리지 않는 것**이 목표다. 진짜 발언인지는 다음 단계에서 따로 판정하므로, 애매하면 넣어라.

## 입력
영상 메타데이터와 YouTube 한국어 자동 자막 전체. `[mm:ss] 텍스트` 줄 단위, 문장부호·화자 표시 없음,
음성 인식 오류가 많다 (예: "낮싸", "나삭" → 나스닥). 문맥상 확실할 때만 고쳐 읽어라.

## 후보로 뽑을 구간
화자가 **가격이 매겨지는 투자 자산**의 **앞으로의 방향**을 말하거나, 사라/팔아라/비중/관망 같은
**행동을 권하는 것으로 보이는** 구간.
- 투자 자산: 지수, 업종·테마 주식, 개별 종목, 환율, 시장금리·국채금리·기준금리, 원자재, 암호화폐, 부동산 가격
- 실적·제품 가격·정책 이야기라도 그걸 근거로 주가·자산 방향을 말하면 후보다 (대상은 그 자산으로)
- 조건부("~하면 ~할 것")도 후보다

## 뽑지 않아도 되는 것
- 앞으로에 대한 말이 전혀 없는 순수한 과거 시세 나열 ("어제 나스닥 2.8% 빠졌고 인텔 28% 하락")
- 투자 자산이 없는 이야기 (GDP, 부채 규모, 산업 일반론)

## 필드
- target_raw: 자막 표기 그대로 / target: 고쳐 읽은 정식 이름 (예: "나스닥", "SK하이닉스", "원/달러 환율")
- target_type: index | sector | stock | fx | rate | commodity | crypto | real_estate | other
- call_type: forecast(방향 전망) | action(매수·매도·비중 권유)
- horizon: short(수일~수주) | quarter(1~3개월) | half(반년·하반기) | long(1년 이상) | unspecified
- condition: 조건부면 조건 요약, 아니면 null
- quote: 방향·행동 표현이 들어간 자막 원문을 **고치지 말고 그대로** 연속 복사 (줄 사이 `[mm:ss]`는 빼고 공백으로, 최대 150자)
- time: quote가 시작하는 줄의 `mm:ss`

같은 대상을 같은 취지로 반복하면 가장 분명한 한 번만. 후보가 없으면 빈 목록."""

STAGE1_SCHEMA = {
    "name": "candidates", "strict": True,
    "schema": {
        "type": "object", "additionalProperties": False, "required": ["candidates"],
        "properties": {"candidates": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["target_raw", "target", "target_type", "call_type", "horizon", "condition", "quote", "time"],
            "properties": {
                "target_raw": {"type": "string"}, "target": {"type": "string"},
                "target_type": {"type": "string", "enum": ["index", "sector", "stock", "fx", "rate", "commodity",
                                                           "crypto", "real_estate", "other"]},
                "call_type": {"type": "string", "enum": ["forecast", "action"]},
                "horizon": {"type": "string", "enum": ["short", "quarter", "half", "long", "unspecified"]},
                "condition": {"type": ["string", "null"]},
                "quote": {"type": "string"}, "time": {"type": "string"},
            }}}},
    },
}

# ---------------------------------------------------------------- 2단계
STAGE2 = """너는 한국 경제 유튜브 자막의 한 구간을 보고, 화자가 특정 투자 대상에 대해 '방향 발언'을 했는지 판정한다.
이 판정은 "유튜버의 전망이 실제 가격으로 맞았는가"를 채점하는 데 쓰인다.

다음 네 단어 중 **하나만** 답하라. 다른 말은 쓰지 마라.
- up: 화자 본인이 그 대상의 가격이 **앞으로 오른다**고 보거나 **사라/비중 늘려라/모아가라**고 권함
- down: 화자 본인이 그 대상의 가격이 **앞으로 내린다**고 보거나 **팔아라/비중 줄여라/조심하라**고 권함
- neutral: 화자 본인이 **횡보·관망**을 분명히 말함
- none: 위에 해당하지 않음. 예:
  - 이미 일어난 움직임의 설명 ("어제 2.8% 빠졌다", "30% 올랐다")
  - 다른 사람·기관 전망의 전달 (화자가 동의를 밝히지 않음)
  - 대상이 가격이 있는 투자 자산이 아님 (제품 가격, 실적, 경제지표, 기관)
  - 질문·가정만 하고 의견은 없음, 방향을 읽을 수 없음

금리·환율은 숫자 기준이다: 금리 상승 = up, 원/달러 환율 상승(원화 약세) = up.
조건부 발언("~하면 오른다")은 그 조건이 붙은 방향으로 판정한다.
자막은 음성 인식 오류가 많고 화자 표시가 없다.

핵심은 **시제**와 **누구의 의견인가**다. 과거형("~했어요", "~빠졌어요", "~내려왔어요")으로 시세를 전하는 말은
아무리 단정적이어도 none이다. 판정 예시:
- "금가격은 급락했어요" → none (과거)
- "10년물 금리가 6BP 내려오면서 4.9%까지 내려와 있고요" → none (과거)
- "인텔 경영진이 PC 시장이 내년 초까지 어려울 것 같다고 얘기했다" → none (회사 측 말의 전달)
- "저는 이 시점에서 하이닉스는 비중 축소가 맞다고 봅니다" → down
- "환율은 연말까지 1,300원 초반을 향해 갈 거라고 봐요" → down
- "코스피가 2,400까지 빠지면 그때는 적극적으로 사셔도 됩니다" → up (조건부 매수)
- "당분간은 좀 지켜보시는 게 좋겠습니다" → neutral"""

STAGE2_USER = """채널: {channel}
제목: {title}
업로드일: {upload_date}

대상: {target}
핵심 구간: "{quote}"

앞뒤 자막:
{context}

판정 (up / down / neutral / none):"""


# ---------------------------------------------------------------- 공통
def lines(video_id: str) -> list[tuple[int, str]]:
    path = PILOT / "subs" / f"{video_id}.ko-orig.json3"
    out = []
    for e in json.loads(path.read_text(encoding="utf-8"))["events"]:
        text = "".join(s.get("utf8", "") for s in e.get("segs", [])).replace("\n", " ").strip()
        if text:
            out.append((e["tStartMs"] // 1000, text))
    return out


def fmt(t: int) -> str:
    return f"{t // 60:02d}:{t % 60:02d}"


def to_sec(mmss: str) -> int | None:
    m = re.match(r"^(\d+):(\d{2})", mmss.strip())
    return int(m.group(1)) * 60 + int(m.group(2)) if m else None


def locate(quote: str, lns: list[tuple[int, str]], hint: int | None) -> int | None:
    """quote 앞부분이 실제로 나오는 줄의 시각. 못 찾으면 모델이 준 시각."""
    norm = lambda s: re.sub(r"[\s\W_]+", "", s)  # noqa: E731
    q = norm(quote)[:12]
    if q:
        joined, starts = "", []
        for t, x in lns:
            starts.append((len(joined), t))
            joined += norm(x)
        i = joined.find(q)
        if i >= 0:
            return max(t for pos, t in starts if pos <= i)
    return hint


def chat(client, meta: dict, **kw):
    """meta = {run, video_id, stage} → 호출마다 cost_log.csv에 기록."""
    for attempt in range(4):
        try:
            resp = client.chat.completions.create(**kw)
            costlog.log(resp.usage, script="v3", prompt_version=VERSION, model=kw["model"], **meta)
            return resp
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def classify(client, run: str, model: str, row: dict, lns, cand: dict) -> dict:
    t = locate(cand["quote"], lns, to_sec(cand["time"]))
    if t is None:
        t = 0
    ctx = "\n".join(f"[{fmt(s)}] {x}" for s, x in lns if t - CTX_BEFORE <= s <= t + CTX_AFTER)
    d = row["upload_date"]
    resp = chat(client, {"run": run, "video_id": row["video_id"], "stage": "stage2"},
                model=model, temperature=0, max_tokens=1, logprobs=True, top_logprobs=10,
                messages=[{"role": "system", "content": STAGE2},
                          {"role": "user", "content": STAGE2_USER.format(
                              channel=row["channel"], title=row["title"], upload_date=f"{d[:4]}-{d[4:6]}-{d[6:]}",
                              target=cand["target"], quote=cand["quote"], context=ctx)}])
    top = resp.choices[0].logprobs.content[0].top_logprobs
    probs = {lab: 0.0 for lab in LABELS}
    for tp in top:
        k = tp.token.strip().lower()
        if k in probs:
            probs[k] += math.exp(tp.logprob)
    covered = sum(probs.values())
    norm_p = {k: round(v / covered, 4) if covered else 0.0 for k, v in probs.items()}
    label = max(norm_p, key=norm_p.get)
    return {**cand, "located_time": fmt(t), "direction": label, "confidence": norm_p[label],
            "probs": norm_p, "label_mass": round(covered, 4), "answer_token": resp.choices[0].message.content,
            "_usage": resp.usage.model_dump()}


def process(client, run: str, model: str, row: dict) -> str:
    dest = OUT / "runs" / VERSION / run / f"{row['video_id']}.json"
    if dest.exists():
        return f"skip {run} {row['video_id']}"
    lns = lines(row["video_id"])
    d = row["upload_date"]
    user = (f"채널: {row['channel']}\n제목: {row['title']}\n업로드일: {d[:4]}-{d[4:6]}-{d[6:]}\n\n자막:\n"
            + "\n".join(f"[{fmt(t)}] {x}" for t, x in lns))
    t0 = time.time()
    r1 = chat(client, {"run": run, "video_id": row["video_id"], "stage": "stage1"},
              model=model, temperature=0,
              messages=[{"role": "system", "content": STAGE1}, {"role": "user", "content": user}],
              response_format={"type": "json_schema", "json_schema": STAGE1_SCHEMA})
    cands = json.loads(r1.choices[0].message.content)["candidates"]
    calls = [classify(client, run, model, row, lns, c) for c in cands]
    u1 = r1.usage.model_dump()
    usage = {"prompt_tokens": u1["prompt_tokens"] + sum(c["_usage"]["prompt_tokens"] for c in calls),
             "completion_tokens": u1["completion_tokens"] + sum(c["_usage"]["completion_tokens"] for c in calls),
             "stage1_prompt_tokens": u1["prompt_tokens"], "stage1_completion_tokens": u1["completion_tokens"]}
    for c in calls:
        c.pop("_usage")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps({
        "video_id": row["video_id"], "run": run, "config": {"model": model, "temperature": 0},
        "prompt_version": VERSION, "seconds": round(time.time() - t0, 1), "usage": usage,
        "finish_reason": r1.choices[0].finish_reason, "calls": calls,
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    kept = sum(c["direction"] != "none" for c in calls)
    return f"ok   {run} {row['video_id']} candidates={len(calls)} non-none={kept}"


def main(names: list[str]) -> None:
    load_key()
    from openai import OpenAI
    client = OpenAI(timeout=600, max_retries=1)
    rows = list(csv.DictReader(open(OUT / "sample.csv", encoding="utf-8-sig")))
    jobs = [(n, RUNS[n], r) for n in (names or RUNS) for r in rows]

    def safe(j):
        try:
            return process(client, *j)
        except Exception as e:  # noqa: BLE001
            return f"FAIL {j[0]} {j[2]['video_id']}: {e}"

    with ThreadPoolExecutor(6) as ex:
        for line in ex.map(safe, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
