"""모델별 추출 결과 비교 + 사람 검토용 시트.

사용: python extract/compare.py [prompt 버전, 기본 v2]
출력:
  data/extract_test/compare_{ver}.csv  — run별 요약 지표
  data/extract_test/review_{ver}.csv   — 모든 run의 발언을 영상·시각순으로 모은 검토 시트 (human_ok 칸을 채우면 됨)
"""
import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_extract import OUT, transcript  # noqa: E402

PRICE = {"input": {"gpt-4.1-mini": 0.40, "gpt-4.1": 2.00, "gpt-4o-mini": 0.15, "gpt-5-mini": 0.25},
         "output": {"gpt-4.1-mini": 1.60, "gpt-4.1": 8.00, "gpt-4o-mini": 0.60, "gpt-5-mini": 2.00}}


def norm(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s)


def quote_match(quote: str, text_norm: str) -> str:
    q = norm(quote)
    if not q:
        return "empty"
    if q in text_norm:
        return "exact"
    grams = [q[i:i + 8] for i in range(0, max(1, len(q) - 7), 4)]
    hit = sum(g in text_norm for g in grams) / len(grams)
    return "fuzzy" if hit >= 0.7 else "missing"


def base_model(m: str) -> str:
    return re.sub(r"-\d{4}-\d{2}-\d{2}$", "", m)


def main(ver: str) -> None:
    rundir = OUT / "runs" / ver
    texts = {}
    summary, review = [], []
    for run in sorted(p.name for p in rundir.iterdir() if p.is_dir()):
        files = sorted((rundir / run).glob("*.json"))
        calls, cost, secs, conf, qm = [], 0.0, [], [], defaultdict(int)
        dirs = defaultdict(int)
        for f in files:
            d = json.loads(f.read_text(encoding="utf-8"))
            v = d["video_id"]
            if v not in texts:
                texts[v] = norm(re.sub(r"^\[\d+:\d+\] ", "", transcript(v), flags=re.M))
            m = base_model(d["config"]["model"])
            u = d["usage"]
            cost += u["prompt_tokens"] / 1e6 * PRICE["input"][m] + u["completion_tokens"] / 1e6 * PRICE["output"][m]
            secs.append(d["seconds"])
            for c in d["calls"] or []:
                k = quote_match(c["quote"], texts[v])
                qm[k] += 1
                if c["confidence"] is not None:
                    conf.append(c["confidence"])
                dirs[c["direction"]] += 1
                calls.append(c)
                review.append({"video_id": v, "time": c["time"], "run": run, "target": c["target"],
                               "target_type": c["target_type"], "direction": c["direction"],
                               "call_type": c["call_type"], "horizon": c["horizon"],
                               "condition": c["condition"] or "", "confidence": "" if c["confidence"] is None else c["confidence"],
                               "quote_match": k, "quote": c["quote"], "human_ok": ""})
        n = len(calls)
        summary.append({
            "run": run, "videos": len(files), "calls": n, "calls_per_video": round(n / max(1, len(files)), 1),
            "up": dirs["up"], "down": dirs["down"], "neutral": dirs["neutral"], "none": dirs["none"],
            "kept_p0.7": sum(c["direction"] != "none" and (c["confidence"] is None or c["confidence"] >= 0.7) for c in calls),
            "conf_median": round(statistics.median(conf), 2) if conf else "",
            "conf_ge_0.9": f"{sum(x >= 0.9 for x in conf) / max(1, len(conf)):.0%}" if conf else "",
            "quote_exact": f"{qm['exact'] / max(1, n):.0%}", "quote_missing": f"{qm['missing'] / max(1, n):.0%}",
            "sec_median": round(statistics.median(secs), 1) if secs else "", "cost_usd": round(cost, 3),
        })
    with open(OUT / f"compare_{ver}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    review.sort(key=lambda r: (r["video_id"], r["time"], r["run"]))
    with open(OUT / f"review_{ver}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, list(review[0]))
        w.writeheader()
        w.writerows(review)
    cols = list(summary[0])
    print("\t".join(cols))
    for s in summary:
        print("\t".join(str(s[c]) for c in cols))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2")
