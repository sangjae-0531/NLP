"""파일럿 수집 결과 측정 (라이브 다시보기 제외): 자막 확보율, 분량, 토큰 수(o200k_base, gpt-4o 계열), 필터별 절감률.

출력: pilot_videos.csv (영상별), 표준출력에 요약
"""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import tiktoken

HERE = Path(__file__).parent
START, END = "20261001", "20261031"
ENC = tiktoken.get_encoding("o200k_base")
CHUNK_SEC = 60  # 키워드 필터 단위

MARKET_TITLE = re.compile(r"코스피|코스닥|증시|주가|주식|삼성전자|하이닉스|삼전|닉스|반도체|나스닥|S&P|금리|환율|달러|ETF|"
                          r"매수|매도|폭락|폭등|급락|급등|반등|바닥|상승|하락|금값|비트코인|2차전지|원전|방산|조선|바이오|"
                          r"엔비디아|테슬라|빅테크|시황|연준|FOMC|채권")
# 방향성 발언이 있을 법한 구간만 LLM에 보낸다고 가정한 키워드
CALL_KW = re.compile(r"사[세셔]요|사라|사야|담[으아]|매수|팔[아지]|파세요|매도|비중|오[를른릅]|올라|빠[질지져]|떨어|하락|상승|"
                     r"반등|폭락|폭등|바닥|고점|저점|목표가|전망|코스피|나스닥|지수|반도체|금리|환율")


def load_meta(name: str, source: str) -> dict[str, dict]:
    out = {}
    path = HERE / name
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        p = line.split("\t")
        if len(p) < 7:
            continue
        out[p[0]] = {"video_id": p[0], "source": source, "channel_id": p[1], "channel": p[2],
                     "upload_date": p[3], "duration": float(p[4]) if p[4] not in ("NA", "") else 0.0,
                     "live_status": p[5], "title": "\t".join(p[6:])}
    return out


def read_subs(video_id: str) -> list[tuple[float, str]] | None:
    path = HERE / "subs" / f"{video_id}.ko-orig.json3"
    if not path.exists():
        return None
    events = json.load(open(path)).get("events", [])
    return [(e.get("tStartMs", 0) / 1000, "".join(s.get("utf8", "") for s in e.get("segs", [])))
            for e in events if e.get("segs")]


def main() -> None:
    meta = load_meta("meta_main.tsv", "main") | load_meta("meta_guest.tsv", "guest")
    rows = []
    for m in meta.values():
        if not (START <= m["upload_date"] <= END) or m["live_status"] == "was_live":
            continue
        subs = read_subs(m["video_id"])
        text = "".join(t for _, t in subs) if subs else ""
        chunks = defaultdict(str)
        for start, t in subs or []:
            chunks[int(start // CHUNK_SEC)] += t
        kw_text = "".join(c for c in chunks.values() if CALL_KW.search(c))
        rows.append(m | {
            "has_subs": int(subs is not None),
            "market_title": int(bool(MARKET_TITLE.search(m["title"]))),
            "chars": len(text), "tokens": len(ENC.encode(text)) if text else 0,
            "kw_tokens": len(ENC.encode(kw_text)) if kw_text else 0,
        })
    with open(HERE / "pilot_videos.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def summary(label: str, rs: list[dict]) -> None:
        n = len(rs)
        if not n:
            return
        subs = sum(r["has_subs"] for r in rs)
        hours = sum(r["duration"] for r in rs) / 3600
        tok = sum(r["tokens"] for r in rs)
        mk = [r for r in rs if r["market_title"]]
        mk_tok = sum(r["tokens"] for r in mk)
        kw_tok = sum(r["kw_tokens"] for r in mk)
        sub_hours = sum(r["duration"] for r in rs if r["has_subs"]) / 3600
        print(f"{label:<28} 영상 {n:>4} | 자막 {subs:>4} ({subs / n:.0%}) | {hours:6.1f}시간 | "
              f"토큰 {tok / 1e6:5.2f}M ({tok / max(sub_hours, 1e-9) / 1e3:.1f}k/시간) | "
              f"시황제목 {len(mk):>4} → {mk_tok / 1e6:5.2f}M | +키워드 {kw_tok / 1e6:5.2f}M")

    print(f"기간 {START}~{END}")
    summary("전체", rows)
    summary("메인 채널", [r for r in rows if r["source"] == "main"])
    summary("출연자", [r for r in rows if r["source"] == "guest"])
    print()
    by_ch = defaultdict(list)
    for r in rows:
        if r["source"] == "main":
            by_ch[r["channel"]].append(r)
    for ch, rs in sorted(by_ch.items(), key=lambda kv: -len(kv[1])):
        summary(ch[:26], rs)


if __name__ == "__main__":
    main()
