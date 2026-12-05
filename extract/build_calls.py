"""전체 코퍼스 stage2 레코드 → 콜 목록.

입력
- data/full/stage2_batch/records/part_*.jsonl + resync.jsonl  (행 = (영상, 대상) 쌍)
- data/full/stage2_batch/manifest.csv  (채널·게스트·업로드일·제목)
- data/full/video_speakers.csv         (흡수된 짧은 클립 목록)

규칙 (사전 등록, data/gold/preregistration_stage2.md)
- 콜 = 게이트 통과(is_call) & direction ∈ {up, down} & min_all_margin ≥ c* (4.5)
  확신도가 없으면(None) 콜에서 뺀다. neutral은 점수화 대상이 아니라 따로 센다.
- 콜 날짜: quote가 흡수된 짧은 클립(absorbed_clips) 자막에서 찾히면 그중 가장 이른 업로드일,
  아니면 영상 업로드일. quote 시각(t_sec)은 영상 자체 자막에서 다시 매칭한다.

출력 (data/full/calls/)
- pairs_all.csv : 모든 (영상, 대상) 쌍 + 판정 열 (결과 없는 2건 포함, status=no_result)
- calls.csv     : 점수화에 쓸 콜 (up/down, c* 통과)

사용: python3 extract/build_calls.py [--cstar 4.5] [--out data/full/calls]
  강건성: --cstar 0 --out data/full/calls_c0 (c* 없는 전체 up/down 콜, 비교용)
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import preprocess as pp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "data" / "full" / "stage2_batch"
OUT = ROOT / "data" / "full" / "calls"
C_STAR = 4.5


def load_records() -> dict[str, dict]:
    recs: dict[str, dict] = {}
    files = sorted((B / "records").glob("part_[0-9][0-9].jsonl")) + [B / "records" / "resync.jsonl"]
    for fp in files:
        with fp.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                recs[r["custom_id"]] = r  # resync가 뒤에 와서 덮어쓴다
    return recs


def ymd(s: str) -> str:
    s = s.strip()
    return f"{s[:4]}-{s[4:6]}-{s[6:]}" if len(s) == 8 and s.isdigit() else s


_clean_cache: dict[str, pp.Clean | None] = {}


def cleaned(vid: str):
    if vid not in _clean_cache:
        try:
            _clean_cache[vid] = pp.clean(vid)
        except FileNotFoundError:
            _clean_cache[vid] = None
    return _clean_cache[vid]


def main() -> None:
    global C_STAR, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--cstar", type=float, default=C_STAR)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    C_STAR, OUT = a.cstar, ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    manifest = {r["custom_id"]: r for r in csv.DictReader((B / "manifest.csv").open(encoding="utf-8-sig"))}
    speakers = {r["video_id"]: r for r in csv.DictReader((ROOT / "data/full/video_speakers.csv").open(encoding="utf-8-sig"))}
    recs = load_records()
    print(f"manifest {len(manifest):,} / records {len(recs):,}")

    pairs, calls = [], []
    st = Counter()
    for cid, m in manifest.items():
        r = recs.get(cid)
        row = {
            "custom_id": cid, "video_id": m["video_id"], "source": m["source"], "channel": m["channel"],
            "guest": m["guest"], "upload_date": m["upload_date"], "target": m["target"],
            "target_type": m["target_type"], "ticker": m["ticker"],
        }
        if r is None:
            row["status"] = "no_result"
            st["no_result"] += 1
            pairs.append(row)
            continue
        conf = r.get("min_all_margin")
        d = r["direction"]
        if d in ("up", "down"):
            if conf is None:
                status = "ud_no_conf"
            elif conf >= C_STAR:
                status = "call"
            else:
                status = "ud_below_cstar"
        elif d == "neutral":
            status = "neutral"
        else:
            status = "no_call"
        st[status] += 1
        row.update({
            "status": status, "direction": d, "raw_direction": r["raw_direction"], "horizon": r["horizon"],
            "min_all_margin": conf, "dir_margin": r.get("dir_margin"), "joint_prob": r.get("joint_prob"),
            "via": r["via"], "quote": r["quote"],
        })
        pairs.append(row)
        if status == "call":
            calls.append(row)

    # quote 시각과 콜 날짜
    loc = Counter()
    redated = 0
    for i, c in enumerate(calls):
        vid = c["video_id"]
        cl = cleaned(vid)
        t, kind = pp.locate(cl, c["quote"]) if cl else (None, "no_subs")
        c["t_sec"], c["quote_match"] = t, kind
        loc[kind] += 1
        call_date, date_src = c["upload_date"], "upload"
        sp = speakers.get(vid, {})
        clips = [x for x in (sp.get("absorbed_clips") or "").split(";") if x]
        hits = []
        for clip in clips:
            ccl = cleaned(clip)
            if ccl is None:
                continue
            _, k = pp.locate(ccl, c["quote"])
            if k != "missing" and clip in speakers:
                hits.append((ymd(speakers[clip]["upload_date"]), clip))
        if hits:
            d0, clip0 = min(hits)
            if d0 < call_date:
                call_date, date_src = d0, f"clip:{clip0}"
                redated += 1
        c["call_date"], c["date_src"] = call_date, date_src
        if (i + 1) % 5000 == 0:
            print(f"  located {i + 1:,}/{len(calls):,}")
            _clean_cache.clear()

    OUT.mkdir(parents=True, exist_ok=True)
    pair_cols = ["custom_id", "video_id", "source", "channel", "guest", "upload_date", "target", "target_type",
                 "ticker", "status", "direction", "raw_direction", "horizon", "min_all_margin", "dir_margin",
                 "joint_prob", "via", "quote"]
    with (OUT / "pairs_all.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=pair_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(pairs)
    call_cols = ["custom_id", "video_id", "source", "channel", "guest", "upload_date", "call_date", "date_src",
                 "t_sec", "quote_match", "target", "target_type", "ticker", "direction", "horizon",
                 "min_all_margin", "joint_prob", "quote"]
    calls.sort(key=lambda c: (c["call_date"], c["video_id"], c["t_sec"] if c["t_sec"] is not None else 1e9))
    with (OUT / "calls.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=call_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(calls)

    print("\n[쌍 판정]")
    for k, v in st.most_common():
        print(f"  {k:15s} {v:7,}")
    dirs = Counter(c["direction"] for c in calls)
    print(f"\n[콜] {len(calls):,}건  up {dirs['up']:,} / down {dirs['down']:,}")
    print(f"  영상 {len({c['video_id'] for c in calls}):,}편, 대상 {len({c['target'] for c in calls}):,}개, "
          f"티커 없음 {sum(not c['ticker'] for c in calls):,}건")
    print(f"  유형: {dict(Counter(c['target_type'] for c in calls))}")
    print(f"  source: {dict(Counter(c['source'] for c in calls))}")
    print(f"  quote 매칭: {dict(loc)}")
    print(f"  흡수 클립으로 날짜 앞당김: {redated:,}건")
    print(f"  기간: {calls[0]['call_date']} ~ {calls[-1]['call_date']}")
    print(f"\n저장: {OUT / 'pairs_all.csv'}, {OUT / 'calls.csv'}")


if __name__ == "__main__":
    main()
