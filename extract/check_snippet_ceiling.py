"""2단계 발췌문 재현율 상한(근사치) 및 토큰·비용 추정 재현 스크립트.

측정 방법 (근사치 주의):
- gold_master.csv의 note 컬럼에 기록된 근거 타임스탬프([mm:ss]) 중 하나 이상이
  발췌문 내 문단 타임스탬프와 일치(또는 문단 시작 시각 기준 35초 이내)하는 비율로
  발췌 창의 재현율 상한을 근사한다.
- 비용은 cost_log.csv의 v5(dev) 실측 토큰/글자 비율(o200k)을 이용해
  캐시 0%(상한)와 캐시 100%(이상적 하한)를 함께 보고한다.

사용: python3 extract/check_snippet_ceiling.py [--split dev]
"""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_gold as bg  # noqa: E402
import eval_gold as eg  # noqa: E402
import preprocess  # noqa: E402

ROOT = bg.ROOT
TS_RE = re.compile(r"\[(\d{2}:\d{2})(?:[~-]\d{2}:\d{2})?\]")


def ts_to_sec(ts: str) -> int:
    m, s = ts.split(":")
    return int(m) * 60 + int(s)


def empirical_tok_per_char(dev_vids: set[str]) -> float:
    cost_path = ROOT / "data" / "extract_test" / "cost_log.csv"
    vids_60 = {r["video_id"]: int(r["text_chars"]) for r in eg.read_csv(ROOT / "data/gold/videos_60.csv")}
    if cost_path.exists():
        rows = [
            r for r in eg.read_csv(cost_path)
            if r.get("prompt_version") == "v5" and r.get("run") == "gpt-4.1-mini_t0" and r.get("video_id") in dev_vids
        ]
        if rows:
            v5_in = sum(int(r["prompt_tokens"]) for r in rows)
            v5_chars = sum(vids_60[r["video_id"]] for r in rows if r["video_id"] in vids_60)
            if v5_chars > 0:
                return (v5_in - 1500 * len(rows)) / v5_chars
    return 0.600


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    args = ap.parse_args()

    gold = eg.read_csv(ROOT / "data/gold/gold_master.csv")
    if args.split != "all":
        gold = [r for r in gold if r["split"] == args.split]

    # (video_id, target) 고유 쌍 정리
    by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in gold:
        by_pair[(r["video_id"], r["target"])].append(r)

    groups = bg.build_target_groups()
    sel_pats, _ = bg.compile_group_patterns(groups)
    preprocess.SUBS = ROOT / "data/full/subs"

    vids = sorted({r["video_id"] for r in gold})
    paras_by_v, hits_by_v = {}, {}
    for vid in vids:
        c = preprocess.clean(vid)
        paras_by_v[vid] = bg.paragraph_index(c)
        hits_by_v[vid] = bg.find_groups(c.text, sel_pats)

    dev_vids = {r["video_id"] for r in eg.read_csv(ROOT / "data/gold/videos_60.csv") if r["split"] == "dev"}
    tpc = empirical_tok_per_char(dev_vids)
    n_pairs = len(by_pair)
    n_calls = sum(1 for rs in by_pair.values() if any(r["label"] in ("up", "down") for r in rs))
    print(f"=== 발췌 재현율 상한(타임스탬프 근사) & 비용 추정 [split={args.split}, 쌍={n_pairs}, 정답 콜={n_calls}, tok/char={tpc:.3f}] ===")

    sys_tok, meta_tok, out_tok = 1200, 120, 90
    configs = [
        ("current (b=1, a=2, max=3500)", 1, 2, 3500),
        ("medium  (b=2, a=3, max=5000)", 2, 3, 5000),
        ("wide    (b=2, a=4, max=6500)", 2, 4, 6500),
        ("full    (전체 자막)", 999, 999, 999999),
    ]
    for name, bef, aft, maxc in configs:
        bg.SNIPPET_MAX_CHARS = maxc
        exact_ok = near_ok = trunc_cnt = total_chars = 0
        for (vid, tgt), rs in by_pair.items():
            paras = paras_by_v[vid]
            hits = hits_by_v[vid].get(tgt, [])
            if bef >= 999:
                snip, tr = bg.fmt_full_transcript(paras), False
            else:
                snip, _, tr = bg.build_snippet(paras, hits, before=bef, after=aft)
            total_chars += len(snip)
            trunc_cnt += int(tr)

            call_rows = [r for r in rs if r["label"] in ("up", "down")]
            if call_rows:
                snip_ts = [ts_to_sec(m.group(1)) for m in TS_RE.finditer(snip)]
                note_ts = [ts_to_sec(m.group(1)) for r in call_rows for m in TS_RE.finditer(r["note"])]
                if not note_ts:
                    exact_ok += 1
                    near_ok += 1
                else:
                    if any(t in snip_ts for t in note_ts):
                        exact_ok += 1
                    if snip_ts and any(min(abs(t - st) for st in snip_ts) <= 35 for t in note_ts):
                        near_ok += 1

        # gpt-4.1-mini 단가: 입력 $0.40/1M, 캐시 입력 $0.10/1M, 출력 $1.60/1M
        snip_toks = total_chars * tpc
        tot_in_nocache = snip_toks + (sys_tok + meta_tok) * n_pairs
        usd_nocache = (tot_in_nocache * 0.40 + out_tok * n_pairs * 1.60) / 1e6

        if bef >= 999:
            first_in = sum(len(bg.fmt_full_transcript(paras_by_v[v])) * tpc for v in vids) + sys_tok + meta_tok * n_pairs
            cached_in = (snip_toks - sum(len(bg.fmt_full_transcript(paras_by_v[v])) * tpc for v in vids)) + sys_tok * (n_pairs - 1)
        else:
            first_in = snip_toks + sys_tok + meta_tok * n_pairs
            cached_in = sys_tok * (n_pairs - 1)
        usd_ideal_cache = (first_in * 0.40 + cached_in * 0.10 + out_tok * n_pairs * 1.60) / 1e6

        print(
            f"  {name:30s} | 포함(35s내)={near_ok:2d}/{n_calls} ({near_ok/max(1,n_calls):5.1%}) "
            f"| 중략={trunc_cnt:3d}/{n_pairs} | 평균={total_chars/n_pairs:6.0f}자 "
            f"| 비용(캐시0%→100%): ${usd_nocache:.3f} → ${usd_ideal_cache:.3f}"
        )


if __name__ == "__main__":
    main()
