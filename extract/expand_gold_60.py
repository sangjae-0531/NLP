"""정답표(Gold Set) 30 -> 60영상 확장 샘플링 스크립트 (2026-11-29).

- 기존 data/gold/backup_30/videos_30.csv(30영상) 및 data/extract_test/sample.csv(20영상)를 모두 제외.
- build_gold.py와 동일한 채널 쿼터(short_market 10, macro_analysis 12, guest_interview 8) 및
  연도 균형(2024:8, 2025:12, 2026:10)으로 신규 30영상을 무작위 층화 추출.
- 라벨을 일절 참조하지 않는 순수 메타데이터 '채널 역배정' 규칙으로 신규 30편의 dev/test를 배정해
  60편 전체에서 22개 채널 전원이 정확히 50:50(1:1 또는 2:2)이 되도록 보장.
- role: BOTH 10영상(독립 kappa용) + A 10영상 + B 10영상.
- row_id: 기존 마지막 번호(G299) 다음인 G300부터 연속 부여.

출력: data/gold/batch2/{videos_batch2.csv, candidates_batch2.csv, label_A_batch2.csv,
                        label_B_batch2.csv, transcripts_batch2.json}
"""
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_gold as bg  # noqa: E402
import preprocess  # noqa: E402

ROOT = bg.ROOT
GOLD = bg.GOLD
BACKUP30 = GOLD / "backup_30"
BATCH2 = GOLD / "batch2"
SEED_B2 = 202611292


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    BATCH2.mkdir(parents=True, exist_ok=True)

    # 1) 기존 30영상 및 대상 그룹 로드
    prev_videos = read_csv(BACKUP30 / "videos_30.csv")
    prev_cands = read_csv(BACKUP30 / "candidates_all.csv")
    prev_vids_set = {v["video_id"] for v in prev_videos}
    max_rid = max(int(r["row_id"][1:]) for r in prev_cands)
    assert len(prev_videos) == 30, f"기존 영상 수 확인 필요: {len(prev_videos)}"

    # 기존 채널별 dev/test 카운트 집계 (채널 역배정용)
    prev_ch_split: dict[str, Counter] = defaultdict(Counter)
    for v in prev_videos:
        prev_ch_split[v["channel"]][v["split"]] += 1

    groups = bg.build_target_groups()
    sel_pats, group_info = bg.compile_group_patterns(groups)

    # 2) 적격 영상 로드 후 기존 30영상 추가 제외
    main_by_ch, guest_by_ch = bg.load_eligible_videos()
    for d in (main_by_ch, guest_by_ch):
        for ch in list(d):
            d[ch] = [v for v in d[ch] if v["video_id"] not in prev_vids_set]

    # 3) 신규 30영상 층화 추출 (build_gold.py와 동일 로직, 다른 시드)
    rng = random.Random(SEED_B2)
    year_pool = ["2024"] * 8 + ["2025"] * 12 + ["2026"] * 10
    rng.shuffle(year_pool)
    yr_idx = 0

    picked: list[dict] = []
    for stratum, ch_quotas in bg.STRATA_QUOTAS.items():
        src = guest_by_ch if stratum == "guest_interview" else main_by_ch
        for ch, k in ch_quotas:
            pool = list(src[ch])
            chosen_for_ch = []
            for _ in range(k):
                target_yr = year_pool[yr_idx]
                yr_idx += 1
                yr_cands = [v for v in pool if v["year"] == target_yr and v not in chosen_for_ch]
                if not yr_cands:
                    yr_cands = [v for v in pool if v not in chosen_for_ch]
                rng.shuffle(yr_cands)
                sel = None
                for cand in yr_cands:
                    try:
                        c = preprocess.clean(cand["video_id"])
                        if len(c.text) >= 300:
                            found = bg.find_groups(c.text, sel_pats)
                            sel = {**cand, "n_candidates": len(found), "text_chars": len(c.text)}
                            break
                    except Exception:
                        continue
                assert sel is not None, f"신규 적합 영상 없음: {ch}"
                chosen_for_ch.append(sel)
                picked.append({**sel, "stratum": stratum})

    # 4) 순수 메타데이터 '채널 역배정'으로 dev/test 고정 (라벨 미참조)
    by_ch_new: dict[str, list[dict]] = defaultdict(list)
    for v in picked:
        by_ch_new[v["channel"]].append(v)

    tie_flip = 0
    for ch, vids in sorted(by_ch_new.items()):
        k = len(vids)
        d0 = prev_ch_split[ch]["dev"]
        t0 = prev_ch_split[ch]["test"]
        assert d0 + t0 == k, f"채널 쿼터 불일치: {ch} ({d0}+{t0} != {k})"
        need_dev = t0   # 기존 test 수만큼 신규에서 dev
        need_test = d0  # 기존 dev 수만큼 신규에서 test
        if need_dev == k:
            for v in vids:
                v["split"] = "dev"
        elif need_test == k:
            for v in vids:
                v["split"] = "test"
        else:
            # 기존 1:1 채널(k=2) → 후보 수 균형을 위해 번갈아 1 dev / 1 test 배정
            vids_sorted = sorted(vids, key=lambda x: (-x["n_candidates"], x["video_id"]))
            if tie_flip % 2 == 0:
                vids_sorted[0]["split"] = "dev"
                vids_sorted[1]["split"] = "test"
            else:
                vids_sorted[0]["split"] = "test"
                vids_sorted[1]["split"] = "dev"
            tie_flip += 1

    # 60편 전체 채널 50:50 완전 검증
    comb_ch_split: dict[str, Counter] = defaultdict(Counter)
    for v in prev_videos:
        comb_ch_split[v["channel"]][v["split"]] += 1
    for v in picked:
        comb_ch_split[v["channel"]][v["split"]] += 1
    for ch, cnt in sorted(comb_ch_split.items()):
        assert cnt["dev"] == cnt["test"], f"채널 50:50 위배: {ch} -> {dict(cnt)}"
    assert Counter(v["split"] for v in picked) == Counter({"dev": 15, "test": 15})

    # 5) role 배정: BOTH 10영상 (3/4/3) + A 10영상 (4/4/2) + B 10영상 (3/4/3)
    both_quotas = {"short_market": 3, "macro_analysis": 4, "guest_interview": 3}
    a_quotas = {"short_market": 4, "macro_analysis": 4, "guest_interview": 2}
    by_st = defaultdict(list)
    for v in picked:
        by_st[v["stratum"]].append(v)

    final_videos: list[dict] = []
    tot_a, tot_b = 0, 0
    for st in ("short_market", "macro_analysis", "guest_interview"):
        vids = sorted(by_st[st], key=lambda x: (-x["n_candidates"], x["video_id"]))
        nb = both_quotas[st]
        both_idxs = [round(i * (len(vids) - 1) / max(1, nb)) for i in range(nb)]
        both_set = set()
        for idx in both_idxs:
            while idx in both_set:
                idx = (idx + 1) % len(vids)
            both_set.add(idx)
        for i in sorted(both_set):
            vids[i]["role"] = "BOTH"

        solo = [vids[i] for i in range(len(vids)) if i not in both_set]
        need_a = a_quotas[st]
        need_b = len(solo) - need_a
        a_cnt = b_cnt = 0
        for v in solo:
            if a_cnt < need_a and (b_cnt >= need_b or tot_a <= tot_b):
                v["role"] = "A"
                a_cnt += 1
                tot_a += v["n_candidates"]
            else:
                v["role"] = "B"
                b_cnt += 1
                tot_b += v["n_candidates"]

        for v in vids:
            v["track_b_recall"] = 0
            final_videos.append(v)

    role_order = {"BOTH": 1, "A": 2, "B": 3}
    final_videos.sort(key=lambda v: (role_order[v["role"]], v["stratum"], v["upload_date"], v["video_id"]))

    # 6) 후보 발췌 및 전체 자막 생성 (row_id는 G300부터 연속)
    candidates: list[dict] = []
    transcripts_b2: dict[str, dict] = {}
    row_id = max_rid

    for v in final_videos:
        vid = v["video_id"]
        c = preprocess.clean(vid)
        paras = bg.paragraph_index(c)
        found = bg.find_groups(c.text, sel_pats)
        order = sorted(found, key=lambda g: found[g][0][0])
        v["n_candidates"] = len(order)
        v["text_chars"] = len(c.text)

        full_txt = bg.fmt_full_transcript(paras)
        transcripts_b2[vid] = {
            "video_id": vid,
            "channel": v["channel"],
            "guest": v["guest"],
            "upload_date": f"{v['upload_date'][:4]}-{v['upload_date'][4:6]}-{v['upload_date'][6:]}",
            "duration_min": v["duration_min"],
            "title": v["title"],
            "full_text": full_txt,
        }

        for gname in order:
            row_id += 1
            hits = found[gname]
            snippet, hit_times, truncated = bg.build_snippet(paras, hits)
            surfs = list(dict.fromkeys(s for _, _, s in hits))
            gi = group_info[gname]
            candidates.append({
                "row_id": f"G{row_id:03d}",
                "video_id": vid,
                "split": v["split"],
                "role": v["role"],
                "stratum": v["stratum"],
                "channel": v["channel"],
                "guest": v["guest"],
                "upload_date": f"{v['upload_date'][:4]}-{v['upload_date'][4:6]}-{v['upload_date'][6:]}",
                "duration_min": v["duration_min"],
                "title": v["title"],
                "target": gname,
                "target_type": gi["target_type"],
                "ticker": gi["ticker"],
                "direction_note": gi["direction_note"],
                "n_mentions": len(hits),
                "matched_surfaces": ", ".join(surfs[:8]),
                "hit_times": ", ".join(hit_times[:10]),
                "truncated": int(truncated),
                "snippet": snippet,
                "label": "",
                "horizon": "",
                "conditional": "",
                "none_reason": "",
                "note": "",
            })

    bg.write_csv(
        BATCH2 / "videos_batch2.csv",
        final_videos,
        ["video_id", "split", "role", "stratum", "channel", "guest", "upload_date", "year",
         "duration_min", "text_chars", "n_candidates", "track_b_recall", "title"],
    )
    all_cols = [
        "row_id", "video_id", "split", "role", "stratum", "channel", "guest", "upload_date",
        "duration_min", "title", "target", "target_type", "ticker", "direction_note",
        "n_mentions", "matched_surfaces", "hit_times", "truncated", "snippet",
        "label", "horizon", "conditional", "none_reason", "note",
    ]
    label_cols = [
        "row_id", "video_id", "channel", "guest", "upload_date", "duration_min", "title",
        "target", "target_type", "direction_note", "n_mentions", "hit_times", "snippet",
        "label", "horizon", "conditional", "none_reason", "note",
    ]
    a_rows = [r for r in candidates if r["role"] in ("BOTH", "A")]
    b_rows = [r for r in candidates if r["role"] in ("BOTH", "B")]

    bg.write_csv(BATCH2 / "candidates_batch2.csv", candidates, all_cols)
    bg.write_csv(BATCH2 / "label_A_batch2.csv", a_rows, label_cols)
    bg.write_csv(BATCH2 / "label_B_batch2.csv", b_rows, label_cols)
    (BATCH2 / "transcripts_batch2.json").write_text(
        json.dumps(transcripts_b2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[Batch 2] 신규 30영상 추출 완료 (row_id: G{max_rid+1:03d}..G{row_id:03d}, 총 {len(candidates)}행)")
    print("  연도 분포:", dict(sorted(Counter(v["year"] for v in final_videos).items())))
    print("  split 분포:", dict(Counter(v["split"] for v in final_videos)))
    print("  role 분포:", dict(Counter(v["role"] for v in final_videos)))
    print("  후보 수 split별:", dict(Counter(r["split"] for r in candidates)))
    print(f"  label_A_batch2: {len(a_rows)}행 (BOTH {sum(r['role']=='BOTH' for r in a_rows)} + A {sum(r['role']=='A' for r in a_rows)})")
    print(f"  label_B_batch2: {len(b_rows)}행 (BOTH {sum(r['role']=='BOTH' for r in b_rows)} + B {sum(r['role']=='B' for r in b_rows)})")
    print(f"  60영상 통합 채널 50:50 검증 통과 ({len(comb_ch_split)}개 채널 전원 dev==test)")


if __name__ == "__main__":
    main()
