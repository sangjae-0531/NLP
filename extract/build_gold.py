"""정답표(Gold Set) 구축 스크립트 (2026-11-29).

1. data/prices/tickers.csv + data/lexicon/target_df_full.csv →
   중복 티커·인용 전용 IB를 정리한 핵심 자산 그룹 테이블 (data/gold/target_groups.csv)
2. data/full (meta_main.tsv, meta_guest.tsv, subs) →
   기존 sample.csv를 제외하고 채널 유형·연도별로 층화 추출한 30개 영상 (data/gold/videos_30.csv)
   - Dev 15개 / Test 15개 균등 분할
   - 2인 라벨링 배정: calibration(3영상) + 독립 중복 kappa용(7영상) + A 단독(10영상) + B 단독(10영상)
   - 트랙 B 사전 리콜 체크용 6개 영상(그룹별 2개) 선정 + 전체 자막 텍스트 저장
3. 30개 영상에서 핵심 자산 그룹(strict 표기) 후보를 추출해 앞 1문단 + 해당 문단 + 뒤 2문단 발췌:
   - data/gold/candidates_all.csv (마스터 메타 포함)
   - data/gold/label_calibration.csv (둘이 같이 맞추는 캘리브레이션 시트)
   - data/gold/label_A.csv, data/gold/label_B.csv (독립 라벨링 시트, split/assignee 블라인드)
   - data/gold/track_b_recall.csv + data/gold/track_b_transcripts/*.txt
   - data/gold/transcripts_30.json (HTML 라벨러에서 '전체 자막 보기'용)

사용: python3 extract/build_gold.py
"""
import csv
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import lexicon  # noqa: E402
import preprocess  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
FULL = ROOT / "data" / "full"
LEX = ROOT / "data" / "lexicon"
PRICES = ROOT / "data" / "prices"
GOLD = ROOT / "data" / "gold"
preprocess.SUBS = FULL / "subs"

SEED = 20261129
TOP_N_GROUPS = 70
SNIPPET_MAX_CHARS = 3500

# ── 1. 동일 티커·중복 자산 통합 규칙 ───────────────────────────────────
# group_name -> (대표 canonical, 합칠 canonical 목록, 방향 메모)
MERGE_GROUPS: dict[str, tuple[str, list[str], str]] = {
    "미국 증시(S&P500)": (
        "S&P500",
        ["미국 증시", "S&P500"],
        "지수 상승/매수=up, 하락/매도=down",
    ),
    "코스피(한국 증시)": (
        "코스피",
        ["코스피", "한국 증시", "EWY"],
        "지수 상승/매수=up, 하락/매도=down",
    ),
    "나스닥": (
        "나스닥",
        ["나스닥", "나스닥100", "QQQ", "TQQQ", "QLD"],
        "지수 상승/매수=up, 하락/매도=down",
    ),
    "필라델피아 반도체지수": (
        "필라델피아 반도체지수",
        ["필라델피아 반도체지수", "SOXX", "SOXL"],
        "지수 상승/매수=up, 하락/매도=down",
    ),
    "반도체": (
        "반도체",
        ["반도체", "반도체 장비·소부장", "SMH"],
        "주가/업종 상승·매수=up (단순 업황·수요 설명만 있으면 none)",
    ),
    "메모리 반도체(삼전·하이닉스)": (
        "메모리 반도체",
        ["메모리 반도체", "삼성전자+SK하이닉스"],
        "삼전+하이닉스 묶음 또는 메모리 주가 상승·매수=up (D램/HBM 제품 업황만이면 none)",
    ),
    "원/달러 환율": (
        "원/달러 환율",
        ["원/달러 환율", "원화"],
        "숫자 기준: 환율 상승(원화 약세)=up, 환율 하락(원화 강세)=down",
    ),
    "미국 국채금리": (
        "미국 국채금리",
        ["미국 국채금리", "시장금리"],
        "숫자 기준: 금리 상승=up, 금리 하락=down (채권 가격과 반대)",
    ),
    "채권": (
        "채권",
        ["채권", "TLT"],
        "가격 기준: 채권 가격 상승(금리 하락)=up, 채권 가격 하락(금리 상승)=down",
    ),
    "비트코인(암호화폐)": (
        "비트코인",
        ["비트코인", "암호화폐 전체"],
        "가격 상승/매수=up, 하락/매도=down",
    ),
    "바이오·제약": (
        "바이오·제약",
        ["바이오·제약", "XBI"],
        "주가/업종 상승·매수=up (단순 임상·사업 설명만이면 none)",
    ),
}

# 개별 자산별 방향 안내 메모 (혼동하기 쉬운 FX·금리·변동성 등)
EXTRA_NOTES: dict[str, str] = {
    "달러인덱스": "숫자 기준: 달러 강세(인덱스 상승)=up, 달러 약세=down",
    "엔화": "엔화 가치 기준: 엔화 강세(엔/달러 하락)=up, 엔화 약세=down",
    "VIX": "숫자 기준: 변동성(공포지수) 상승=up, 하락=down",
    "원유": "유가 상승=up, 하락=down",
    "금": "금값 상승=up, 하락=down",
    "구리": "구리 가격 상승=up, 하락=down",
    "천연가스": "천연가스 가격 상승=up, 하락=down",
}

# 증권사 리포트 인용 주체(거의 100% none) 및 티커 충돌/모호 프록시 제외
EXCLUDE_TARGETS: set[str] = {
    "JP모건", "골드만삭스", "모건스탠리", "뱅크오브아메리카", "씨티그룹", "웰스파고",
    "대형주", "중소형주", "파운드리", "원자재",
}

# ── 2. 층화 추출 채널 구성 (총 30개 = 10 + 12 + 8) ─────────────────────
STRATA_QUOTAS: dict[str, list[tuple[str, int]]] = {
    "short_market": [
        ("AP투자연구소 김용재소장", 2),
        ("오선의 미국 증시 라이브", 2),
        ("와조스키", 2),
        ("가치남TV", 2),
        ("웅덩이매매법 디벨롭몽 - 미국주식", 1),
        ("월텍남 - 월스트리트 테크남", 1),
    ],
    "macro_analysis": [
        ("경제 읽어주는 남자(김광석TV)", 2),
        ("이효석아카데미", 2),
        ("Jun's economy lab", 2),
        ("경제왕 김피비", 2),
        ("소수몽키", 1),
        ("내일은 투자왕 - 김단테", 1),
        ("수페TV", 1),
        ("달팽이주식", 1),
    ],
    "guest_interview": [
        ("815Money talk", 1),
        ("경제 원탑", 1),
        ("신사임당", 1),
        ("김작가 TV", 1),
        ("달란트투자", 1),
        ("삼프로TV 3PROTV", 1),
        ("E트렌드", 1),
        ("와이스트릿 - 지식과 자산의 복리효과", 1),
    ],
}


def build_target_groups() -> list[dict]:
    df_map = {
        r["canonical"]: r
        for r in csv.DictReader(open(LEX / "target_df_full.csv", encoding="utf-8-sig"))
    }
    tk_map = {
        r["canonical"]: r
        for r in csv.DictReader(open(PRICES / "tickers.csv", encoding="utf-8-sig"))
        if r["ticker"] and r["kind"] != "none"
    }

    consumed = set(EXCLUDE_TARGETS)
    groups: list[dict] = []

    # 1) 명시적 통합 그룹
    for gname, (rep, members, note) in MERGE_GROUPS.items():
        valid_members = [m for m in members if m in df_map]
        consumed.update(valid_members)
        tr = tk_map[rep]
        df_sum = sum(int(df_map[m]["df"]) for m in valid_members)
        mentions_sum = sum(int(df_map[m]["mentions"]) for m in valid_members)
        groups.append({
            "group": gname,
            "target_type": tr["target_type"],
            "ticker": tr["ticker"],
            "sign": tr["sign"],
            "kind": tr["kind"],
            "members": "|".join(valid_members),
            "df_sum": df_sum,
            "mentions_sum": mentions_sum,
            "direction_note": note,
        })

    # 2) 나머지 단독 자산
    used_tickers = {g["ticker"] for g in groups}
    singles = []
    for canon, tr in tk_map.items():
        if canon in consumed or canon not in df_map:
            continue
        if tr["target_type"] in ("etf_kr",):
            continue
        df_val = int(df_map[canon]["df"])
        if df_val <= 0:
            continue
        singles.append((df_val, canon, tr))
    singles.sort(key=lambda x: -x[0])

    for df_val, canon, tr in singles:
        if tr["ticker"] in used_tickers:
            continue  # 티커 중복 방지
        used_tickers.add(tr["ticker"])
        default_note = (
            "주가 상승/매수=up, 하락/매도=down (단순 사업·실적 설명만이면 none)"
            if tr["target_type"] in ("stock", "sector")
            else "가격/지수 상승=up, 하락=down"
        )
        groups.append({
            "group": canon,
            "target_type": tr["target_type"],
            "ticker": tr["ticker"],
            "sign": tr["sign"],
            "kind": tr["kind"],
            "members": canon,
            "df_sum": df_val,
            "mentions_sum": int(df_map[canon]["mentions"]),
            "direction_note": EXTRA_NOTES.get(canon, default_note),
        })

    groups.sort(key=lambda g: -g["df_sum"])
    selected = groups[:TOP_N_GROUPS]
    for rank, g in enumerate(selected, 1):
        g["rank"] = rank

    # 티커 유일성 검증
    tks = [g["ticker"] for g in selected]
    assert len(tks) == len(set(tks)), "중복 티커가 남아 있습니다!"
    return selected


def compile_group_patterns(groups: list[dict]) -> tuple[list[tuple[re.Pattern, dict, str]], dict[str, dict]]:
    """선택된 70개 그룹에 속한 strict 표기(needs_context=0) 정규식만 컴파일한다 (초고속)."""
    member_to_group: dict[str, str] = {}
    group_info: dict[str, dict] = {}
    for g in groups:
        group_info[g["group"]] = g
        for m in g["members"].split("|"):
            member_to_group[m] = g["group"]

    all_pats = lexicon.load(include_context=False)
    sel_pats = []
    for pat, row in all_pats:
        if row["target_type"] == "etf_kr":
            continue
        gname = member_to_group.get(row["canonical"])
        if gname:
            sel_pats.append((pat, row, gname))
    return sel_pats, group_info


def find_groups(text: str, sel_pats: list[tuple[re.Pattern, dict, str]]) -> dict[str, list[tuple[int, int, str]]]:
    """자막에서 그룹별 (start, end, matched_text) 목록을 반환 (긴 표기 우선, 겹침 제거)."""
    taken = [False] * (len(text) + 1)
    out: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for pat, row, gname in sel_pats:
        for m in pat.finditer(text):
            if any(taken[m.start():m.end()]):
                continue
            for i in range(m.start(), m.end()):
                taken[i] = True
            out[gname].append((m.start(), m.end(), m.group(0)))
    for gname in out:
        out[gname].sort(key=lambda x: x[0])
    return dict(out)


def load_eligible_videos() -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    subs = {p.name.split(".")[0] for p in preprocess.SUBS.glob("*.json3")}
    sample_vids = {
        r["video_id"]
        for r in csv.DictReader(open(ROOT / "data" / "extract_test" / "sample.csv", encoding="utf-8-sig"))
    }
    guests_map = {
        r["video_id"]: r
        for r in csv.DictReader(open(FULL / "guests_by_video.csv", encoding="utf-8-sig"))
    }

    def read_meta(path: Path, is_guest: bool) -> dict[str, list[dict]]:
        by_ch: dict[str, list[dict]] = defaultdict(list)
        seen = set()
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            vid, cid, ch, dt, dur_s, live, title = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
            if vid in seen or vid not in subs or vid in sample_vids:
                continue
            try:
                dur = float(dur_s)
            except ValueError:
                continue
            if dur < 60 or dt[:4] not in ("2024", "2025", "2026"):
                continue
            guest = ""
            if is_guest:
                g = guests_map.get(vid)
                if not g or g.get("n_guests") != "1":
                    continue
                guest = g["guests"]
            seen.add(vid)
            by_ch[ch].append({
                "video_id": vid,
                "channel": ch,
                "guest": guest,
                "upload_date": dt,
                "year": dt[:4],
                "duration_sec": int(dur),
                "duration_min": round(dur / 60, 1),
                "title": title,
            })
        for ch in by_ch:
            by_ch[ch].sort(key=lambda x: x["video_id"])
        return by_ch

    return read_meta(FULL / "meta_main.tsv", False), read_meta(FULL / "meta_guest.tsv", True)


def sample_30_videos(main_by_ch: dict, guest_by_ch: dict, sel_pats: list) -> list[dict]:
    rng = random.Random(SEED)
    # 30개 영상의 연도 균형 목표 (2024: 8, 2025: 12, 2026: 10)
    year_pool = ["2024"] * 8 + ["2025"] * 12 + ["2026"] * 10
    rng.shuffle(year_pool)
    yr_idx = 0

    picked: list[dict] = []
    for stratum, ch_quotas in STRATA_QUOTAS.items():
        src = guest_by_ch if stratum == "guest_interview" else main_by_ch
        for ch, k in ch_quotas:
            pool = list(src[ch])
            chosen_for_ch = []
            for _ in range(k):
                target_yr = year_pool[yr_idx]
                yr_idx += 1
                yr_pool_cands = [v for v in pool if v["year"] == target_yr and v not in chosen_for_ch]
                if not yr_pool_cands:
                    yr_pool_cands = [v for v in pool if v not in chosen_for_ch]
                rng.shuffle(yr_pool_cands)
                sel = None
                for cand in yr_pool_cands:
                    try:
                        c = preprocess.clean(cand["video_id"])
                        if len(c.text) >= 300:
                            found = find_groups(c.text, sel_pats)
                            sel = {**cand, "n_candidates": len(found), "text_chars": len(c.text)}
                            break
                    except Exception:
                        continue
                assert sel is not None, f"적합한 영상 없음: {ch}"
                chosen_for_ch.append(sel)
                picked.append({**sel, "stratum": stratum})

    # 후보 수 균형 배정:
    # - BOTH_CAL (3영상, 그룹별 1개): 6~12 후보대 영상 선택 → 합계 ~20~28행 (20분 캘리브레이션 적정량)
    # - BOTH (7영상, 독립 kappa용): 그룹별 2/3/2개 → 합계 ~70~85행
    # - A (10영상) / B (10영상): 후보 수 합이 거의 같도록 균등 배정
    # - split: dev 15개 / test 15개 균등 분할 (BOTH_CAL은 dev에 배치)
    both_quotas = {"short_market": 2, "macro_analysis": 3, "guest_interview": 2}
    a_quotas = {"short_market": 4, "macro_analysis": 4, "guest_interview": 2}
    dev_quotas = {"short_market": 5, "macro_analysis": 6, "guest_interview": 4}

    by_st = defaultdict(list)
    for v in picked:
        by_st[v["stratum"]].append(v)

    final_videos: list[dict] = []
    tot_a, tot_b = 0, 0

    for st in ("short_market", "macro_analysis", "guest_interview"):
        vids = list(by_st[st])
        # 1) calibration 1개: 후보 수가 8에 가장 가까운 영상 (최소 4 이상)
        cal_v = min(vids, key=lambda x: (x["n_candidates"] < 4, abs(x["n_candidates"] - 8), x["video_id"]))
        cal_v["role"] = "BOTH_CAL"
        cal_v["split"] = "dev"
        rem = [v for v in vids if v is not cal_v]

        # 2) 독립 BOTH: 후보 수 내림차순·중간 고르게 섞어 kappa 표본 확보
        rem.sort(key=lambda x: (-x["n_candidates"], x["video_id"]))
        # 상위 + 중간에서 고르게 선택
        nb = both_quotas[st]
        both_idxs = [round(i * (len(rem) - 1) / max(1, nb)) for i in range(nb)]
        both_set = set()
        for idx in both_idxs:
            while idx in both_set:
                idx = (idx + 1) % len(rem)
            both_set.add(idx)
        both_vids = [rem[i] for i in sorted(both_set)]
        for i, v in enumerate(both_vids):
            v["role"] = "BOTH"
            v["split"] = "dev" if i % 2 == 0 else "test"

        # 3) 나머지 A/B 균등 배정 (전체 누적 후보 수 균형)
        solo_vids = [rem[i] for i in range(len(rem)) if i not in both_set]
        solo_vids.sort(key=lambda x: (-x["n_candidates"], x["video_id"]))
        need_a = a_quotas[st]
        need_b = len(solo_vids) - need_a
        a_list, b_list = [], []
        for v in solo_vids:
            if len(a_list) < need_a and (len(b_list) >= need_b or tot_a <= tot_b):
                v["role"] = "A"
                a_list.append(v)
                tot_a += v["n_candidates"]
            else:
                v["role"] = "B"
                b_list.append(v)
                tot_b += v["n_candidates"]

        # dev/test 맞추기 (cal_v=1 dev, both_vids 일부 dev)
        dev_used = 1 + sum(v["split"] == "dev" for v in both_vids)
        need_dev = dev_quotas[st] - dev_used
        # solo_vids를 후보 수 순으로 번갈아 dev/test 배정
        for i, v in enumerate(solo_vids):
            if need_dev > 0 and (i % 2 == 0 or len(solo_vids) - i <= need_dev):
                v["split"] = "dev"
                need_dev -= 1
            else:
                v["split"] = "test"

        for v in vids:
            v["track_b_recall"] = 0
            final_videos.append(v)

    # 트랙 B(사전 누락 콜 전수 체크) 6개 영상: 각 그룹에서 중간 길이 2개씩
    for st in ("short_market", "macro_analysis", "guest_interview"):
        st_vids = sorted([v for v in final_videos if v["stratum"] == st], key=lambda x: x["duration_sec"])
        mid = st_vids[max(0, len(st_vids) // 4): max(2, (3 * len(st_vids)) // 4)]
        for v in mid[:2]:
            v["track_b_recall"] = 1

    role_order = {"BOTH_CAL": 0, "BOTH": 1, "A": 2, "B": 3}
    final_videos.sort(key=lambda v: (role_order[v["role"]], v["stratum"], v["upload_date"], v["video_id"]))
    return final_videos


def paragraph_index(c: preprocess.Clean) -> list[tuple[int, int, str, str]]:
    """c.text를 문단별로 나누고 각 문단의 (start_char, end_char, mm:ss, text)를 반환."""
    paras = []
    pos = 0
    w_idx = 0
    n_words = len(c.words)
    for raw_p in c.text.split("\n"):
        start = pos
        end = pos + len(raw_p)
        # 문단 시작 위치 이후 첫 단어의 시각
        while w_idx < n_words and c.words[w_idx][0] < start:
            w_idx += 1
        t_ms = c.words[w_idx][1] if w_idx < n_words else (c.words[-1][1] if c.words else 0)
        t_s = t_ms // 1000
        ts = f"{t_s // 60:02d}:{t_s % 60:02d}"
        paras.append((start, end, ts, raw_p))
        pos = end + 1
    return paras


def highlight_para(para_text: str, para_start: int, hits: list[tuple[int, int, str]]) -> str:
    """문단 안의 해당 대상 표기를 «표기»로 강조한다."""
    local = [(s - para_start, e - para_start) for s, e, _ in hits if para_start <= s < para_start + len(para_text)]
    if not local:
        return para_text
    out = []
    cur = 0
    for s, e in sorted(local):
        if s < cur:
            continue
        out.append(para_text[cur:s])
        out.append(f"«{para_text[s:e]}»")
        cur = e
    out.append(para_text[cur:])
    return "".join(out)


def build_snippet(
    paras: list[tuple[int, int, str, str]],
    hits: list[tuple[int, int, str]],
    before: int = 1,
    after: int = 2,
) -> tuple[str, list[str], bool]:
    """등장 문단 기준 [앞 before, 뒤 after] 병합 발췌 + 타임스탬프 목록 + 생략 여부."""
    n = len(paras)
    hit_p_counts = Counter()
    for s, _, _ in hits:
        for idx, (ps, pe, _, _) in enumerate(paras):
            if ps <= s <= pe:
                hit_p_counts[idx] += 1
                break

    ivs = sorted((max(0, pi - before), min(n - 1, pi + after)) for pi in hit_p_counts)
    merged: list[tuple[int, int]] = []
    for a, b in ivs:
        if merged and a <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    # 블록별 텍스트와 언급 밀도 계산
    blocks = []
    for a, b in merged:
        lines = []
        for idx in range(a, b + 1):
            ps, _, ts, ptxt = paras[idx]
            lines.append(f"[{ts}] {highlight_para(ptxt, ps, hits)}")
        btxt = "\n".join(lines)
        score = sum(hit_p_counts[idx] for idx in range(a, b + 1))
        blocks.append((a, b, score, btxt))

    # 길이 상한(SNIPPET_MAX_CHARS) 적용: 초과 시 첫 블록 + 마지막 블록 + 언급 밀도 높은 순 유지
    total_len = sum(len(x[3]) for x in blocks)
    truncated = False
    if total_len > SNIPPET_MAX_CHARS and len(blocks) > 1:
        truncated = True
        keep = {0, len(blocks) - 1}
        budget = len(blocks[0][3]) + len(blocks[-1][3])
        mid_idxs = sorted(range(1, len(blocks) - 1), key=lambda i: -blocks[i][2])
        for i in mid_idxs:
            if budget + len(blocks[i][3]) <= SNIPPET_MAX_CHARS:
                keep.add(i)
                budget += len(blocks[i][3])
        kept = [blocks[i] for i in sorted(keep)]
        parts = []
        prev_i = None
        for idx_in_all in sorted(keep):
            if prev_i is not None and idx_in_all > prev_i + 1:
                parts.append("... (중략 — 전체 자막 보기로 확인) ...")
            parts.append(blocks[idx_in_all][3])
            prev_i = idx_in_all
        snippet = "\n---\n".join(parts)
    else:
        snippet = "\n---\n".join(x[3] for x in blocks)
        if len(snippet) > SNIPPET_MAX_CHARS + 1200:
            truncated = True
            snippet = snippet[:SNIPPET_MAX_CHARS + 800] + "\n... (이하 생략 — 전체 자막 보기로 확인) ..."

    hit_times = [paras[pi][2] for pi in sorted(hit_p_counts)]
    return snippet, hit_times, truncated


def fmt_full_transcript(paras: list[tuple[int, int, str, str]]) -> str:
    return "\n\n".join(f"[{ts}] {ptxt}" for _, _, ts, ptxt in paras)


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    GOLD.mkdir(parents=True, exist_ok=True)

    # 1) 핵심 자산 그룹 테이블
    groups = build_target_groups()
    write_csv(
        GOLD / "target_groups.csv",
        groups,
        ["rank", "group", "target_type", "ticker", "sign", "kind", "df_sum", "mentions_sum", "members", "direction_note"],
    )
    sel_pats, group_info = compile_group_patterns(groups)
    print(f"[1] 핵심 자산 그룹 {len(groups)}개 저장 → {GOLD / 'target_groups.csv'} (패턴 {len(sel_pats)}개)")

    # 2) 층화 추출 30개 영상
    main_by_ch, guest_by_ch = load_eligible_videos()
    videos = sample_30_videos(main_by_ch, guest_by_ch, sel_pats)

    # 3) 후보 발췌 및 전체 자막 정리
    candidates: list[dict] = []
    transcripts_json: dict[str, dict] = {}
    track_b_rows: list[dict] = []
    tb_dir = GOLD / "track_b_transcripts"
    tb_dir.mkdir(exist_ok=True)

    row_id = 0
    for v in videos:
        vid = v["video_id"]
        c = preprocess.clean(vid)
        paras = paragraph_index(c)
        found = find_groups(c.text, sel_pats)
        # 처음 나온 순서로 정렬
        order = sorted(found, key=lambda g: found[g][0][0])
        v["n_candidates"] = len(order)
        v["text_chars"] = len(c.text)

        full_txt = fmt_full_transcript(paras)
        transcripts_json[vid] = {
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
            snippet, hit_times, truncated = build_snippet(paras, hits)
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
                # 사람이 채우는 컬럼
                "label": "",
                "horizon": "",
                "conditional": "",
                "none_reason": "",
                "note": "",
            })

        if v["track_b_recall"]:
            tpath = tb_dir / f"{vid}.txt"
            header = (
                f"video_id: {vid}\n"
                f"채널: {v['channel']}" + (f" (게스트: {v['guest']})" if v["guest"] else "") + "\n"
                f"업로드일: {v['upload_date']} / 길이: {v['duration_min']}분\n"
                f"제목: {v['title']}\n"
                f"이미 추출된 후보 대상({len(order)}개): {', '.join(order) or '(없음)'}\n"
                + "=" * 70 + "\n\n"
            )
            tpath.write_text(header + full_txt, encoding="utf-8")
            track_b_rows.append({
                "video_id": vid,
                "stratum": v["stratum"],
                "channel": v["channel"],
                "guest": v["guest"],
                "upload_date": v["upload_date"],
                "duration_min": v["duration_min"],
                "title": v["title"],
                "extracted_targets": ", ".join(order),
                "missed_target": "",
                "missed_direction": "",
                "missed_time": "",
                "missed_reason": "",  # not_in_top70 | alias_missing | pronoun_only | other
                "missed_quote": "",
            })

    write_csv(
        GOLD / "videos_30.csv",
        videos,
        ["video_id", "split", "role", "stratum", "channel", "guest", "upload_date", "year",
         "duration_min", "text_chars", "n_candidates", "track_b_recall", "title"],
    )

    all_cols = [
        "row_id", "video_id", "split", "role", "stratum", "channel", "guest", "upload_date",
        "duration_min", "title", "target", "target_type", "ticker", "direction_note",
        "n_mentions", "matched_surfaces", "hit_times", "truncated", "snippet",
        "label", "horizon", "conditional", "none_reason", "note",
    ]
    write_csv(GOLD / "candidates_all.csv", candidates, all_cols)

    # 라벨러용 시트 (split/role 블라인드 처리, 단 row_id로 나중에 정확히 매칭)
    label_cols = [
        "row_id", "video_id", "channel", "guest", "upload_date", "duration_min", "title",
        "target", "target_type", "direction_note", "n_mentions", "hit_times", "snippet",
        "label", "horizon", "conditional", "none_reason", "note",
    ]
    cal_rows = [r for r in candidates if r["role"] == "BOTH_CAL"]
    a_rows = [r for r in candidates if r["role"] in ("BOTH", "A")]
    b_rows = [r for r in candidates if r["role"] in ("BOTH", "B")]

    write_csv(GOLD / "label_calibration.csv", cal_rows, label_cols)
    write_csv(GOLD / "label_A.csv", a_rows, label_cols)
    write_csv(GOLD / "label_B.csv", b_rows, label_cols)
    write_csv(GOLD / "track_b_recall.csv", track_b_rows, list(track_b_rows[0]))

    (GOLD / "transcripts_30.json").write_text(
        json.dumps(transcripts_json, ensure_ascii=False), encoding="utf-8"
    )
    # file://에서도 CORS 없이 바로 열리도록 HTML 라벨러용 JS 번들 생성 (split/role 블라인드 유지)
    ui_cols = label_cols + ["matched_surfaces", "truncated"]
    strip = lambda rows: [{k: r.get(k, "") for k in ui_cols} for r in rows]  # noqa: E731
    bundle = {
        "datasets": {
            "calibration": strip(cal_rows),
            "A": strip(a_rows),
            "B": strip(b_rows),
        },
        "transcripts": transcripts_json,
    }
    (GOLD / "labeler_data.js").write_text(
        "window.GOLD_BUNDLE = " + json.dumps(bundle, ensure_ascii=False) + ";\n",
        encoding="utf-8",
    )

    # 요약 출력
    print(f"[2] 30개 영상 선정 완료 → {GOLD / 'videos_30.csv'}")
    print("    연도 분포:", dict(sorted(Counter(v["year"] for v in videos).items())))
    print("    split 분포:", dict(Counter(v["split"] for v in videos)))
    print("    role별 영상 수:", dict(Counter(v["role"] for v in videos)))
    print(f"[3] 후보 쌍 총 {len(candidates)}개 (영상당 평균 {len(candidates) / len(videos):.1f}개)")
    print(f"    - label_calibration.csv (둘이 함께): {len(cal_rows)}행 (3영상)")
    print(f"    - label_A.csv (독립 라벨링 A):       {len(a_rows)}행 (중복 {sum(r['role']=='BOTH' for r in a_rows)} + 단독 {sum(r['role']=='A' for r in a_rows)})")
    print(f"    - label_B.csv (독립 라벨링 B):       {len(b_rows)}행 (중복 {sum(r['role']=='BOTH' for r in b_rows)} + 단독 {sum(r['role']=='B' for r in b_rows)})")
    print(f"    - track_b_recall.csv (전수 리콜):    {len(track_b_rows)}영상 → {tb_dir}")


if __name__ == "__main__":
    main()
