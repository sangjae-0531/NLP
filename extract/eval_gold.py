"""정답표(Gold Set) 일치도(Cohen's kappa)·병합·채점 스크립트 (2026-11-29).

사용법
  1) 두 사람 일치도 계산 + 불일치 시트 추출:
     python3 extract/eval_gold.py kappa data/gold/label_A_done.csv data/gold/label_B_done.csv

  2) 최종 마스터 정답표 병합:
     python3 extract/eval_gold.py merge data/gold/label_A_done.csv data/gold/label_B_done.csv \
         --cal data/gold/label_calibration_done.csv \
         --adj data/gold/disagreements_resolved.csv

  3) 모델/프롬프트 예측 채점 (CSV 또는 v5/v7b JSON 폴더 모두 지원):
     python3 extract/eval_gold.py score data/gold/gold_master.csv predictions.csv --split dev
     python3 extract/eval_gold.py score data/gold/gold_master.csv data/extract_test/runs/v7b/gpt-4.1-mini_t0 --split dev
"""
import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold"

VALID_LABELS = {"up", "down", "neutral", "none", "conflict"}
HORIZON_NORM = {
    "short": "short",
    "medium": "medium",
    "quarter": "medium",
    "half": "medium",
    "long": "long",
    "unspecified": "unspecified",
    "": "unspecified",
}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def cohens_kappa(y1: list[str], y2: list[str]) -> tuple[float, float]:
    """(정확 일치율, Cohen's kappa) 반환."""
    assert len(y1) == len(y2)
    n = len(y1)
    if n == 0:
        return 0.0, float("nan")
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1, c2 = Counter(y1), Counter(y2)
    cats = set(c1) | set(c2)
    pe = sum((c1[k] / n) * (c2[k] / n) for k in cats)
    kappa = 1.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)
    return po, kappa


def norm_label(s: str) -> str:
    return (s or "").strip().lower()


def norm_horizon(s: str) -> str:
    return HORIZON_NORM.get((s or "").strip().lower(), "unspecified")


def group_by_base_id(rows: list[dict]) -> dict[str, list[dict]]:
    """G012, G012_2처럼 복제된 다기간 행을 기본 row_id로 묶는다."""
    out: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        base = r["row_id"].split("_")[0]
        out[base].append(r)
    return out


def summarize_multi(rs: list[dict]) -> tuple[str, str, str, str, str]:
    """복수 행이면 대표 라벨(또는 multi 표시) 요약."""
    if len(rs) == 1:
        r = rs[0]
        return (
            norm_label(r.get("label", "")),
            norm_horizon(r.get("horizon", "")),
            (r.get("conditional", "") or "").strip(),
            (r.get("none_reason", "") or "").strip().upper(),
            (r.get("note", "") or "").strip(),
        )
    labs = [norm_label(r.get("label", "")) for r in rs]
    hors = [norm_horizon(r.get("horizon", "")) for r in rs]
    conds = [(r.get("conditional", "") or "").strip() for r in rs]
    notes = [(r.get("note", "") or "").strip() for r in rs if r.get("note")]
    # 첫 행 라벨 + multi 주석
    return (
        labs[0] if len(set(labs)) == 1 else "multi:" + "+".join(labs),
        "+".join(hors),
        "+".join(conds),
        "",
        " | ".join(notes),
    )


def print_confusion(y1: list[str], y2: list[str], cats: list[str]) -> None:
    cnt = Counter(zip(y1, y2))
    print(f"    {'A \\ B':10s}" + "".join(f"{c:>10s}" for c in cats))
    for a in cats:
        print(f"    {a:10s}" + "".join(f"{cnt[(a, b)]:10d}" for b in cats))


# ── 1. KAPPA ────────────────────────────────────────────────────────────
def cmd_kappa(args) -> None:
    meta = {r["row_id"]: r for r in read_csv(GOLD / "candidates_all.csv")}
    a_map = group_by_base_id(read_csv(Path(args.file_a)))
    b_map = group_by_base_id(read_csv(Path(args.file_b)))

    common = sorted(set(a_map) & set(b_map))
    if not common:
        raise SystemExit("공통 row_id가 없습니다. 두 파일을 확인하세요.")

    # 독립 중복(BOTH)만 집계 (캘리브레이션이 섞여 들어온 경우 구분)
    indep = [rid for rid in common if meta.get(rid, {}).get("role", "BOTH") == "BOTH"]
    target_ids = indep if indep else common

    y1_all, y2_all = [], []
    y1_bin, y2_bin = [], []
    y1_dir, y2_dir = [], []
    y1_hor, y2_hor = [], []
    missing = 0
    disagreements = []

    for rid in target_ids:
        la, ha, ca, ra, na = summarize_multi(a_map[rid])
        lb, hb, cb, rb, nb = summarize_multi(b_map[rid])
        if not la or not lb:
            missing += 1
            continue
        y1_all.append(la)
        y2_all.append(lb)

        ba = "call" if la in ("up", "down") else "other"
        bb = "call" if lb in ("up", "down") else "other"
        y1_bin.append(ba)
        y2_bin.append(bb)

        if la in ("up", "down") and lb in ("up", "down"):
            y1_dir.append(la)
            y2_dir.append(lb)
            y1_hor.append(ha)
            y2_hor.append(hb)

        if la != lb or (la in ("up", "down") and ha != hb):
            m = meta.get(rid, a_map[rid][0])
            disagreements.append({
                "row_id": rid,
                "video_id": m["video_id"],
                "channel": m["channel"],
                "title": m["title"],
                "target": m["target"],
                "direction_note": m.get("direction_note", ""),
                "label_A": la, "horizon_A": ha, "cond_A": ca, "reason_A": ra, "note_A": na,
                "label_B": lb, "horizon_B": hb, "cond_B": cb, "reason_B": rb, "note_B": nb,
                "final_label": la if la == lb else "",
                "final_horizon": ha if ha == hb else "",
                "final_conditional": ca if ca == cb else "",
                "final_none_reason": ra if ra == rb else "",
                "final_note": "",
                "snippet": m["snippet"],
            })

    po_all, k_all = cohens_kappa(y1_all, y2_all)
    po_bin, k_bin = cohens_kappa(y1_bin, y2_bin)
    po_dir, k_dir = cohens_kappa(y1_dir, y2_dir)
    po_hor, k_hor = cohens_kappa(y1_hor, y2_hor)
    flips = sum(a != b for a, b in zip(y1_dir, y2_dir))

    print(f"=== 두 사람 일치도 (독립 중복 n={len(y1_all)}, 미입력={missing}) ===")
    print(f"  전체 클래스 (up/down/neutral/none/conflict): 일치율 {po_all:.1%}, Cohen's κ = {k_all:.3f}")
    print(f"  콜 여부 (up|down vs 나머지):                 일치율 {po_bin:.1%}, Cohen's κ = {k_bin:.3f}")
    if y1_dir:
        print(f"  방향 일치 (둘 다 up|down, n={len(y1_dir):2d}):            일치율 {po_dir:.1%}, 반대(flip) {flips}건, κ = {k_dir:.3f}")
        print(f"  기간 일치 (둘 다 up|down, n={len(y1_hor):2d}):            일치율 {po_hor:.1%}, κ = {k_hor:.3f}")
    print("\n  혼동행렬 (A 행 × B 열):")
    cats = sorted(set(y1_all) | set(y2_all), key=lambda x: ["up", "down", "neutral", "none", "conflict"].index(x) if x in VALID_LABELS else 99)
    print_confusion(y1_all, y2_all, cats)

    out_path = Path(args.out)
    if disagreements:
        write_csv(out_path, disagreements, list(disagreements[0]))
        print(f"\n불일치 {len(disagreements)}건 저장 → {out_path}")
        print("  → final_label / final_horizon 칸을 합의해 채운 뒤 merge 명령을 실행하세요.")
    else:
        print("\n불일치 0건! 바로 merge 명령을 실행할 수 있습니다.")


# ── 2. MERGE ────────────────────────────────────────────────────────────
def cmd_merge(args) -> None:
    meta = {r["row_id"]: r for r in read_csv(GOLD / "candidates_all.csv")}
    a_map = group_by_base_id(read_csv(Path(args.file_a)))
    b_map = group_by_base_id(read_csv(Path(args.file_b)))
    cal_map = group_by_base_id(read_csv(Path(args.cal))) if args.cal else {}
    adj_map = {}
    if args.adj and Path(args.adj).exists():
        for r in read_csv(Path(args.adj)):
            adj_map[r["row_id"].split("_")[0]] = r

    master: list[dict] = []
    unresolved = []

    for rid, m in meta.items():
        role = m["role"]
        chosen_rows: list[dict] = []

        if role == "BOTH_CAL":
            if rid in cal_map:
                chosen_rows = cal_map[rid]
            elif rid in a_map:
                chosen_rows = a_map[rid]
            else:
                unresolved.append((rid, "calibration 파일 미지정/누락"))
                continue
        elif role == "A":
            if rid not in a_map:
                unresolved.append((rid, "A 파일 누락"))
                continue
            chosen_rows = a_map[rid]
        elif role == "B":
            if rid not in b_map:
                unresolved.append((rid, "B 파일 누락"))
                continue
            chosen_rows = b_map[rid]
        elif role == "BOTH":
            if rid in adj_map and norm_label(adj_map[rid].get("final_label", "")):
                ar = adj_map[rid]
                chosen_rows = [{
                    "row_id": rid,
                    "label": norm_label(ar["final_label"]),
                    "horizon": norm_horizon(ar.get("final_horizon", "")) if norm_label(ar["final_label"]) in ("up", "down", "neutral") else "",
                    "conditional": ar.get("final_conditional", "0") if norm_label(ar["final_label"]) in ("up", "down", "neutral") else "",
                    "none_reason": ar.get("final_none_reason", "").strip().upper(),
                    "note": ar.get("final_note", ""),
                }]
            elif rid in a_map and rid in b_map:
                la, ha, _, _, _ = summarize_multi(a_map[rid])
                lb, hb, _, _, _ = summarize_multi(b_map[rid])
                if la == lb and (la not in ("up", "down") or ha == hb):
                    chosen_rows = a_map[rid]
                else:
                    unresolved.append((rid, f"A={la}/{ha} vs B={lb}/{hb} 미합의"))
                    continue
            else:
                unresolved.append((rid, "BOTH 행이 A 또는 B에 누락"))
                continue

        for r in chosen_rows:
            lab = norm_label(r.get("label", ""))
            if not lab:
                unresolved.append((r["row_id"], "라벨 비어 있음"))
                continue
            master.append({
                "row_id": r["row_id"],
                "base_row_id": rid,
                "video_id": m["video_id"],
                "split": m["split"],
                "role": role,
                "stratum": m["stratum"],
                "channel": m["channel"],
                "guest": m["guest"],
                "upload_date": m["upload_date"],
                "title": m["title"],
                "target": m["target"],
                "target_type": m["target_type"],
                "ticker": m["ticker"],
                "label": lab,
                "horizon": norm_horizon(r.get("horizon", "")) if lab in ("up", "down", "neutral") else "",
                "conditional": (r.get("conditional", "0") or "0").strip() if lab in ("up", "down", "neutral") else "",
                "none_reason": (r.get("none_reason", "") or "").strip().upper() if lab == "none" else "",
                "note": (r.get("note", "") or "").strip(),
            })

    if unresolved:
        print(f"[경고] 미완료/미합의 {len(unresolved)}건 (상위 10건):")
        for u in unresolved[:10]:
            print("  ", u)
        if not args.allow_partial:
            raise SystemExit("미합의 항목을 먼저 해결하거나 --allow-partial로 병합하세요.")

    out_path = Path(args.out)
    write_csv(out_path, master, list(master[0]))
    print(f"=== 마스터 정답표 저장 완료: {out_path} (총 {len(master)}행) ===")
    for sp in ("dev", "test"):
        sub = [r for r in master if r["split"] == sp]
        print(f"  [{sp:4s}] n={len(sub):3d}  분포={dict(Counter(r['label'] for r in sub))}")
    nr = Counter(r["none_reason"] or "(미기재)" for r in master if r["label"] == "none")
    print(f"  none 사유 분포: {dict(nr)}")


# ── 3. SCORE ────────────────────────────────────────────────────────────
_NORM_WS = re.compile(r"\s+")
_SUFFIX_STRIP = re.compile(r"(관련주|주식시장|주식|종목|업종|섹터|테마주|테마|시장)$")
_EXTRA_TARGET_ALIASES = {
    "국내증시": "코스피(한국 증시)",
    "국내주식": "코스피(한국 증시)",
    "국내주식시장": "코스피(한국 증시)",
    "한국주식시장": "코스피(한국 증시)",
    "한국주식": "코스피(한국 증시)",
    "한국시장": "코스피(한국 증시)",
    "미국주식시장": "미국 증시(S&P500)",
    "미국주식": "미국 증시(S&P500)",
    "미국시장": "미국 증시(S&P500)",
    "미증시": "미국 증시(S&P500)",
    "초단기채권": "채권",
    "미국국채": "채권",
    "미국채": "채권",
    "장기채": "채권",
    "단기채": "채권",
}


def _norm_key(s: str) -> str:
    return _NORM_WS.sub("", (s or "").strip()).lower()


def load_member_to_group() -> dict[str, str]:
    """정규화된 표면형(공백 제거·소문자) → 상위 70그룹 이름 매핑.

    - target_groups.csv의 group / members (최우선)
    - data/lexicon/targets.csv의 상위 70그룹 소속 surface (strict 먼저, 그다음 exact surface 일치만)
    - 안전 보강 별칭(_EXTRA_TARGET_ALIASES)
    주의: 부분문자열 regex는 오매칭('유닛 테스트'→테슬라, '엔/달러 환율'→원/달러 환율)을 유발하므로
    정확 일치(exact surface) + 일반 접미사('관련주/업종/섹터' 등) 제거 정확 일치만 허용한다.
    """
    m2g: dict[str, str] = {}
    canon_to_group: dict[str, str] = {}
    for r in read_csv(GOLD / "target_groups.csv"):
        g = r["group"]
        m2g[_norm_key(g)] = g
        canon_to_group[g] = g
        for m in r["members"].split("|"):
            m2g[_norm_key(m)] = g
            canon_to_group[m] = g

    lex_path = ROOT / "data" / "lexicon" / "targets.csv"
    if lex_path.exists():
        lex_rows = read_csv(lex_path)
        for nc in ("0", "1"):
            for r in lex_rows:
                if r.get("target_type") == "etf_kr" or r.get("needs_context", "0") != nc:
                    continue
                g = canon_to_group.get(r["canonical"])
                if not g:
                    continue
                k = _norm_key(r["surface"])
                if k and k not in m2g:
                    m2g[k] = g

    for alias, g in _EXTRA_TARGET_ALIASES.items():
        if _norm_key(alias) not in m2g:
            m2g[_norm_key(alias)] = g
    return m2g


def resolve_target_groups(raw_target: str, m2g: dict[str, str]) -> list[str]:
    """자유 텍스트 대상명(쉼표 복수 나열 포함) → 매핑되는 상위 70그룹 목록 (중복 제거)."""
    raw = (raw_target or "").strip()
    if not raw:
        return []
    k = _norm_key(raw)
    if k in m2g:
        return [m2g[k]]
    stripped = _SUFFIX_STRIP.sub("", k)
    if stripped and stripped in m2g:
        return [m2g[stripped]]

    parts = [p.strip() for p in re.split(r"[,/·]", raw) if p.strip()]
    if len(parts) > 1:
        if "환율" in raw and "/" in raw:
            return []
        found = []
        for p in parts:
            pk = _norm_key(p)
            g = m2g.get(pk) or m2g.get(_SUFFIX_STRIP.sub("", pk))
            if g and g not in found:
                found.append(g)
        return found
    return []


def load_predictions(
    pred_path: Path, conf_col: str = "", stats_out: dict | None = None, filter_vids: set[str] | None = None
) -> dict[tuple[str, str], dict]:
    """예측 CSV 또는 v4/v5/v7b JSON 디렉터리 → {(video_id, group): {direction, horizon, confidence}}."""
    m2g = load_member_to_group()
    preds: dict[tuple[str, str], dict] = {}
    map_stats = Counter()

    if pred_path.is_dir():
        for fp in sorted(pred_path.glob("*.json")):
            d = json.loads(fp.read_text(encoding="utf-8"))
            vid = d["video_id"]
            if filter_vids is not None and vid not in filter_vids:
                continue
            bucket: dict[str, list[dict]] = defaultdict(list)
            for c in d.get("calls") or []:
                is_valid = c.get("is_call", c.get("direction") != "none")
                if not is_valid:
                    continue
                dir_v = norm_label(c.get("direction", ""))
                if dir_v not in ("up", "down", "neutral"):
                    continue
                raw_t = c.get("target", "")
                gs = resolve_target_groups(raw_t, m2g)
                if not gs:
                    if dir_v in ("up", "down"):
                        map_stats["unmapped_ud"] += 1
                    continue
                if dir_v in ("up", "down"):
                    map_stats["mapped_ud"] += 1
                for g in gs:
                    bucket[g].append({
                        "direction": dir_v,
                        "horizon": norm_horizon(c.get("horizon", "")),
                        "confidence": float(c["confidence"]) if c.get("confidence") is not None else None,
                    })
            for g, items in bucket.items():
                ud = [x for x in items if x["direction"] in ("up", "down")]
                if not ud:
                    preds[(vid, g)] = items[0]
                elif len({x["direction"] for x in ud}) > 1:
                    preds[(vid, g)] = {"direction": "conflict", "horizon": "unspecified", "confidence": None}
                else:
                    best = max(ud, key=lambda x: x["confidence"] if x["confidence"] is not None else -1.0)
                    preds[(vid, g)] = best
        if stats_out is not None:
            stats_out.update(map_stats)
        return preds

    for r in read_csv(pred_path):
        vid = r["video_id"].strip()
        raw_t = (r.get("target") or r.get("group") or "").strip()
        gs = resolve_target_groups(raw_t, m2g)
        g = gs[0] if gs else raw_t
        dir_v = norm_label(r.get("direction") or r.get("label") or "")
        if conf_col:
            conf_s = (r.get(conf_col) or "").strip()
        else:
            conf_s = (r.get("confidence") or r.get("score") or "").strip()
        conf = float(conf_s) if conf_s else None
        preds[(vid, g)] = {
            "direction": dir_v,
            "horizon": norm_horizon(r.get("horizon", "")),
            "confidence": conf,
        }
    return preds


def _roc_auc(y_true: list[int], scores: list[float]) -> float:
    """동점(tie)을 평균 순위로 처리하는 정확한 Mann-Whitney U 기반 ROC-AUC."""
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    pairs = sorted(zip(scores, y_true), key=lambda x: x[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            if pairs[k][1] == 1:
                rank_sum_pos += avg_rank
        i = j
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _pr_auc(y_true: list[int], scores: list[float]) -> float:
    """Average Precision (PR-AUC, 동점은 점수 내림차순 그룹 단위 적분)."""
    n_pos = sum(y_true)
    if n_pos == 0:
        return float("nan")
    pairs = sorted(zip(scores, y_true), key=lambda x: -x[0])
    tp = fp = 0
    ap = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        g_pos = g_neg = 0
        while j < n and pairs[j][0] == pairs[i][0]:
            if pairs[j][1] == 1:
                g_pos += 1
            else:
                g_neg += 1
            j += 1
        tp += g_pos
        fp += g_neg
        if g_pos > 0:
            ap += (tp / (tp + fp)) * (g_pos / n_pos)
        i = j
    return ap


def _score_from_video_list(
    sampled_vids: list[str],
    by_v: dict[str, list[dict]],
    preds: dict[tuple[str, str], dict],
    conf_min: float | None = None,
) -> tuple[float, float, float, float]:
    tp = fp = fn = flips = 0
    for vid in sampled_vids:
        pair_map: dict[str, list[dict]] = defaultdict(list)
        for r in by_v[vid]:
            pair_map[r["target"]].append(r)
        for tgt, grows in pair_map.items():
            g_dirs = {r["label"] for r in grows if r["label"] in ("up", "down")}
            p = preds.get((vid, tgt))
            p_dir = p["direction"] if p else "none"
            p_conf = p["confidence"] if p else None
            if conf_min is not None and p_dir in ("up", "down"):
                if p_conf is None or p_conf < conf_min:
                    p_dir = "none"
            if p_dir in ("up", "down"):
                if p_dir in g_dirs:
                    tp += 1
                else:
                    fp += 1
                    if g_dirs:
                        flips += 1
                        fn += 1
            elif g_dirs:
                fn += 1
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) else 0.0
    fr = flips / max(1, tp + fp)
    return prec, rec, f1, fr


def _video_bootstrap_ci(
    gold: list[dict], preds: dict[tuple[str, str], dict], n_boot: int = 2000, seed: int = 20261129
) -> dict[str, tuple[float, float]]:
    """영상 단위 클러스터 부트스트랩 95% 신뢰구간 (Precision, Recall, F1, Flip%)."""
    by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gold:
        by_v[r["video_id"]].append(r)
    vids = sorted(by_v)
    rng = random.Random(seed)
    metrics: dict[str, list[float]] = {k: [] for k in ("precision", "recall", "f1", "flip_rate")}
    for _ in range(n_boot):
        sampled = rng.choices(vids, k=len(vids))
        prec, rec, f1, fr = _score_from_video_list(sampled, by_v, preds)
        metrics["precision"].append(prec)
        metrics["recall"].append(rec)
        metrics["f1"].append(f1)
        metrics["flip_rate"].append(fr)

    ci = {}
    lo_i = int(0.025 * n_boot)
    hi_i = min(n_boot - 1, int(0.975 * n_boot))
    for k, vals in metrics.items():
        vals.sort()
        ci[k] = (vals[lo_i], vals[hi_i])
    return ci


def paired_video_bootstrap(
    gold: list[dict],
    preds_a: dict[tuple[str, str], dict],
    preds_b: dict[tuple[str, str], dict],
    conf_min_a: float | None = None,
    conf_min_b: float | None = None,
    n_boot: int = 2000,
    seed: int = 20261129,
) -> dict[str, dict]:
    """같은 영상 재추출 쌍으로 B - A 차이의 부트스트랩 95% CI 및 양측 p-value 계산."""
    by_v: dict[str, list[dict]] = defaultdict(list)
    for r in gold:
        by_v[r["video_id"]].append(r)
    vids = sorted(by_v)

    obs_a = _score_from_video_list(vids, by_v, preds_a, conf_min=conf_min_a)
    obs_b = _score_from_video_list(vids, by_v, preds_b, conf_min=conf_min_b)
    names = ("precision", "recall", "f1", "flip_rate")
    diffs: dict[str, list[float]] = {k: [] for k in names}
    rng = random.Random(seed)
    for _ in range(n_boot):
        sampled = rng.choices(vids, k=len(vids))
        ma = _score_from_video_list(sampled, by_v, preds_a, conf_min=conf_min_a)
        mb = _score_from_video_list(sampled, by_v, preds_b, conf_min=conf_min_b)
        for idx, k in enumerate(names):
            diffs[k].append(mb[idx] - ma[idx])

    out = {}
    lo_i = int(0.025 * n_boot)
    hi_i = min(n_boot - 1, int(0.975 * n_boot))
    for idx, k in enumerate(names):
        arr = sorted(diffs[k])
        obs_diff = obs_b[idx] - obs_a[idx]
        p_pos = sum(x >= 0 for x in arr) / n_boot
        p_neg = sum(x <= 0 for x in arr) / n_boot
        p_two = min(1.0, 2.0 * min(p_pos, p_neg))
        out[k] = {
            "a": obs_a[idx],
            "b": obs_b[idx],
            "diff": obs_diff,
            "ci": (arr[lo_i], arr[hi_i]),
            "p_two": p_two,
        }
    return out


def _conf_auc_bootstrap(
    y_true: list[int], scores: list[float], n_boot: int = 2000, seed: int = 20261129
) -> tuple[float, tuple[float, float], float, tuple[float, float]]:
    """예측 콜 내 정답(1) vs 오탐(0) 분리력: ROC-AUC & PR-AUC + 부트스트랩 95% CI."""
    roc = _roc_auc(y_true, scores)
    pr = _pr_auc(y_true, scores)
    rng = random.Random(seed)
    n = len(y_true)
    rocs, prs = [], []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        yt = [y_true[i] for i in idxs]
        sc = [scores[i] for i in idxs]
        r_v = _roc_auc(yt, sc)
        p_v = _pr_auc(yt, sc)
        if r_v == r_v:
            rocs.append(r_v)
        if p_v == p_v:
            prs.append(p_v)
    def _ci(arr):
        if not arr:
            return (float("nan"), float("nan"))
        arr.sort()
        return (arr[int(0.025 * len(arr))], arr[min(len(arr) - 1, int(0.975 * len(arr)))])
    return roc, _ci(rocs), pr, _ci(prs)


def eval_subset(gold_rows: list[dict], preds: dict[tuple[str, str], dict], conf_min: float | None = None) -> dict:
    # (video_id, target) 단위로 정답 정리 (다기간 복제 행은 집합으로 허용)
    gold_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in gold_rows:
        gold_by_pair[(r["video_id"], r["target"])].append(r)

    tp_strict = fp_strict = fn_strict = 0
    tp_relaxed = fp_relaxed = fn_relaxed = 0
    flips = 0
    hor_ok = hor_tot = 0
    fp_reasons = Counter()
    by_dir = {d: Counter() for d in ("up", "down")}

    for key, grows in gold_by_pair.items():
        g_dirs = {r["label"] for r in grows if r["label"] in ("up", "down")}
        g_primary = grows[0]["label"]
        g_reason = grows[0].get("none_reason", "") or "(미기재)"

        p = preds.get(key)
        p_dir = p["direction"] if p else "none"
        p_conf = p["confidence"] if p else None
        if conf_min is not None and p_dir in ("up", "down"):
            if p_conf is None or p_conf < conf_min:
                p_dir = "none"

        pred_is_call = p_dir in ("up", "down")
        gold_is_call = bool(g_dirs)

        # Relaxed (콜 존재 여부)
        if pred_is_call and gold_is_call:
            tp_relaxed += 1
        elif pred_is_call and not gold_is_call:
            fp_relaxed += 1
        elif not pred_is_call and gold_is_call:
            fn_relaxed += 1

        # Strict (방향까지 일치)
        if pred_is_call:
            if p_dir in g_dirs:
                tp_strict += 1
                by_dir[p_dir]["tp"] += 1
                # 다기간 양방향 쌍(예: G027 엔화 up+down)은 미예측 반대 방향을 by_dir FN에 일관 반영
                for other_gd in g_dirs - {p_dir}:
                    by_dir[other_gd]["fn"] += 1
                # horizon 정확도
                matching_hors = {r["horizon"] for r in grows if r["label"] == p_dir}
                hor_tot += 1
                if p and p["horizon"] in matching_hors:
                    hor_ok += 1
            else:
                fp_strict += 1
                by_dir[p_dir]["fp"] += 1
                if gold_is_call:
                    flips += 1
                    fp_reasons["FLIP(방향반대)"] += 1
                    # 정답 방향 입장에서는 FN이기도 함
                    for gd in g_dirs:
                        by_dir[gd]["fn"] += 1
                    fn_strict += 1
                else:
                    tag = f"none:{g_reason}" if g_primary == "none" else g_primary
                    fp_reasons[tag] += 1
        else:
            if gold_is_call:
                fn_strict += 1
                for gd in g_dirs:
                    by_dir[gd]["fn"] += 1

    prec = tp_strict / max(1, tp_strict + fp_strict)
    rec = tp_strict / max(1, tp_strict + fn_strict)
    f1 = 2 * prec * rec / max(1e-9, prec + rec) if (prec + rec) else 0.0
    flip_rate = flips / max(1, tp_strict + fp_strict)
    r_prec = tp_relaxed / max(1, tp_relaxed + fp_relaxed)
    r_rec = tp_relaxed / max(1, tp_relaxed + fn_relaxed)

    return {
        "n_pairs": len(gold_by_pair),
        "n_gold_calls": sum(1 for grows in gold_by_pair.values() if any(r["label"] in ("up", "down") for r in grows)),
        "n_pred_calls": tp_strict + fp_strict,
        "tp": tp_strict, "fp": fp_strict, "fn": fn_strict,
        "precision": prec, "recall": rec, "f1": f1,
        "relaxed_precision": r_prec, "relaxed_recall": r_rec,
        "flips": flips, "flip_rate": flip_rate,
        "hor_acc": hor_ok / max(1, hor_tot), "hor_tot": hor_tot,
        "fp_reasons": fp_reasons, "by_dir": by_dir,
    }


def cmd_score(args) -> None:
    gold = read_csv(Path(args.gold))
    if args.split != "all":
        gold = [r for r in gold if r["split"] == args.split]
    if args.exclude_conditional:
        gold = [r for r in gold if r.get("conditional") != "1"]
    if not gold:
        raise SystemExit(f"split={args.split}에 해당하는 정답 행이 없습니다.")

    split_vids = {r["video_id"] for r in gold}
    map_stats: dict = {}
    preds = load_predictions(Path(args.pred), conf_col=args.conf_col, stats_out=map_stats, filter_vids=split_vids)
    if args.conf_min is not None:
        preds = {
            k: (
                {"direction": "none", "horizon": "unspecified", "confidence": v["confidence"]}
                if v["direction"] in ("up", "down") and (v["confidence"] is None or v["confidence"] < args.conf_min)
                else v
            )
            for k, v in preds.items()
        }
    res = eval_subset(gold, preds)
    ci = _video_bootstrap_ci(gold, preds)

    n_vids = len(split_vids)
    conf_tag = f", conf={args.conf_col}" if args.conf_col else ""
    if args.conf_min is not None:
        conf_tag += f">={args.conf_min:g}"
    print(f"=== 채점 결과 [상위 70그룹 기준 · split={args.split}, 영상={n_vids}편, 쌍={res['n_pairs']}개, 정답 콜={res['n_gold_calls']}건, 예측 콜={res['n_pred_calls']}건{conf_tag}] ===")
    if map_stats:
        m_ud = map_stats.get("mapped_ud", 0)
        u_ud = map_stats.get("unmapped_ud", 0)
        print(f"  [원본 JSON→70그룹]    매핑={m_ud}건, 70그룹 외/미매핑={u_ud}건 (split={args.split} 내 up/down)")
    print(f"  [엄격: 방향까지 일치] Precision={res['precision']:.1%} [{ci['precision'][0]:.1%}, {ci['precision'][1]:.1%}]  "
          f"Recall={res['recall']:.1%} [{ci['recall'][0]:.1%}, {ci['recall'][1]:.1%}]  "
          f"F1={res['f1']:.1%} [{ci['f1'][0]:.1%}, {ci['f1'][1]:.1%}]  (TP={res['tp']}, FP={res['fp']}, FN={res['fn']})")
    print(f"  [완화: 콜 여부만]     Precision={res['relaxed_precision']:.1%}  Recall={res['relaxed_recall']:.1%}")
    if res["flips"] == 0 and res["n_pred_calls"] > 0:
        cp_hi = 1.0 - (0.025 ** (1.0 / res["n_pred_calls"]))
        flip_ci_s = f"[0.0%, {cp_hi:.1%} Clopper-Pearson]"
    else:
        flip_ci_s = f"[{ci['flip_rate'][0]:.1%}, {ci['flip_rate'][1]:.1%}]"
    print(f"  [방향 반전 (치명)]    {res['flips']}건 / 예측 {res['n_pred_calls']}건 ({res['flip_rate']:.1%} {flip_ci_s})   ← 목표 <5%")
    if res["hor_tot"]:
        print(f"  [기간 일치 (TP 내)]   {res['hor_acc']:.1%} (n={res['hor_tot']})")

    # 0-콜 영상 오탐(FP) 분석
    by_v_gold: dict[str, list[dict]] = defaultdict(list)
    for r in gold:
        by_v_gold[r["video_id"]].append(r)
    zero_vids = [vid for vid, rs in by_v_gold.items() if not any(r["label"] in ("up", "down") for r in rs)]
    if zero_vids:
        zero_rows = [r for vid in zero_vids for r in by_v_gold[vid]]
        zr = eval_subset(zero_rows, preds)
        zero_fp_vids = sum(
            1 for vid in zero_vids
            if any(preds.get((vid, r["target"]), {}).get("direction") in ("up", "down") for r in by_v_gold[vid])
        )
        print(f"  [0-콜 영상 오탐]      {zr['fp']}건 / {zr['n_pairs']}쌍 ({zr['fp'] / max(1, zr['n_pairs']):.1%})  "
              f"· 오탐 발생 영상 {zero_fp_vids}/{len(zero_vids)}편")

    print("\n  방향별 세부:")
    for d in ("up", "down"):
        c = res["by_dir"][d]
        p = c["tp"] / max(1, c["tp"] + c["fp"])
        r = c["tp"] / max(1, c["tp"] + c["fn"])
        print(f"    {d:4s}: P={p:.1%}  R={r:.1%}  (TP={c['tp']}, FP={c['fp']}, FN={c['fn']})")

    print("\n  유형별(stratum) 세부:")
    print(f"    {'stratum':16s} {'쌍':>4s} {'정답':>4s} {'예측':>4s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'Flip%':>7s}")
    for st in ("guest_interview", "macro_analysis", "short_market"):
        sub = [r for r in gold if r.get("stratum") == st]
        if not sub:
            continue
        sr = eval_subset(sub, preds)
        print(f"    {st:16s} {sr['n_pairs']:4d} {sr['n_gold_calls']:4d} {sr['n_pred_calls']:4d} "
              f"{sr['precision']:10.1%} {sr['recall']:8.1%} {sr['f1']:8.1%} {sr['flip_rate']:7.1%}")

    if res["fp_reasons"]:
        print("\n  오탐(FP) 원인 분해:")
        for k, v in res["fp_reasons"].most_common():
            print(f"    {k:18s}: {v:3d}건 ({v / max(1, res['fp']):.0%})")

    # Confidence 임계값 스윕 + AUROC / PR-AUC (확신도 값이 있을 때)
    gold_by_pair: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in gold:
        gold_by_pair[(r["video_id"], r["target"])].append(r)

    scored_calls = []
    for k, grows in gold_by_pair.items():
        p = preds.get(k)
        if p and p["direction"] in ("up", "down") and p["confidence"] is not None:
            g_dirs = {r["label"] for r in grows if r["label"] in ("up", "down")}
            scored_calls.append((p["confidence"], 1 if p["direction"] in g_dirs else 0))

    if scored_calls:
        confs = sorted(s for s, _ in scored_calls)
        y_true = [y for _, y in scored_calls]
        scores = [s for s, _ in scored_calls]
        roc, roc_ci, pr, pr_ci = _conf_auc_bootstrap(y_true, scores)
        print(f"\n  [확신도 분리력 (예측 콜 n={len(scored_calls)}, TP={sum(y_true)}, FP={len(y_true)-sum(y_true)})]")
        print(f"    ROC-AUC = {roc:.3f} [{roc_ci[0]:.3f}, {roc_ci[1]:.3f}]   "
              f"PR-AUC = {pr:.3f} [{pr_ci[0]:.3f}, {pr_ci[1]:.3f}]   "
              f"분포(min/med/max) = {confs[0]:.3f} / {confs[len(confs)//2]:.3f} / {confs[-1]:.3f}")

        print("\n  [확신도 임계값 실험 — 분위수 기반 (상위 유지 비율)]")
        print(f"    {'유지율':>8s} {'컷오프':>9s} {'예측수':>6s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'Flip%':>7s}")
        for keep in (1.0, 0.8, 0.6, 0.4):
            cut = confs[min(len(confs) - 1, int(len(confs) * (1.0 - keep)))] if keep < 1.0 else -1e9
            r = eval_subset(gold, preds, conf_min=cut)
            c_str = "all" if keep == 1.0 else f"{cut:.3f}"
            print(f"    {keep:>7.0%} {c_str:>9s} {r['n_pred_calls']:>6d} {r['precision']:>10.1%} {r['recall']:>8.1%} {r['f1']:>8.1%} {r['flip_rate']:>7.1%}")

        if 0.0 <= confs[0] and confs[-1] <= 1.0:
            print("\n  [확신도 임계값 실험 — 고정 컷오프]")
            print(f"    {'컷오프':>8s} {'예측수':>6s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s} {'Flip%':>7s}")
            for cut in (0.5, 0.7, 0.8, 0.9, 0.95):
                r = eval_subset(gold, preds, conf_min=cut)
                print(f"    {cut:>8.2f} {r['n_pred_calls']:>6d} {r['precision']:>10.1%} {r['recall']:>8.1%} {r['f1']:>8.1%} {r['flip_rate']:>7.1%}")


def cmd_compare(args) -> None:
    gold = read_csv(Path(args.gold))
    if args.split != "all":
        gold = [r for r in gold if r["split"] == args.split]
    if args.exclude_conditional:
        gold = [r for r in gold if r.get("conditional") != "1"]
    split_vids = {r["video_id"] for r in gold}

    preds_a = load_predictions(Path(args.pred_a), conf_col=args.conf_col_a, filter_vids=split_vids)
    preds_b = load_predictions(Path(args.pred_b), conf_col=args.conf_col_b, filter_vids=split_vids)
    res = paired_video_bootstrap(
        gold, preds_a, preds_b, conf_min_a=args.conf_min_a, conf_min_b=args.conf_min_b
    )
    print(f"=== 쌍대 영상 부트스트랩 비교 (B - A) [split={args.split}, 영상={len(split_vids)}편, n_boot=2000] ===")
    print(f"  A: {args.pred_a}")
    print(f"  B: {args.pred_b}")
    print(f"  {'지표':12s} {'A':>8s} {'B':>8s} {'차이(B-A)':>10s} {'95% CI':>20s} {'p(2-sided)':>11s}")
    for k, label in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("flip_rate", "Flip%")]:
        d = res[k]
        lo, hi = d["ci"]
        sig = " *" if (lo > 0 or hi < 0) else ""
        print(f"  {label:12s} {d['a']:8.1%} {d['b']:8.1%} {d['diff']:+10.1%} [{lo:+7.1%}, {hi:+7.1%}] {d['p_two']:10.3f}{sig}")


def main() -> None:
    ap = argparse.ArgumentParser(description="정답표 kappa·병합·채점·쌍대비교 도구")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("kappa", help="A/B 독립 중복 라벨 일치도 계산 + 불일치 시트 추출")
    p1.add_argument("file_a")
    p1.add_argument("file_b")
    p1.add_argument("--out", default=str(GOLD / "disagreements.csv"))

    p2 = sub.add_parser("merge", help="최종 마스터 정답표(gold_master.csv) 병합")
    p2.add_argument("file_a")
    p2.add_argument("file_b")
    p2.add_argument("--cal", default="", help="합의된 캘리브레이션 CSV")
    p2.add_argument("--adj", default=str(GOLD / "disagreements.csv"), help="불일치 합의 CSV")
    p2.add_argument("--out", default=str(GOLD / "gold_master.csv"))
    p2.add_argument("--allow-partial", action="store_true")

    p3 = sub.add_parser("score", help="예측 결과(CSV 또는 v5/v7b JSON 폴더) 채점")
    p3.add_argument("gold")
    p3.add_argument("pred")
    p3.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p3.add_argument("--exclude-conditional", action="store_true")
    p3.add_argument("--conf-col", default="", help="CSV에서 확신도로 사용할 컬럼명 (기본 confidence/score)")
    p3.add_argument("--conf-min", type=float, default=None, help="고정 확신도 컷오프 적용 (미만은 none 처리)")

    p4 = sub.add_parser("compare", help="두 모델의 쌍대 영상 부트스트랩 차이 95%% CI 검정 (B - A)")
    p4.add_argument("gold")
    p4.add_argument("pred_a")
    p4.add_argument("pred_b")
    p4.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    p4.add_argument("--exclude-conditional", action="store_true")
    p4.add_argument("--conf-col-a", default="")
    p4.add_argument("--conf-col-b", default="")
    p4.add_argument("--conf-min-a", type=float, default=None)
    p4.add_argument("--conf-min-b", type=float, default=None)

    args = ap.parse_args()
    {"kappa": cmd_kappa, "merge": cmd_merge, "score": cmd_score, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
