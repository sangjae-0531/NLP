"""사전 등록된 규칙(data/gold/preregistration_stage2.md)에 따른 dev 5-fold 영상 단위 CV 및 모델 선택.

규칙 (사전 고정):
1. 확신도 지표: min_all_margin (단일 고정)
2. 임계값 후보: 상위 유지 비율 keep_ratio in {1.0, 0.8, 0.6, 0.4}
3. 분할: dev 30영상을 stratum 층화 5-fold (fold당 6영상, 시드 20261129)
   - 각 fold 훈련 24영상에서 제약(Flip% < 5%) 하에 Strict F1을 최대화하는 keep_ratio와
     대응 분위수 컷오프를 구해 검증 6영상에 적용 (out-of-fold)
4. 채택 조건: 5-fold OOF CV 기준 Strict F1에서 (qfirst - medium) 쌍대 영상 부트스트랩
   95% CI 하한 > 0이면 medium_qfirst 채택, 아니면 더 단순한 medium 채택.
5. 최종 test 컷오프 c*: 채택 모델의 5-fold 최빈 keep_ratio(동률 시 높은 Precision 쪽)를
   dev 전체 30영상 예측에 적용해 얻은 고정 스칼라 min_all_margin 컷오프.

사용: python3 extract/cv_select_stage2.py
"""
import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import eval_gold as eg  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "gold" / "gold_master.csv"
MED_CSV = ROOT / "data/extract_test/runs/stage2_medium/gpt-4.1-mini_t0/predictions_dev.csv"
QFIRST_CSV = ROOT / "data/extract_test/runs/stage2_medium_qfirst/gpt-4.1-mini_t0/predictions_dev.csv"

KEEP_GRID = (1.0, 0.8, 0.6, 0.4)
SEED = 20261129
N_FOLDS = 5


def make_stratified_video_folds(gold_dev: list[dict]) -> list[set[str]]:
    by_st: dict[str, list[str]] = defaultdict(list)
    seen = set()
    for r in gold_dev:
        vid = r["video_id"]
        if vid not in seen:
            seen.add(vid)
            by_st[r["stratum"]].append(vid)
    rng = random.Random(SEED)
    folds = [set() for _ in range(N_FOLDS)]
    idx = 0
    for st in ("guest_interview", "macro_analysis", "short_market"):
        vids = sorted(by_st[st])
        rng.shuffle(vids)
        for v in vids:
            folds[idx % N_FOLDS].add(v)
            idx += 1
    return folds


def quantile_cut(preds: dict[tuple[str, str], dict], subset_gold: list[dict], keep: float) -> float:
    if keep >= 1.0:
        return -1e9
    keys = {(r["video_id"], r["target"]) for r in subset_gold}
    confs = sorted(
        preds[k]["confidence"]
        for k in keys
        if k in preds and preds[k]["direction"] in ("up", "down") and preds[k]["confidence"] is not None
    )
    if not confs:
        return -1e9
    return confs[min(len(confs) - 1, int(len(confs) * (1.0 - keep)))]


def run_cv(name: str, gold_dev: list[dict], preds: dict[tuple[str, str], dict], folds: list[set[str]]) -> dict:
    oof_preds: dict[tuple[str, str], dict] = {}
    chosen_keeps = []
    fold_logs = []

    for fi, val_vids in enumerate(folds, 1):
        tr_gold = [r for r in gold_dev if r["video_id"] not in val_vids]
        va_gold = [r for r in gold_dev if r["video_id"] in val_vids]

        # 훈련 24영상에서 Flip < 5% 제약 하 Strict F1 최대화하는 keep_ratio 선택
        best = None
        for keep in KEEP_GRID:
            cut = quantile_cut(preds, tr_gold, keep)
            r = eg.eval_subset(tr_gold, preds, conf_min=cut)
            feasible = r["flip_rate"] < 0.05
            key = (feasible, r["f1"], r["precision"])
            if best is None or key > best[0]:
                best = (key, keep, cut, r)
        _, keep_star, cut_star, tr_res = best
        chosen_keeps.append(keep_star)

        # 검증 6영상에 고정 컷오프 cut_star 적용
        va_res = eg.eval_subset(va_gold, preds, conf_min=cut_star)
        fold_logs.append((fi, len(val_vids), keep_star, cut_star, tr_res, va_res))

        va_keys = {(r["video_id"], r["target"]) for r in va_gold}
        for k in va_keys:
            p = preds.get(k)
            if p and p["direction"] in ("up", "down") and p["confidence"] is not None and p["confidence"] >= cut_star:
                oof_preds[k] = dict(p)
            elif p and p["direction"] not in ("up", "down"):
                oof_preds[k] = dict(p)
            else:
                oof_preds[k] = {"direction": "none", "horizon": "unspecified", "confidence": None}

    oof_res = eg.eval_subset(gold_dev, oof_preds)
    oof_ci = eg._video_bootstrap_ci(gold_dev, oof_preds)

    # 최종 test용 keep_ratio: 5-fold 최빈값 (동률 시 더 작은 keep_ratio = 높은 Precision 우선)
    cnt = Counter(chosen_keeps)
    max_freq = max(cnt.values())
    final_keep = min(k for k, v in cnt.items() if v == max_freq)
    final_cut = quantile_cut(preds, gold_dev, final_keep)

    print(f"\n================ 5-Fold Video CV: {name} (conf=min_all_margin) ================")
    print(f"  {'Fold':>4s} {'Vids':>4s} {'Keep':>6s} {'Cut':>7s} | {'Tr F1':>6s} {'Tr P':>6s} | {'Val P':>6s} {'Val R':>6s} {'Val F1':>6s} {'Flip':>6s} (TP/FP/FN)")
    for fi, nv, ks, cs, tr, va in fold_logs:
        c_str = "all" if ks >= 1.0 else f"{cs:7.3f}"
        print(
            f"  {fi:4d} {nv:4d} {ks:6.0%} {c_str:>7s} | {tr['f1']:6.1%} {tr['precision']:6.1%} | "
            f"{va['precision']:6.1%} {va['recall']:6.1%} {va['f1']:6.1%} {va['flip_rate']:6.1%} ({va['tp']}/{va['fp']}/{va['fn']})"
        )
    print(
        f"  [OOF 합산] P={oof_res['precision']:.1%} [{oof_ci['precision'][0]:.1%}, {oof_ci['precision'][1]:.1%}]  "
        f"R={oof_res['recall']:.1%} [{oof_ci['recall'][0]:.1%}, {oof_ci['recall'][1]:.1%}]  "
        f"F1={oof_res['f1']:.1%} [{oof_ci['f1'][0]:.1%}, {oof_ci['f1'][1]:.1%}]  "
        f"Flip={oof_res['flip_rate']:.1%} (TP={oof_res['tp']}, FP={oof_res['fp']}, FN={oof_res['fn']})"
    )
    print(f"  [최종 컷오프 규칙] fold 선택={chosen_keeps} -> 최빈 keep={final_keep:.0%} -> dev 고정 컷오프 c*={final_cut:.3f}")
    return {"oof_preds": oof_preds, "oof_res": oof_res, "final_keep": final_keep, "final_cut": final_cut}


def main() -> None:
    gold_dev = [r for r in eg.read_csv(GOLD) if r["split"] == "dev"]
    folds = make_stratified_video_folds(gold_dev)

    p_med = eg.load_predictions(MED_CSV, conf_col="min_all_margin")
    p_qf = eg.load_predictions(QFIRST_CSV, conf_col="min_all_margin")

    r_med = run_cv("stage2_medium", gold_dev, p_med, folds)
    r_qf = run_cv("stage2_medium_qfirst", gold_dev, p_qf, folds)

    print("\n================ 사전 등록 채택 검정 (qfirst - medium, 쌍대 영상 부트스트랩 n=2000) ================")
    for tag, pa, pb in [
        ("OOF CV (주 채택 기준)", r_med["oof_preds"], r_qf["oof_preds"]),
        ("RAW (컷오프 없음, 보조)", p_med, p_qf),
    ]:
        cmp = eg.paired_video_bootstrap(gold_dev, pa, pb)
        print(f"\n  [{tag}]")
        for k, lb in [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("flip_rate", "Flip%")]:
            d = cmp[k]
            sig = " *" if (d["ci"][0] > 0 or d["ci"][1] < 0) else ""
            print(f"    {lb:10s}: med={d['a']:5.1%} -> qf={d['b']:5.1%}  diff={d['diff']:+6.1%} [{d['ci'][0]:+6.1%}, {d['ci'][1]:+6.1%}] p={d['p_two']:.3f}{sig}")

    oof_f1_ci = eg.paired_video_bootstrap(gold_dev, r_med["oof_preds"], r_qf["oof_preds"])["f1"]["ci"]
    qf_flip_ok = r_qf["oof_res"]["flip_rate"] < 0.05
    if oof_f1_ci[0] > 0 and qf_flip_ok:
        winner = "stage2_medium_qfirst"
        w_keep, w_cut = r_qf["final_keep"], r_qf["final_cut"]
    else:
        winner = "stage2_medium"
        w_keep, w_cut = r_med["final_keep"], r_med["final_cut"]
    print(f"\n>>> 사전 등록 규칙 최종 채택 모델: {winner} (keep={w_keep:.0%}, 고정 컷오프 c*={w_cut:.3f})")

    # none_reason별 오탐 전후 비교 (raw 기준)
    med_raw = eg.eval_subset(gold_dev, p_med)
    qf_raw = eg.eval_subset(gold_dev, p_qf)
    all_keys = sorted(set(med_raw["fp_reasons"]) | set(qf_raw["fp_reasons"]))
    print("\n================ 오탐(FP) 원인별 전후 비교 (RAW, 전체 FP) ================")
    print(f"  {'사유':18s} {'medium':>8s} {'qfirst':>8s} {'증감':>8s}")
    for k in all_keys:
        a, b = med_raw["fp_reasons"][k], qf_raw["fp_reasons"][k]
        print(f"  {k:18s} {a:8d} {b:8d} {b - a:+8d}")
    print(f"  {'합계 FP':18s} {med_raw['fp']:8d} {qf_raw['fp']:8d} {qf_raw['fp'] - med_raw['fp']:+8d}")


if __name__ == "__main__":
    main()
