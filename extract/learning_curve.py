"""비-LLM 베이스라인 학습 곡선 (2026-11-30): 학습 영상 수를 6→24편으로 늘리면 dev 성능이 얼마나 오르나.

방법 (dev 30편만 사용, test 비접촉):
- baseline_nonllm.py와 같은 5-fold 영상 분할. fold마다 검증 6편은 고정하고, 나머지 24편 중 k편만 뽑아 학습한다.
- k ∈ {6, 12, 18, 24}. k < 24는 무작위 추출을 R번 반복(ML 5번, 인코더 1번), k = 24는 추출이 하나뿐이라 1번.
- 한 번의 추출마다 5개 fold의 검증 예측을 모아 30편 전체 OOF 확률을 만들고, 임계값은 본 실험과 같은
  중첩 절차(baseline_nonllm2.select_thresholds)로 고른 뒤 Strict F1을 잰다.
- 정규화 강도는 본 실험 dev CV에서 고른 값으로 고정한다 (tfidf는 그리드 중간값).

실행 (.venv-enc):
  ../.venv-enc/bin/python learning_curve.py --models tfidf,hybrid,hybrid_uponly,kiwi
  ../.venv-enc/bin/python learning_curve.py --models enc_klue --draws 1
  ../.venv-enc/bin/python learning_curve.py --plot
"""
import argparse
import csv
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import baseline_nonllm as B  # noqa: E402
import baseline_nonllm2 as N  # noqa: E402
import cv_select_stage2 as cvsel  # noqa: E402
import eval_gold as eg  # noqa: E402

OUT_CSV = B.GOLD / "learning_curve.csv"
OUT_PNG = B.GOLD / "figures" / "learning_curve.png"
KS = (6, 12, 18, 24)
SEED = 20261130
# 본 실험 dev CV에서 고른 정규화 강도 (cv_state.json). tfidf는 저장값이 없어 그리드 중간값.
REG = {"tfidf": (0.10, 0.20), "hybrid": (0.20, 0.40), "kiwi": (0.05, 0.10)}
COLS = ["model", "k", "draw", "f1", "precision", "recall", "flip_rate", "down_tp"]


def main_run(models, draws):
    gold = [r for r in eg.read_csv(B.GOLD / "gold_master.csv") if r["split"] == "dev"]
    snips = B.build_medium_snippets(gold)
    feats_map, text_map = {}, {}
    for k, it in snips.items():
        feats_map[k], text_map[k] = B.extract_rule_features(it)
    kiwi_map = {k: N.kiwi_analyze(t) for k, t in text_map.items()} if "kiwi" in models else {}
    pairs = B.dedup_gold_pairs(gold)
    folds = cvsel.make_stratified_video_folds(gold)
    all_vids = sorted({p["video_id"] for p in pairs})

    def fitter(base):
        if base == "tfidf":
            return lambda tr, va: B.fit_predict_2stage_ml(tr, va, feats_map, text_map, use_rule_feats=False,
                                                          reg_a=REG["tfidf"][0], reg_b=REG["tfidf"][1])
        if base == "hybrid":
            return lambda tr, va: B.fit_predict_2stage_ml(tr, va, feats_map, text_map, use_rule_feats=True,
                                                          reg_a=REG["hybrid"][0], reg_b=REG["hybrid"][1])
        if base == "kiwi":
            return lambda tr, va: N.fit_predict_kiwi(tr, va, feats_map, text_map, kiwi_map, *REG["kiwi"])
        if base == "enc_klue":
            return lambda tr, va: N.fit_predict_encoder(N.ENCODERS["enc_klue"], tr, va, snips, text_map, 0)
        raise SystemExit(base)

    # hybrid_uponly는 hybrid와 같은 확률을 쓰고 임계값만 다르므로 함께 계산한다
    bases = []
    for m in models:
        b = "hybrid" if m == "hybrid_uponly" else m
        if b not in bases:
            bases.append(b)

    new_rows = []
    for base in bases:
        fn = fitter(base)
        report_as = [m for m in models if m == base or (base == "hybrid" and m == "hybrid_uponly")]
        for k in KS:
            n_draw = 1 if k == 24 else draws
            for d in range(n_draw):
                rng = random.Random(f"{SEED}-{k}-{d}")
                probs = {}
                t0 = time.time()
                for fi in range(5):
                    val = set(folds[fi])
                    pool = [v for v in all_vids if v not in val]
                    sub = set(rng.sample(pool, k))
                    tr = [p for p in pairs if p["video_id"] in sub]
                    va = [p for p in pairs if p["video_id"] in val]
                    for p, pr in zip(va, fn(tr, va)):
                        probs[(p["video_id"], p["target"])] = pr
                for m in report_as:
                    _, _, _, res = N.select_thresholds(probs, pairs, gold, folds, uponly=m.endswith("_uponly"))
                    row = {"model": m, "k": k, "draw": d, "f1": round(res["f1"], 4),
                           "precision": round(res["precision"], 4), "recall": round(res["recall"], 4),
                           "flip_rate": round(res["flip_rate"], 4), "down_tp": res["by_dir"]["down"]["tp"]}
                    new_rows.append(row)
                    print(f"  {m:14s} k={k:2d} draw={d}: F1={res['f1']:.1%} ({time.time() - t0:.0f}s)", flush=True)

    # 기존 결과와 합치기 (같은 model은 새 결과로 교체)
    old = []
    if OUT_CSV.exists():
        old = [r for r in eg.read_csv(OUT_CSV) if r["model"] not in models]
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(old + new_rows)
    print(f"→ {OUT_CSV}")


def summarize():
    rows = eg.read_csv(OUT_CSV)
    out = {}
    for r in rows:
        out.setdefault(r["model"], {}).setdefault(int(r["k"]), []).append(float(r["f1"]))
    return out


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

    data = summarize()
    # 범주색 고정 순서 (dataviz 기본 팔레트 1~5번, validate_palette.js 통과), 마커로 2차 구분
    series = [
        ("hybrid", "TF-IDF+규칙 (hybrid)", "#2a78d6", "o"),
        ("hybrid_uponly", "상승 전용 hybrid", "#eb6834", "s"),
        ("kiwi", "hybrid+kiwi 형태소", "#1baf7a", "D"),
        ("tfidf", "TF-IDF", "#eda100", "^"),
        ("enc_klue", "klue/roberta 미세조정", "#e87ba4", "v"),
    ]
    ink, ink2, grid, surf = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=200)
    fig.patch.set_facecolor(surf)
    ax.set_facecolor(surf)

    # LLM 기준선: 학습 영상 0편 (zero-shot, dev 임계값만 CV)
    ax.axhline(0.500, color=ink, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(5.2, 0.508, "LLM stage2 (학습 라벨 0개) 50.0%", color=ink, fontsize=8.5, va="bottom")

    label_y = []
    for key, label, color, marker in series:
        if key not in data:
            continue
        ks = sorted(data[key])
        means = [statistics.mean(data[key][k]) for k in ks]
        lo = [min(data[key][k]) for k in ks]
        hi = [max(data[key][k]) for k in ks]
        ax.fill_between(ks, lo, hi, color=color, alpha=0.12, lw=0, zorder=2)
        ax.plot(ks, means, color=color, lw=2, marker=marker, ms=6.5, zorder=3,
                markeredgecolor=surf, markeredgewidth=1.2, label=label)
        label_y.append([means[-1], label, color])

    # 오른쪽 끝 직접 라벨 (겹치지 않게 최소 간격 확보)
    label_y.sort(key=lambda x: x[0])
    min_gap = 0.022
    for i in range(1, len(label_y)):
        if label_y[i][0] - label_y[i - 1][0] < min_gap:
            label_y[i][0] = label_y[i - 1][0] + min_gap
    for y, label, color in label_y:
        ax.text(25.2, y, label, color=ink2, fontsize=8, va="center")
        ax.plot([24.55, 25.0], [y, y], color=color, lw=2)

    ax.set_xlim(5, 31)
    ax.set_xticks(KS)
    ax.set_ylim(0, 0.6)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("학습에 쓴 dev 영상 수 (편)", color=ink2, fontsize=9)
    ax.set_ylabel("dev OOF Strict F1", color=ink2, fontsize=9)
    ax.grid(axis="y", color=grid, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(grid)
    ax.tick_params(colors=ink2, labelsize=8.5, length=0)
    ax.set_title("비-LLM 베이스라인 학습 곡선 (선: 평균, 음영: 무작위 추출 최소~최대)",
                 color=ink, fontsize=10, loc="left")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False, ncol=2, labelcolor=ink2)
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, facecolor=surf)
    print(f"→ {OUT_PNG}")

    print("\nmodel           " + "  ".join(f"k={k:<5d}" for k in KS))
    for key, *_ in series:
        if key in data:
            print(f"{key:15s} " + "  ".join(f"{statistics.mean(data[key][k]):.1%}  " if k in data[key] else "  -    "
                                           for k in KS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.models:
        main_run(a.models.split(","), a.draws)
    if a.plot:
        plot()
