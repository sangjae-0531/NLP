"""'반대로 하면 꿀' 시뮬레이션: 실력이 전혀 없어도 역지표처럼 보이는 화자가 얼마나 나오나.

귀무 세계: 같은 달(call_month)에 나온 포지션끼리 화자 이름만 무작위로 섞는다 (1,000회).
  → 달별 콜 수·시장 국면·자산 결과는 그대로, 화자와 결과의 연결만 끊는다 = 아무도 실력이 없는 세계.
창: 6개월 이동 창 (콜 월 기준, 1개월씩 이동). 창 안에서 포지션 n ≥ 20인 화자만.
지표 (창마다)
  - 가장 못한 화자의 초과 적중 e (= 적중 − 같은 방향 기대 적중률 p)
  - 원 적중률 50% 미만 화자 수 ("반대로 했으면 더 맞았을" 화자)
  - e ≤ −10%p 화자가 한 명이라도 있나
후속: 실제 데이터에서 창마다 가장 못한 화자를 찾아, 바로 다음 6개월 e (겹치지 않음)를 본다
  → 역지표를 '발견'한 뒤 반대로 하면 통하나.

python3 extract/simulate_inverse.py [--cfg H7_q5_k10] [--n 1000] [--win 6] [--min 20]
→ results/presentation/figures/inverse_*.png, results/inverse_sim.md (화자 익명)
  실명판: data/full/scores/<cfg>/inverse_sim_named.csv (git 밖)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, GRAY, INK, INK2, GRID = "#257de0", "#bdbdbd", "#191919", "#666666", "#e5e5e5"


def window_stats(spk: np.ndarray, hit: np.ndarray, e: np.ndarray, win_idx: list[np.ndarray], nspk: int, mn: int):
    """창마다 (최저 e, 원 적중 50% 미만 화자 수, e≤−0.10 화자 수, 최저 화자 id)."""
    out = np.empty((len(win_idx), 4))
    for w, ix in enumerate(win_idx):
        s = spk[ix]
        n = np.bincount(s, minlength=nspk)
        se = np.bincount(s, weights=e[ix], minlength=nspk)
        sh = np.bincount(s, weights=hit[ix], minlength=nspk)
        ok = n >= mn
        me = np.where(ok, se / np.maximum(n, 1), np.inf)
        mh = np.where(ok, sh / np.maximum(n, 1), np.inf)
        j = int(np.argmin(me))
        out[w] = (me[j], int((mh < 0.5).sum()), int((me <= -0.10).sum()), j)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default="H7_q5_k10")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--win", type=int, default=6)
    ap.add_argument("--min", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()

    pos = pd.read_csv(ROOT / "data/full/scores" / a.cfg / "positions.csv", encoding="utf-8-sig")
    pos["m"] = pd.PeriodIndex(pos["call_month"], freq="M")
    spk_codes, spk_names = pd.factorize(pos["speaker"])
    spk = spk_codes.astype(int)
    hit, e = pos["hit"].values.astype(float), pos["e"].values
    months = pd.period_range(pos.m.min(), pos.m.max(), freq="M")
    starts = months[: len(months) - a.win + 1]
    win_idx = [np.flatnonzero(((pos.m >= s0) & (pos.m <= s0 + a.win - 1)).values) for s0 in starts]
    labels = [f"{s0}~{s0 + a.win - 1}" for s0 in starts]
    nspk = len(spk_names)

    act = window_stats(spk, hit, e, win_idx, nspk, a.min)

    # 귀무: 같은 달 안에서 화자 라벨 섞기
    rng = np.random.default_rng(a.seed)
    month_ix = [np.flatnonzero((pos.m == m).values) for m in months]
    null = np.empty((a.n, len(win_idx), 3))
    for b in range(a.n):
        s2 = spk.copy()
        for ix in month_ix:
            s2[ix] = rng.permutation(spk[ix])
        null[b] = window_stats(s2, hit, e, win_idx, nspk, a.min)[:, :3]

    # 후속: 실제 최저 화자의 다음 창(겹치지 않는 다음 win개월) e
    follow = []
    for w, s0 in enumerate(starts):
        nxt = (pos.m >= s0 + a.win) & (pos.m <= s0 + 2 * a.win - 1) & (spk == int(act[w, 3]))
        if nxt.sum() >= 10:
            follow.append((labels[w], spk_names[int(act[w, 3])], act[w, 0], pos.loc[nxt, "e"].mean(), int(nxt.sum())))
    fol = pd.DataFrame(follow, columns=["window", "speaker", "e_window", "e_next", "n_next"])
    # 공개 저장소: md에는 익명 라벨, 실명판은 git 밖(data/full/)에
    fol.to_csv(ROOT / "data/full/scores" / a.cfg / "inverse_sim_named.csv", index=False, encoding="utf-8-sig")
    anon = {n: f"화자 {chr(65 + i)}" for i, n in enumerate(dict.fromkeys(fol.speaker))}
    fol["speaker"] = fol.speaker.map(anon)

    worst_null_med = np.median(null[:, :, 0], axis=0)
    lo, hi = np.percentile(null[:, :, 0], [5, 95], axis=0)
    pct_rank = (null[:, :, 0] <= act[:, 0]).mean(axis=0)  # 실제 최저 e가 귀무에서 몇 분위
    p_any10_null = (null[:, :, 2] >= 1).mean()
    p_any10_act = (act[:, 2] >= 1).mean()

    md = [f"# '반대로 하면 꿀' 시뮬레이션 ({a.cfg}, {a.win}개월 창, 화자 n ≥ {a.min}, 귀무 {a.n}회)", "",
          "귀무 = 같은 달 포지션끼리 화자 이름을 무작위로 섞은 세계 (아무도 실력이 없음).", "",
          f"- 창 {len(starts)}개 ({labels[0]} ~ {labels[-1]}), 창당 평가 화자 평균 "
          f"{np.mean([(np.bincount(spk[ix], minlength=nspk) >= a.min).sum() for ix in win_idx]):.1f}명",
          f"- 창마다 가장 못한 화자의 e: 실제 평균 {act[:, 0].mean():+.3f} vs 귀무 중앙값 평균 {worst_null_med.mean():+.3f} "
          f"(귀무 90% 범위 평균 [{lo.mean():+.3f}, {hi.mean():+.3f}])",
          f"- 실제 최저 e가 귀무 분포에서 차지하는 위치(낮을수록 우연보다 더 나쁨): 평균 {pct_rank.mean():.0%}, "
          f"귀무 하위 5% 밖으로 나간 창 {int((pct_rank < 0.05).sum())}/{len(starts)}개",
          f"- e ≤ −10%p 화자가 한 명 이상 있는 창: 실제 {p_any10_act:.0%}, 귀무 {p_any10_null:.0%}",
          f"- 원 적중률 50% 미만 화자 수(창 평균): 실제 {act[:, 1].mean():.1f}명, 귀무 {null[:, :, 1].mean():.1f}명",
          "", "## 역지표를 찾은 뒤 반대로 하면? (실제 데이터)", "",
          f"창마다 가장 못한 화자를 골라 다음 {a.win}개월 초과 적중 e를 본다 (n ≥ 10인 {len(fol)}개 창).", "",
          f"- 창 안 e 평균 {fol.e_window.mean():+.3f} → 다음 창 e 평균 **{fol.e_next.mean():+.3f}** "
          f"(다음 창에서도 음수인 비율 {(fol.e_next < 0).mean():.0%})",
          "- 반대로 하려면 다음 창 e가 계속 크게 음수여야 한다.", "",
          "| 창 | 최저 화자 | 창 안 e | 다음 창 e | 다음 창 n |", "|---|---|---:|---:|---:|"]
    md += [f"| {r.window} | {r.speaker} | {r.e_window:+.3f} | {r.e_next:+.3f} | {r.n_next} |" for r in fol.itertuples()]
    (ROOT / "results/inverse_sim.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:12]))

    # 그림: 창별 최저 화자 e, 실제 vs 귀무 90% 범위
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    x = np.arange(len(starts))
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=200)
    ax.fill_between(x, lo * 100, hi * 100, color=GRAY, alpha=0.45, lw=0, label="실력 없는 세계 (귀무) 90% 범위")
    ax.plot(x, worst_null_med * 100, color=INK2, lw=1.2, ls="--", label="귀무 중앙값")
    ax.plot(x, act[:, 0] * 100, color=BLUE, lw=2, marker="o", ms=4.5, mec="white", mew=1, label="실제 데이터")
    ax.axhline(0, color=INK2, lw=0.9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    step = max(1, len(x) // 8)
    ax.set_xticks(x[::step], [str(s0) for s0 in starts[::step]])
    ax.set_xlabel(f"{a.win}개월 창 시작 월", color=INK2, fontsize=8.5)
    ax.set_ylabel("가장 못한 화자의 초과 적중 e (%p)", color=INK2, fontsize=8.5)
    ax.set_title("'역지표'처럼 보이는 화자는 실력이 없어도 매번 나온다", color=INK, fontsize=11, loc="left", pad=20)
    ax.text(0, 1.02, f"창마다 n ≥ {a.min}인 화자 중 최저 e · 귀무 = 같은 달 콜끼리 화자 이름을 섞음 ({a.n}회)",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    out = ROOT / "results/presentation/figures/inverse_indicator_sim.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print(f"→ {out}")

    # 그림 2: 역지표를 찾은 창 → 다음 창 (기울기 그림)
    fig, ax = plt.subplots(figsize=(4.8, 4.2), dpi=200)
    for r in fol.itertuples():
        ax.plot([0, 1], [r.e_window * 100, r.e_next * 100], color=GRAY, lw=1, marker="o", ms=3.5, zorder=1)
    m0, m1 = fol.e_window.mean() * 100, fol.e_next.mean() * 100
    ax.plot([0, 1], [m0, m1], color=BLUE, lw=2.6, marker="o", ms=8, mec="white", mew=1.5, zorder=3)
    ax.text(-0.06, m0, f"{m0:+.1f}%p", ha="right", va="center", fontsize=9, color=INK)
    ax.text(1.06, m1, f"{m1:+.1f}%p", ha="left", va="center", fontsize=9, color=INK)
    ax.axhline(0, color=INK2, lw=0.9)
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(-0.45, 1.45)
    ax.set_xticks([0, 1], [f"'역지표'로 찍힌\n{a.win}개월", f"바로 다음\n{a.win}개월"])
    ax.set_ylabel("초과 적중 e (%p)", color=INK2, fontsize=8.5)
    ax.set_title("찾고 나면 사라진다", color=INK, fontsize=11, loc="left", pad=20)
    ax.text(0, 1.02, f"창마다 가장 못한 화자 {len(fol)}건 (회색), 평균 (파랑) · 다음 창 음수 {(fol.e_next < 0).mean():.0%}",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    fig.tight_layout()
    out2 = out.with_name("inverse_followup.png")
    fig.savefig(out2, facecolor="white")
    print(f"→ {out2}")


if __name__ == "__main__":
    main()
