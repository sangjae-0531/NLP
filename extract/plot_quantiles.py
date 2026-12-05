"""분위 단조성 그림: score.py가 만든 daily_returns.csv에서 분위별 3팩터 α(연율, NW5 95% CI).

python3 extract/plot_quantiles.py
→ results/figures/quantile_alpha_main.png      (메인 H7·5분위·k10)
  results/figures/quantile_alpha_robust.png    (강건성 6개 설정 small multiples)
  results/figures/quantile_cumret_main.png     (메인 분위별 누적 수익률)
  results/quantile_alpha.csv                   (그림에 쓴 수치)

단조성 요약: 분위 번호(1=상위 화자)에 대한 α 기울기와 Spearman(α, 분위).
P1이 상위(따라 하기), P_n이 하위(반대로) — 실력이 지속되면 α가 P1→P_n으로 내려가야 한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "data/full/scores"
FIG = ROOT / "results/figures"
FACT = ["KOSPI", "SPX", "GOLD"]
MAIN = "H7_q5_k10"
CONFIGS = [  # (폴더, 제목)
    ("H7_q5_k10", "메인 H7·5분위·k10"),
    ("H3_q5_k10", "보유 3일"),
    ("H5_q5_k10", "보유 5일"),
    ("H7_q3_k10", "3분위"),
    ("H7_q5_k5", "k=5"),
    ("H7_q5_k20", "k=20"),
]
# dataviz 기본 팔레트: 막대 blue, 0선·잉크
BLUE, INK, INK2, GRID = "#257de0", "#191919", "#666666", "#e5e5e5"


def alphas(cfg: str) -> pd.DataFrame:
    d = pd.read_csv(SCORES / cfg / "daily_returns.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
    qs = sorted(c for c in d.columns if c[0] == "P" and c[1:].isdigit())
    X = sm.add_constant(d[FACT].values)
    rows = []
    for c in qs + ["LS"]:
        f = sm.OLS(d[c].values, X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        a, se = f.params[0] * 252, f.bse[0] * 252
        rows.append(dict(config=cfg, port=c, alpha=a, se=se, t=f.tvalues[0],
                         lo=a - 1.96 * se, hi=a + 1.96 * se, mean=d[c].mean() * 252))
    return pd.DataFrame(rows)


def monotone(df: pd.DataFrame) -> tuple[float, float, float]:
    q = df[df.port != "LS"]
    rank = q.port.str[1:].astype(int).values
    slope = np.polyfit(rank, q.alpha.values, 1)[0]
    rho = stats.spearmanr(rank, q.alpha.values)[0]
    return slope, rho, len(q)


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic", "Malgun Gothic"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=INK2, lw=0.9)


def bars(ax, df: pd.DataFrame, labels=True):
    q = df[df.port != "LS"].reset_index(drop=True)
    n = len(q)
    x = np.arange(n)
    ax.bar(x, q.alpha * 100, width=0.55, color=BLUE, zorder=2)
    ax.errorbar(x, q.alpha * 100, yerr=1.96 * q.se * 100, fmt="none", ecolor=INK2, elinewidth=1.1, capsize=3, zorder=3)
    names = [f"P{i + 1}" for i in range(n)]
    names[0] += "\n(상위)"
    names[-1] += "\n(하위)"
    ax.set_xticks(x, names)
    if labels:
        for i, r in q.iterrows():
            y = r.hi * 100 if r.alpha >= 0 else r.lo * 100
            ax.text(i, y + (1.2 if r.alpha >= 0 else -1.2), f"{r.alpha:+.1%}", ha="center",
                    va="bottom" if r.alpha >= 0 else "top", fontsize=7.5, color=INK)
    style(ax)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    all_df = pd.concat([alphas(c) for c, _ in CONFIGS], ignore_index=True)
    all_df.to_csv(ROOT / "results/quantile_alpha.csv", index=False, encoding="utf-8-sig")

    print("| 설정 | P1…Pn α(연) | LS α (t) | 기울기(분위당) | Spearman |")
    print("|---|---|---|---|---|")
    summ = {}
    for c, title in CONFIGS:
        df = all_df[all_df.config == c]
        slope, rho, n = monotone(df)
        ls = df[df.port == "LS"].iloc[0]
        summ[c] = (slope, rho)
        qa = " / ".join(f"{a:+.1%}" for a in df[df.port != "LS"].alpha)
        print(f"| {title} | {qa} | {ls.alpha:+.1%} ({ls.t:.2f}) | {slope:+.1%} | {rho:+.2f} |")

    plt = setup_plt()

    # 1) 메인
    df = all_df[all_df.config == MAIN]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=200)
    bars(ax, df)
    ls = df[df.port == "LS"].iloc[0]
    ax.set_ylabel("3팩터 α (연율, %)", color=INK2, fontsize=9)
    ax.set_title("화자 분위별 3팩터 α — 단조 감소 없음", color=INK, fontsize=11, loc="left", pad=22)
    ax.margins(y=0.12)
    ax.text(0, 1.02, f"보유 7거래일 · 5분위 · k=10 · 막대=α, 선=NW(5) 95% CI · "
                    f"LS(P1-P5) α {ls.alpha:+.1%}, t={ls.t:.2f}",
            transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")
    fig.tight_layout()
    fig.savefig(FIG / "quantile_alpha_main.png", facecolor="white")
    plt.close(fig)

    # 2) 강건성 small multiples, 같은 y축
    lo = all_df[all_df.port != "LS"].lo.min() * 100 - 4
    hi = all_df[all_df.port != "LS"].hi.max() * 100 + 4
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 5.6), dpi=200, sharey=True)
    for ax, (c, title) in zip(axes.flat, CONFIGS):
        d = all_df[all_df.config == c]
        bars(ax, d, labels=False)
        ls = d[d.port == "LS"].iloc[0]
        slope, rho = summ[c]
        ax.set_ylim(lo, hi)
        ax.set_title(title, color=INK, fontsize=9.5, loc="left")
        ax.text(0.02, 0.97, f"LS α {ls.alpha:+.1%} (t={ls.t:.2f})\nSpearman {rho:+.2f}",
                transform=ax.transAxes, fontsize=7, color=INK2, va="top")
    for ax in axes[:, 0]:
        ax.set_ylabel("3팩터 α (연율, %)", color=INK2, fontsize=8.5)
    fig.suptitle("설정별 분위 α — 어느 설정에서도 상위 분위가 하위보다 높지 않음",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "quantile_alpha_robust.png", facecolor="white")
    plt.close(fig)

    # 3) 메인 누적 수익률 (분위는 순서형: 같은 파랑 계열 밝→어둡, 상위=가장 진함)
    d = pd.read_csv(SCORES / MAIN / "daily_returns.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
    ramp = ["#0d3c78", "#1a5cae", "#257de0", "#6aa8ec", "#a9cdf5"]  # P1→P5
    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=200)
    for i in range(5):
        cr = (1 + d[f"P{i + 1}"]).cumprod() - 1
        ax.plot(cr.index, cr * 100, color=ramp[i], lw=1.6, label=f"P{i + 1}" + (" (상위)" if i == 0 else " (하위)" if i == 4 else ""))
    style(ax)
    ax.set_ylabel("누적 수익률 (%)", color=INK2, fontsize=9)
    ax.set_title("분위별 누적 수익률 (메인 설정, 비용 전)", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=7.5, labelcolor=INK2, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "quantile_cumret_main.png", facecolor="white")
    plt.close(fig)
    print(f"\n그림 → {FIG}")


if __name__ == "__main__":
    main()
