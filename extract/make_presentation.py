"""발표용 표·그림 묶음 → results/presentation/

python3 extract/make_presentation.py   (먼저 score.py 각 설정, plot_quantiles.py, event_time.py 실행)

만드는 것
- tables.md            : 슬라이드 순서별 표 (데이터 깔때기, 추출 비교, 메인 포트폴리오, 강건성 종합)
- robustness.csv       : 강건성 설정별 LS α·CI·순열 p·지속성
- figures/extraction_dev_test.png : 추출 모델 dev→test Strict F1 (일반화 격차)
- figures/robustness_forest.png   : 설정별 LS 3팩터 α와 95% CI
- figures/ 에 기존 그림 복사 (learning_curve, quantile_*)

추출 비교 수치는 data/gold/results_extraction_test.md §0 표에서 옮긴 값이다 (test는 모델마다 1회 평가).
"""
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data/full/scores"
OUT = ROOT / "results/presentation"
FIG = OUT / "figures"
FACT = ["KOSPI", "SPX", "GOLD"]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#eb6834", "#191919", "#666666", "#e5e5e5"

# (그룹, 라벨, 폴더, 열)
ROBUST = [
    ("메인", "메인 (H7·5분위·k10·c* 4.5)", "H7_q5_k10", "LS"),
    ("보유 기간", "보유 3일", "H3_q5_k10", "LS"),
    ("보유 기간", "보유 5일", "H5_q5_k10", "LS"),
    ("점수·분위", "3분위", "H7_q3_k10", "LS"),
    ("점수·분위", "k = 5", "H7_q5_k5", "LS"),
    ("점수·분위", "k = 20", "H7_q5_k20", "LS"),
    ("형성 창", "12개월 롤링", "H7_q5_k10_w12", "LS"),
    ("형성 창", "고정 분할 (2025-03~ 검정)", "H7_q5_k10_split2025-03", "LS"),
    ("형성 창", "고정 분할 (2025-08~ 검정)", "H7_q5_k10_split2025-08", "LS"),
    ("콜 정의", "c* ≥ 7 (콜 상위 75%)", "H7_q5_k10_c7", "LS"),
    ("콜 정의", "c* ≥ 10.25 (상위 50%)", "H7_q5_k10_c10.25", "LS"),
    ("콜 정의", "c* 없음 (전체 up/down)", "H7_q5_k10_c0", "LS"),
    ("거래비용", "왕복 0.1%", "H7_q5_k10", "LS_cost0.1%"),
    ("거래비용", "왕복 0.2%", "H7_q5_k10", "LS_cost0.2%"),
]
# 롤링 창은 다른 설정에도 돌렸다 (표에만)
ROBUST_EXTRA = [("형성 창", f"12개월 롤링 · {lab}", f"{d}_w12", "LS") for _, lab, d, _ in ROBUST[1:6]]

EXTRACT = [  # 모델, 종류, dev OOF F1, test F1  (results_extraction_test.md §0)
    ("stage2 (2단계 LLM)", "LLM", 50.0, 64.7),
    ("v5 (1-pass LLM)", "LLM", 45.9, 53.3),
    ("v7b (1-pass LLM)", "LLM", 36.8, 52.6),
    ("상승 전용 hybrid", "비-LLM", 43.2, 42.6),
    ("상승 전용 kiwi", "비-LLM", 41.2, 40.0),
    ("TF-IDF+규칙", "비-LLM", 45.8, 35.8),
    ("hybrid+kiwi", "비-LLM", 47.8, 32.6),
    ("klue/roberta", "비-LLM", 25.4, 27.8),
    ("규칙·사전", "비-LLM", 46.2, 25.0),
    ("TF-IDF", "비-LLM", 36.5, 24.8),
    ("kcbert", "비-LLM", 20.2, 14.4),
]


def alpha(r: pd.Series, fac: pd.DataFrame):
    f = sm.OLS(r.values, sm.add_constant(fac.values)).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
    return f.params[0] * 252, f.bse[0] * 252, f.tvalues[0]


def grab(text: str, pat: str):
    m = re.search(pat, text)
    return float(m.group(1)) if m else np.nan


def robustness() -> pd.DataFrame:
    rows = []
    for grp, lab, d, col in ROBUST + ROBUST_EXTRA:
        dr = pd.read_csv(S / d / "daily_returns.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
        txt = (S / d / "summary.md").read_text(encoding="utf-8")
        a, se, t = alpha(dr[col], dr[FACT])
        rows.append(dict(
            group=grp, label=lab, config=d, series=col, alpha=a, lo=a - 1.96 * se, hi=a + 1.96 * se, t=t,
            perm_p=grab(txt, r"양측 p=([0-9.]+)") if col == "LS" else np.nan,
            monthly_rho=grab(txt, r"월별 Spearman.*?평균 ([+-][0-9.]+)"),
            half_rho=grab(txt, r"순위상관: ([+-][0-9.]+)"),
            positions=int(re.search(r"포지션 ([0-9,]+)", txt).group(1).replace(",", "")),
            start=dr.index[0].date(), days=len(dr), extra=(grp, lab, d, col) in ROBUST_EXTRA,
        ))
    return pd.DataFrame(rows)


def funnel() -> list[str]:
    v = pd.read_csv(ROOT / "data/full/video_speakers.csv", encoding="utf-8-sig")
    m = pd.read_csv(ROOT / "data/full/stage2_batch/manifest.csv", encoding="utf-8-sig")
    p = pd.read_csv(ROOT / "data/full/calls/pairs_all.csv", encoding="utf-8-sig")
    c = pd.read_csv(ROOT / "data/full/calls/calls.csv", encoding="utf-8-sig")
    pos = pd.read_csv(S / "H7_q5_k10/positions.csv", encoding="utf-8-sig")
    st = p.status.value_counts()
    inc = v[v.include_in_extract == 1]
    return [
        "| 단계 | 수 | 비고 |", "|---|---:|---|",
        f"| 수집 영상 | {len(v):,} | 메인 채널 {int((v.source == 'main').sum()):,} · 게스트 출연 {int((v.source == 'guest').sum()):,}, "
        f"{m.upload_date.min()} ~ {m.upload_date.max()} |",
        f"| 추출 대상 영상 | {len(inc):,} | 중복 풀버전·편집본·다인 패널 등 제외 |",
        f"| 화자 | {pos.speaker.nunique()} | 메인 채널 {v[v.source == 'main'].channel.nunique()} + 게스트 25 (화자표 v3.1) |",
        f"| (영상, 대상) 쌍 | {len(m):,} | 영상 {m.video_id.nunique():,}편 × 70개 자산 그룹 사전 매칭 |",
        f"| → 콜 아님 / neutral / c* 미달 | {st.get('no_call', 0):,} / {st.get('neutral', 0):,} / {st.get('ud_below_cstar', 0):,} | 결과 없음 {st.get('no_result', 0)}건 제외 |",
        f"| **콜** (up/down, c* ≥ 4.5) | **{len(c):,}** | up {int((c.direction == 'up').sum()):,} / down {int((c.direction == 'down').sum()):,}, 영상 {c.video_id.nunique():,}편 |",
        f"| **포지션** (보유 7거래일) | **{len(pos):,}** | 같은 화자·티커 반복 합침, up {int((pos.dir == 1).sum()):,} / down {int((pos.dir == -1).sum()):,} |",
    ]


def main_table() -> list[str]:
    dr = pd.read_csv(S / "H7_q5_k10/daily_returns.csv", index_col=0, parse_dates=True, encoding="utf-8-sig")
    out = ["| 포트폴리오 | 연 평균 | 연 변동성 | 샤프 | 3팩터 α | t (NW5) |", "|---|---:|---:|---:|---:|---:|"]
    names = {"P1": "P1 (상위)", "P5": "P5 (하위)", "LS": "**LS = P1 − P5**", "ALL": "전체 콜 동일 규칙"}
    for c in ["P1", "P2", "P3", "P4", "P5", "LS", "ALL"]:
        r = dr[c]
        sd = r.std(ddof=1) * np.sqrt(252)
        a, _, t = alpha(r, dr[FACT])
        out.append(f"| {names.get(c, c)} | {r.mean() * 252:+.1%} | {sd:.1%} | {r.mean() * 252 / sd:.2f} | {a:+.1%} | {t:.2f} |")
    return out


def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for name in ("AppleGothic", "Apple SD Gothic Neo", "NanumGothic"):
        if any(name == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def style(ax, grid_axis="x"):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    (ax.xaxis if grid_axis == "x" else ax.yaxis).grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_forest(rb: pd.DataFrame, plt):
    d = rb[~rb.extra].reset_index(drop=True)
    n = len(d)
    gaps = (d.group != d.group.shift()).cumsum().values - 1  # 그룹 번호, 그룹 사이 간격용
    y = -(np.arange(n) + gaps * 0.6)
    fig, ax = plt.subplots(figsize=(7.6, 5.6), dpi=200)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.hlines(y, d.lo * 100, d.hi * 100, color=BLUE, lw=2)
    ax.plot(d.alpha * 100, y, "o", color=BLUE, ms=6, mec="white", mew=1.5, zorder=3)
    ax.set_yticks(y, d.label)
    for yi, (_, r) in zip(y, d.iterrows()):
        tail = f"{r.alpha:+.1%}  t={r.t:.2f}" + (f"  p={r.perm_p:.2f}" if np.isfinite(r.perm_p) else "")
        ax.text(d.hi.max() * 100 + 2, yi, tail, va="center", fontsize=7.5, color=INK)
    prev = None
    for yi, g in zip(y, d.group):
        if g != prev:
            ax.text(-0.02, yi + 0.62, g, transform=ax.get_yaxis_transform(), ha="right", fontsize=7.5,
                    color=INK2)
            prev = g
    style(ax)
    ax.set_xlim(d.lo.min() * 100 - 3, d.hi.max() * 100 + 26)
    ax.set_xlabel("롱숏(P1-P5) 3팩터 α, 연율 % · 선 = NW(5) 95% CI · p = 순열 검정 양측", color=INK2, fontsize=8)
    ax.set_title("비용 전 롱숏 α는 어떤 설정에서도 0과 구분되지 않는다 (비용은 더 깎을 뿐)", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "robustness_forest.png", facecolor="white")
    plt.close(fig)


def fig_extraction(plt):
    d = pd.DataFrame(EXTRACT, columns=["model", "kind", "dev", "test"])
    y = -np.arange(len(d), dtype=float)
    y[3:] -= 0.6
    fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
    for yi, r in zip(y, d.itertuples()):
        col = BLUE if r.kind == "LLM" else ORANGE
        big = abs(r.test - r.dev) >= 3  # 짧은 변화는 화살촉 없이 선만
        ax.annotate("", xy=(r.test, yi), xytext=(r.dev, yi),
                    arrowprops=dict(arrowstyle="-|>" if big else "-", color=col, lw=1.6, shrinkA=4, shrinkB=3))
        ax.plot(r.dev, yi, "o", ms=6, mfc="white", mec=col, mew=1.6, zorder=3)
        ax.plot(r.test, yi, "o", ms=7, color=col, mec="white", mew=1.2, zorder=4)
        ax.text(max(r.dev, r.test) + 1.5, yi, f"{r.test:.1f}% ({r.test - r.dev:+.1f}%p)", va="center",
                fontsize=7.5, color=INK)
    ax.set_yticks(y, d.model)
    style(ax)
    ax.set_xlim(10, 78)
    ax.set_xlabel("Strict F1 (%) · 빈 원 = dev 5-fold OOF, 채운 원 = 봉인된 test 30편", color=INK2, fontsize=8)
    ax.text(-0.02, y[0] + 0.62, "LLM", transform=ax.get_yaxis_transform(), ha="right", fontsize=8,
            color=BLUE)
    ax.text(-0.02, y[3] + 0.62, "비-LLM", transform=ax.get_yaxis_transform(), ha="right", fontsize=8,
            color=ORANGE)
    ax.set_title("dev에선 비슷했지만, 새 영상(test)에선 LLM이 크게 앞선다", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "extraction_dev_test.png", facecolor="white")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rb = robustness()
    rb.to_csv(OUT / "robustness.csv", index=False, encoding="utf-8-sig")
    plt = setup_plt()
    fig_forest(rb, plt)
    fig_extraction(plt)
    for src in [ROOT / "data/gold/figures/learning_curve.png", *(ROOT / "results/figures").glob("quantile_*.png")]:
        shutil.copy(src, FIG / src.name)

    et = pd.read_csv(ROOT / "results/event_time.csv", encoding="utf-8-sig")
    et = et[et.config == "H7_q5_k10"]

    def etc(y, model, var):
        r = et[(et.y == y) & (et.model == model) & (et["var"] == var)].iloc[0]
        return f"{r.coef:+.3f} (t={r.t:.2f})"

    md = ["# 발표용 표 (자동 생성: `python3 extract/make_presentation.py`)", "",
          "그림은 `figures/`. 수치 원본: `data/full/scores/*/summary.md`, `data/gold/results_extraction_test.md`, "
          "`results/event_time.md`.", "",
          "## 1. 데이터 깔때기", ""] + funnel() + [
          "", "## 2. 발언 추출: dev → test 일반화 (그림 `extraction_dev_test.png`, `learning_curve.png`)", "",
          "| 모델 | 종류 | dev OOF F1 | test F1 | 변화 |", "|---|---|---:|---:|---:|"]
    for mname, kind, dv, ts in EXTRACT:
        md.append(f"| {mname} | {kind} | {dv:.1f}% | {ts:.1f}% | {ts - dv:+.1f}%p |")
    md += ["", "- test에서 stage2 − 비-LLM 8종: Strict F1 +22~+50%p, 모두 p < 0.02 (쌍대 영상 부트스트랩)",
           "- down 콜 8건: stage2 4/8, 비-LLM 전부 0/8 · 확신도(logprob margin) ROC-AUC 0.735",
           "- gpt-5-mini(사후): 필터 없이 F1 64.4%, gpt-4.1-mini+c*와 같음 (p=0.98)",
           "", "## 3. 점수: 초과 적중과 지속성 (메인 H7·5분위·k10)", "",
           "| 지표 | 값 |", "|---|---|",
           "| 원 적중률 vs 기대 적중률 p | 54.1% vs 54.8% → 초과 적중 e = −0.007 |",
           "| 화자별 e, 날짜 군집 \\|t\\|>1.96 | 양수 0명, 음수 2명 / 39명 |",
           "| 월별 Spearman (t월 점수 → t+1월 e) | −0.041 (t = −1.03, 양수 38%, 26개월) |",
           "| 앞/뒤 절반 점수 순위상관 | −0.145 (p = 0.38, 38명) |",
           "", "## 4. 포트폴리오 (메인, 2024-08-02 ~ 2026-10-14, 그림 `quantile_alpha_main.png`)", ""] + main_table() + [
           "", "- LS 팩터 노출: KOSPI +0.12, **SPX −0.38 (t=−5.8)**, GOLD +0.07 · Treynor-Mazuy γ ≈ 0",
           "- 순열 검정 1,000회 양측 p = 0.31 · 비용 0.1% 반영 α −16.7%",
           "", "## 5. 역인과 통제 · 이벤트 타임 회귀 (메인, 진입일·화자 이중 군집)", "",
           "| 종속 | z_score | + pre20 통제 후 z_score | pre20 |", "|---|---:|---:|---:|",
           f"| xret (%) | {etc('xret', '(1)', 'z_score')} | {etc('xret', '(2)', 'z_score')} | {etc('xret', '(2)', 'pre20')} |",
           f"| e | {etc('e', '(1)', 'z_score')} | {etc('e', '(2)', 'z_score')} | {etc('e', '(2)', 'pre20')} |",
           "", "- 콜은 추세를 따른다: up 콜 66.6%가 직전 20일 상승 뒤 (같은 자산 평소 59.1%)",
           "- 하지만 직전 수익률은 이후 수익률을 예측하지 못하고, 통제해도 점수 계수가 그대로",
           "- 점수 계수의 약한 음(−)은 H3에서 사라지고 분위 더미로는 유의하지 않음 → 유의하다고 주장하지 않음",
           "", "## 6. 강건성 종합 (그림 `robustness_forest.png`, `quantile_alpha_robust.png`)", "",
           "| 그룹 | 설정 | 포지션 | LS α | 95% CI | t | 순열 p | 월별 ρ |", "|---|---|---:|---:|---|---:|---:|---:|"]
    for r in rb.itertuples():
        md.append(f"| {r.group} | {r.label} | {r.positions:,} | {r.alpha:+.1%} | [{r.lo:+.1%}, {r.hi:+.1%}] | "
                  f"{r.t:.2f} | {'' if np.isnan(r.perm_p) else f'{r.perm_p:.2f}'} | {r.monthly_rho:+.3f} |")
    (OUT / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"→ {OUT}")
    print(rb[["label", "alpha", "t", "perm_p"]].to_string())


if __name__ == "__main__":
    main()
