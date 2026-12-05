"""이벤트 타임 보조 회귀 + 역인과 통제 (설계안 p.8).

설계안: "이벤트 타임 보조 분석은 발언별 보유기간 초과수익률을 직전 형성 시점 점수에 회귀한다."
        "역인과 통제: 유튜버가 이미 오른 시장을 따라 말했을 수 있다. 발언 직전 20거래일 수익률을
        통제한 이벤트 타임 회귀로 확인한다." 표준오차는 날짜·유튜버 이중 클러스터링.

입력: score.py 산출물 data/full/scores/<cfg>/positions.csv, monthly_scores.csv + 가격.
대상: 형성 점수가 있는 포지션(분위 배정된 것)만.

변수
- 종속 (발언 방향 부호 적용, 보유 H거래일)
  - xret: 보유 수익률 − 같은 자산·같은 방향의 진입 전 평균 H일 수익률 (p_j와 같은 창, point-in-time)
  - e   : hit − p (점수에 쓰는 초과 적중)
- 설명
  - z_score: 직전 형성 월 점수 S̃ (표본 표준화, 1 SD당 계수)
  - pre20 : 발언 방향 부호를 적용한 진입 직전 20거래일 수익률(%) — 양수면 이미 말한 방향으로 움직인 뒤의 콜
- 모형 (1) z_score  (2) z_score + pre20  (3) z_score + pre20 + z_score×pre20
- 서술: 콜 방향이 직전 추세를 따르는 비율 vs 같은 자산 무조건 비율, 화자 분위별 추세 추종 비율

python3 extract/event_time.py            # 6개 설정 전부
→ results/event_time.md, results/event_time.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import ROOT, load_prices  # noqa: E402

PRE = 20
CONFIGS = ["H7_q5_k10", "H3_q5_k10", "H5_q5_k10", "H7_q3_k10", "H7_q5_k5", "H7_q5_k20"]
OUT = ROOT / "results"


def add_vars(pos: pd.DataFrame, px: dict, H: int) -> pd.DataFrame:
    pre, xexp, base_trend = [], [], []
    cache = {}
    for tk, i0, d, sa in zip(pos.ticker, pos.i0, pos.dir, pos.asset_sign):
        if tk not in cache:
            v = px[tk].values
            hret = sa * (v[H:] / v[:-H] - 1)
            r20 = sa * (v[PRE:] / v[:-PRE] - 1)  # r20[i]: i → i+PRE
            cache[tk] = (v, np.concatenate([[0], np.cumsum(hret)]), np.concatenate([[0], np.cumsum(r20 > 0)]))
        v, hcum, upcum = cache[tk]
        p20 = sa * (v[i0] / v[i0 - PRE] - 1)
        nwin = i0 - H + 1  # score.py와 같은 창 (끝 인덱스 ≤ i0)
        pre.append(d * p20)
        xexp.append(d * hcum[nwin] / nwin)
        n20 = i0 - PRE + 1  # 진입 전 20일 창 가운데 상승으로 끝난 비율
        base_trend.append(upcum[n20] / n20)
    pos = pos.copy()
    pos["pre20"] = np.array(pre) * 100
    pos["xret"] = (pos["ret"] - np.array(xexp)) * 100
    pos["follow"] = (pos["pre20"] > 0).astype(int)  # 콜 방향 = 직전 20일 방향
    pos["base_up20"] = base_trend
    return pos


def twoway(y, X, g1, g2):
    X = sm.add_constant(X)
    groups = np.column_stack([pd.factorize(g1)[0], pd.factorize(g2)[0]])
    return sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": groups})


def run(cfg: str, px: dict) -> tuple[list[dict], list[str]]:
    H = int(cfg.split("_")[0][1:])
    d = ROOT / "data/full/scores" / cfg
    pos = pd.read_csv(d / "positions.csv", encoding="utf-8-sig", parse_dates=["entry_date"])
    sc = pd.read_csv(d / "monthly_scores.csv", encoding="utf-8-sig")
    pos = add_vars(pos, px, H)
    pos = pos.merge(sc[["apply_month", "speaker", "score", "q"]],
                    left_on=["call_month", "speaker"], right_on=["apply_month", "speaker"], how="inner")
    pos["z_score"] = (pos["score"] - pos["score"].mean()) / pos["score"].std(ddof=1)
    pos["zxpre"] = pos["z_score"] * pos["pre20"]
    nq = int(pos.q.max())

    rows, md = [], [f"\n## {cfg} (포지션 {len(pos):,}, 화자 {pos.speaker.nunique()}명, 진입일 {pos.entry_date.nunique()}일)\n"]
    # 서술: 추세 추종
    up = pos[pos.dir == 1]
    dn = pos[pos.dir == -1]
    md.append(f"- 콜 방향이 직전 {PRE}일 방향과 같은 비율: {pos.follow.mean():.1%} "
              f"(up 콜 {up.follow.mean():.1%} vs 같은 자산 무조건 상승 비율 {up.base_up20.mean():.1%}; "
              f"down 콜 {dn.follow.mean():.1%} vs 무조건 하락 비율 {1 - dn.base_up20.mean():.1%})")
    md.append(f"- 방향 부호 적용 직전 {PRE}일 수익률 평균 {pos.pre20.mean():+.2f}% "
              f"(up {up.pre20.mean():+.2f}%, down {dn.pre20.mean():+.2f}%)")
    fq = pos.groupby("q").agg(follow=("follow", "mean"), pre20=("pre20", "mean"), n=("q", "size"))
    md.append("- 분위별 추세 추종: " + ", ".join(f"Q{q} {r.follow:.0%}/{r.pre20:+.1f}% (n={int(r.n):,})"
                                          for q, r in fq.iterrows()))
    md.append("")
    md.append("| 종속 | 모형 | z_score | pre20 | z×pre20 | N |")
    md.append("|---|---|---|---|---|---|")
    specs = [("(1)", ["z_score"]), ("(2)", ["z_score", "pre20"]), ("(3)", ["z_score", "pre20", "zxpre"])]
    for yv in ("xret", "e"):
        for name, xs in specs:
            f = twoway(pos[yv].values, pos[xs].values, pos.entry_date, pos.speaker)
            cell = {}
            for i, x in enumerate(xs, start=1):
                cell[x] = f"{f.params[i]:+.4f} ({f.tvalues[i]:.2f})"
                rows.append(dict(config=cfg, y=yv, model=name, var=x, coef=f.params[i], t=f.tvalues[i],
                                 p=f.pvalues[i], n=int(f.nobs)))
            md.append(f"| {yv} | {name} | {cell.get('z_score', '')} | {cell.get('pre20', '')} | "
                      f"{cell.get('zxpre', '')} | {int(f.nobs):,} |")
    # 분위 더미판 (Q1 대비 Q_last), pre20 통제 전후
    pos["top"] = (pos.q == 1).astype(int)
    sub = pos[pos.q.isin([1, nq])]
    for xs, lab in ((["top"], "Q1−Q%d" % nq), (["top", "pre20"], "Q1−Q%d +pre20" % nq)):
        f = twoway(sub["xret"].values, sub[xs].values, sub.entry_date, sub.speaker)
        rows.append(dict(config=cfg, y="xret", model=lab, var="top", coef=f.params[1], t=f.tvalues[1],
                         p=f.pvalues[1], n=int(f.nobs)))
        md.append(f"| xret | {lab} | top {f.params[1]:+.3f} ({f.tvalues[1]:.2f}) | "
                  f"{(f'{f.params[2]:+.4f} ({f.tvalues[2]:.2f})' if len(xs) > 1 else '')} |  | {int(f.nobs):,} |")
    return rows, md


def main():
    cfgs = sys.argv[1:] or CONFIGS
    need = set()
    for c in cfgs:
        need |= set(pd.read_csv(ROOT / "data/full/scores" / c / "positions.csv", usecols=["ticker"],
                                encoding="utf-8-sig").ticker)
    px = load_prices(need)
    md = ["# 이벤트 타임 회귀 · 역인과 통제",
          "",
          f"종속: xret = 방향 부호 보유 H일 수익률 − 같은 자산·방향의 진입 전 평균 H일 수익률(%), e = hit − p.",
          f"설명: z_score = 직전 형성 월 점수(표준화), pre20 = 방향 부호 직전 {PRE}거래일 수익률(%).",
          "괄호는 t값, 진입일·화자 이중 군집 표준오차. 화자 군집이 39개 안팎이라 t값은 낙관적일 수 있음."]
    rows = []
    for c in cfgs:
        r, m = run(c, px)
        rows += r
        md += m
        print("\n".join(m))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "event_time.csv", index=False, encoding="utf-8-sig")
    (OUT / "event_time.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n→ {OUT / 'event_time.md'}")


if __name__ == "__main__":
    main()
