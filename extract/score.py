"""콜 목록 → 포지션 → 인간지표 점수 → 롱숏 포트폴리오와 알파 검정.

설계: 문서/NLP 파이널 프로젝트(인간지표 팩터) 설계안.pdf (README §4–5). 그 뒤 바뀐 점:
- 보유 기간: 모든 콜에 공통 H거래일 (메인 7, 강건성 3·5). 자산 자체의 거래일로 센다.
- 자산: 대상 그룹 티커를 직접 매매 (ETF 매핑 대신). 해외 종목 포함. 수익률은 현지 통화.
- 진입: 업로드 시각이 없어 날짜만 쓴다. 한국·아시아 자산은 업로드 다음 거래일 종가,
  그 밖(미국·코인·환율·선물)은 업로드일(KST) 당일 이후 첫 종가. 미국 날짜 D의 종가는 KST D+1 새벽이라
  KST D에 올라온 영상보다 늦다.
- 같은 화자·같은 티커 반복: 첫 콜(앵커) 진입 뒤 H거래일 안에 진입하는 콜은 하나로 합친다.
  묶음 안에 방향이 엇갈리면 묶음 전체를 뺀다.
- 화자: data/full/video_speakers.csv의 speaker 열 (화자표 v3.1, 메인 채널 게스트 출연분은 게스트).

점수 (설계안 그대로)
- hit_j = 보유 수익률이 발언 방향이면 1. p_j = 진입 전까지(2023-06~) 같은 자산의 H거래일 수익률이
  발언 방향이었던 비율. e_j = hit_j − p_j.
- 매월 말 t에 청산일 ≤ t인 포지션만으로 S = mean(e), S̃ = n/(n+k)·S (k=10). n ≥ 10인 화자만 분위.
- 분위는 t+1월에 나온 콜(앵커 콜 날짜 기준)에 적용. Q1 = 점수 상위.

포트폴리오: 캘린더 타임, 포지션 가중 1/σ(진입 전 60거래일 일별 변동성), 같은 자산은 상계, 총노출 1.
롱숏 = P(Q1) − P(Q_last). 3팩터(KOSPI·S&P500·금) 알파, Newey-West lag 5/20, Treynor-Mazuy(KOSPI),
분위별 알파, 순열 검정(매월 화자를 분위에 무작위 배정), 거래비용 왕복 0.1%·0.2%.

사용: python3 extract/score.py [--hold 7] [--nq 5] [--k 10] [--perm 1000] [--window 12]
출력: data/full/scores/H{hold}_q{nq}_k{k}[_w{window}]/  (--window: 최근 N개월 청산분만으로 형성, 기본 누적)
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
CALLS = ROOT / "data/full/calls/calls.csv"
SPEAKERS = ROOT / "data/full/video_speakers.csv"
PRICES = ROOT / "data/prices/prices.csv"
TICKERS = ROOT / "data/prices/tickers.csv"
ASIA_IDX = {"^KS11", "^KQ11", "^N225", "000001.SS"}
FACTORS = {"KOSPI": "^KS11", "SPX": "^GSPC", "GOLD": "GC=F"}
VOL_WIN = 60


def is_asia(tk: str) -> bool:
    return tk in ASIA_IDX or all(p.endswith((".KS", ".KQ")) for p in tk.split("|"))


def load_prices(needed: set[str]) -> dict[str, pd.Series]:
    p = pd.read_csv(PRICES, parse_dates=["date"])
    parts = {t for tk in needed for t in tk.split("|")}
    p = p[p.ticker.isin(parts)]
    raw = {t: g.set_index("date")["close"].sort_index() for t, g in p.groupby("ticker")}
    out = {}
    for tk in needed:
        ps = tk.split("|")
        if any(x not in raw for x in ps):
            continue
        if len(ps) == 1:
            out[tk] = raw[ps[0]]
        else:  # 바스켓: 동일가중 일별 수익률로 지수를 만든다
            r = pd.concat([raw[x].pct_change() for x in ps], axis=1).dropna().mean(axis=1)
            out[tk] = (1 + r).cumprod()
    return out


def speakers() -> dict[str, str]:
    """video_id → 화자 (화자표 v3.1)."""
    with SPEAKERS.open(encoding="utf-8-sig") as f:
        return {r["video_id"]: r["speaker"] for r in csv.DictReader(f)}


def build_positions(calls: pd.DataFrame, px: dict[str, pd.Series], sign: dict[str, int], H: int) -> pd.DataFrame:
    rows = []
    for tk, g in calls.groupby("ticker"):
        if tk not in px:
            continue
        s = px[tk]
        dates = s.index.values
        vals = s.values
        logret = np.diff(np.log(vals))
        # H거래일 수익률과 그 창의 끝 인덱스 (p_j 누적 계산용)
        hret = vals[H:] / vals[:-H] - 1  # hret[i]: 인덱스 i → i+H
        sa = sign.get(tk, 1)
        up_cum = np.concatenate([[0], np.cumsum(sa * hret > 0)])
        dn_cum = np.concatenate([[0], np.cumsum(sa * hret < 0)])
        cd = pd.to_datetime(g["call_date"]).values
        side = "right" if is_asia(tk) else "left"
        i0s = np.searchsorted(dates, cd, side=side)
        for (_, r), i0 in zip(g.iterrows(), i0s):
            if i0 + H >= len(vals) or i0 < VOL_WIN:
                continue
            d = 1 if r["direction"] == "up" else -1
            ret = sa * d * (vals[i0 + H] / vals[i0] - 1)
            # 진입일(i0)까지 끝난 창: 끝 인덱스 i+H ≤ i0 → i ≤ i0−H
            nwin = max(0, i0 - H + 1)
            if nwin < 20:
                continue
            p = (up_cum[nwin] if d == 1 else dn_cum[nwin]) / nwin
            sigma = logret[i0 - VOL_WIN:i0].std(ddof=1)
            rows.append({
                "custom_id": r["custom_id"], "speaker": r["speaker"], "video_id": r["video_id"],
                "call_date": r["call_date"], "ticker": tk, "target": r["target"], "target_type": r["target_type"],
                "direction": r["direction"], "dir": d, "asset_sign": sa, "i0": i0,
                "entry_date": pd.Timestamp(dates[i0]), "exit_date": pd.Timestamp(dates[i0 + H]),
                "ret": ret, "hit": int(ret > 0), "p": p, "sigma": sigma,
            })
    calls_px = pd.DataFrame(rows)
    # 같은 화자·티커 반복 합치기 (앵커 기준 H거래일)
    keep = []
    n_conf = 0
    for _, g in calls_px.sort_values(["i0", "call_date"]).groupby(["speaker", "ticker"], sort=False):
        g = g.sort_values(["i0", "call_date"])
        i0 = g["i0"].values
        j = 0
        while j < len(g):
            k = j
            while k + 1 < len(g) and i0[k + 1] < i0[j] + H:
                k += 1
            cl = g.iloc[j:k + 1]
            if cl["dir"].nunique() > 1:
                n_conf += 1
            else:
                row = cl.iloc[0].to_dict()
                row["n_calls"] = len(cl)
                keep.append(row)
            j = k + 1
    pos = pd.DataFrame(keep)
    pos["e"] = pos["hit"] - pos["p"]
    pos["call_month"] = pd.to_datetime(pos["call_date"]).dt.to_period("M")
    pos.attrs["n_conf"] = n_conf
    pos.attrs["n_calls_priced"] = len(calls_px)
    return pos.sort_values(["entry_date", "speaker"]).reset_index(drop=True)


def monthly_scores(pos: pd.DataFrame, k: float, nq: int, min_n: int = 10, window: int = 0,
                   split: str | None = None) -> pd.DataFrame:
    """window>0이면 최근 window개월 안에 청산된 포지션만으로 점수 (롤링 형성 창), 0이면 누적.
    split='YYYY-MM'이면 고정 분할: split 전월 말까지 청산분으로 한 번만 점수·분위를 매기고
    split월부터 끝까지 그대로 적용한다."""
    if split:
        s0 = pd.Period(split, freq="M")
        one = monthly_scores(pos[pos["exit_date"] <= (s0 - 1).to_timestamp(how="end")], k, nq, min_n)
        one = one[one.form_month == s0 - 1]
        last = pos["call_month"].max()
        return pd.concat([one.assign(apply_month=m) for m in pd.period_range(s0, last, freq="M")],
                         ignore_index=True)
    months = pd.period_range(pos["call_month"].min(), pos["call_month"].max(), freq="M")
    out = []
    for m in months:
        t = m.to_timestamp(how="end")
        done = pos[pos["exit_date"] <= t]
        if window:
            done = done[done["exit_date"] > (m - window + 1).to_timestamp(how="start")]
        g = done.groupby("speaker")["e"].agg(["count", "mean"])
        g = g[g["count"] >= min_n]
        if len(g) < nq:
            continue
        g["score"] = g["count"] / (g["count"] + k) * g["mean"]
        # 순위 기반 분위 (1 = 최상위)
        rk = g["score"].rank(ascending=False, method="first")
        g["q"] = np.ceil(rk / len(g) * nq).astype(int)
        for spk, r in g.iterrows():
            out.append({"form_month": m, "apply_month": m + 1, "speaker": spk, "n": int(r["count"]),
                        "S": r["mean"], "score": r["score"], "q": int(r["q"])})
    return pd.DataFrame(out)


def persistence(pos: pd.DataFrame, sc: pd.DataFrame, nq: int) -> dict:
    nxt = pos.groupby(["call_month", "speaker"])["e"].agg(["mean", "count"]).reset_index()
    nxt = nxt.rename(columns={"call_month": "apply_month", "mean": "e_next", "count": "n_next"})
    m = sc.merge(nxt, on=["apply_month", "speaker"])
    rhos = []
    for _, g in m.groupby("apply_month"):
        if len(g) >= 5:
            rhos.append(stats.spearmanr(g["score"], g["e_next"]).statistic)
    rhos = np.array([r for r in rhos if np.isfinite(r)])
    # 겹치지 않는 두 기간 분위 전이: 앞 절반 / 뒤 절반 포지션으로 따로 점수
    cut = pos["entry_date"].min() + (pos["entry_date"].max() - pos["entry_date"].min()) / 2

    def half_q(df):
        g = df.groupby("speaker")["e"].agg(["count", "mean"])
        g = g[g["count"] >= 10]
        g["score"] = g["count"] / (g["count"] + 10) * g["mean"]
        rk = g["score"].rank(ascending=False, method="first")
        g["q"] = np.ceil(rk / len(g) * nq).astype(int)
        return g

    a, b = half_q(pos[pos["exit_date"] <= cut]), half_q(pos[pos["entry_date"] > cut])
    both = a[["score", "q"]].join(b[["score", "q"]], lsuffix="_1", rsuffix="_2", how="inner")
    trans = pd.crosstab(both["q_1"], both["q_2"])
    sp = stats.spearmanr(both["score_1"], both["score_2"])
    return {
        "monthly_rho_mean": rhos.mean() if len(rhos) else np.nan,
        "monthly_rho_t": rhos.mean() / (rhos.std(ddof=1) / np.sqrt(len(rhos))) if len(rhos) > 2 else np.nan,
        "monthly_rho_pos": (rhos > 0).mean() if len(rhos) else np.nan, "n_months": len(rhos),
        "half_cut": cut.date(), "half_rho": sp.statistic, "half_p": sp.pvalue, "half_n": len(both),
        "transition": trans,
    }


class Book:
    """포지션 → 캘린더 일별 행 (전개해 두고 포트폴리오마다 골라 쓴다)."""

    def __init__(self, pos: pd.DataFrame, px: dict[str, pd.Series]):
        assets = sorted(pos["ticker"].unique())
        start = pos["entry_date"].min()
        end = pos["exit_date"].max()
        cal = pd.DatetimeIndex(sorted({d for t in assets for d in px[t].index if start <= d <= end}))
        cal = cal[cal.dayofweek < 5]
        P = pd.DataFrame({t: px[t] for t in assets}).reindex(pd.DatetimeIndex(sorted(set(cal) | {d for t in assets for d in px[t].index}))).ffill()
        R = P.pct_change().reindex(cal).fillna(0.0)
        self.cal, self.assets, self.R = cal, assets, R.values
        aidx = {t: i for i, t in enumerate(assets)}
        # 활성일: entry_date < d ≤ exit_date
        lo = np.searchsorted(cal.values, pos["entry_date"].values, side="right")
        hi = np.searchsorted(cal.values, pos["exit_date"].values, side="right")
        w = (pos["dir"] * pos["asset_sign"] / pos["sigma"]).values
        pid, day, ast, ww = [], [], [], []
        for i, (a, b) in enumerate(zip(lo, hi)):
            n = b - a
            pid.append(np.full(n, i)); day.append(np.arange(a, b))
            ast.append(np.full(n, aidx[pos["ticker"].iat[i]])); ww.append(np.full(n, w[i]))
        self.pid, self.day = np.concatenate(pid), np.concatenate(day)
        self.ast, self.w = np.concatenate(ast), np.concatenate(ww)

    def returns(self, mask_pos: np.ndarray, cost: float = 0.0) -> np.ndarray:
        sel = mask_pos[self.pid]
        W = np.zeros((len(self.cal), len(self.assets)))
        np.add.at(W, (self.day[sel], self.ast[sel]), self.w[sel])
        gross = np.abs(W).sum(axis=1, keepdims=True)
        W = np.divide(W, gross, out=np.zeros_like(W), where=gross > 0)
        r = (W * self.R).sum(axis=1)
        if cost:
            turn = np.abs(np.diff(W, axis=0, prepend=0)).sum(axis=1)
            r = r - cost / 2 * turn
        return r


def nw_reg(y, X, lags):
    X = sm.add_constant(X)
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold", type=int, default=7)
    ap.add_argument("--nq", type=int, default=5)
    ap.add_argument("--k", type=float, default=10)
    ap.add_argument("--perm", type=int, default=1000)
    ap.add_argument("--window", type=int, default=0, help="형성 창 개월 수 (0 = 누적)")
    ap.add_argument("--split", default=None, help="고정 분할 시작 월 YYYY-MM (그 전 형성, 그 뒤 검정)")
    ap.add_argument("--calls", default=None, help="콜 파일 (기본 data/full/calls/calls.csv)")
    ap.add_argument("--cstar", type=float, default=None, help="콜을 min_all_margin ≥ 값으로 추가 필터")
    ap.add_argument("--tag", default="", help="출력 폴더 꼬리표")
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    H, NQ = a.hold, a.nq
    out = ROOT / (f"data/full/scores/H{H}_q{NQ}_k{a.k:g}" + (f"_w{a.window}" if a.window else "")
                  + (f"_split{a.split}" if a.split else "") + (f"_c{a.cstar:g}" if a.cstar is not None else "")
                  + (f"_{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    log = []

    def say(s=""):
        print(s)
        log.append(s)

    calls = pd.read_csv(ROOT / a.calls if a.calls else CALLS, encoding="utf-8-sig")
    if a.cstar is not None:
        calls = calls[calls["min_all_margin"] >= a.cstar].reset_index(drop=True)
    calls["speaker"] = calls["video_id"].map(speakers())
    assert calls["speaker"].notna().all(), "화자표에 없는 영상"
    sign = {r["ticker"]: int(r["sign"]) for r in csv.DictReader(TICKERS.open(encoding="utf-8-sig")) if r["sign"]}
    px = load_prices(set(calls["ticker"]) | set(FACTORS.values()))
    pos = build_positions(calls, px, sign, H)
    form = f"고정 분할 {a.split}부터 검정" if a.split else (f"최근 {a.window}개월" if a.window else "누적")
    say(f"# 점수화 결과 (보유 {H}거래일, {NQ}분위, k={a.k:g}, 형성 창 {form}"
        + (f", 콜 {a.calls}" if a.calls else "") + (f", c* ≥ {a.cstar:g}" if a.cstar is not None else "") + ")\n")
    say(f"- 콜 {len(calls):,} → 가격·과거창 있는 콜 {pos.attrs['n_calls_priced']:,} → 포지션 {len(pos):,} "
        f"(반복 합침, 방향 엇갈린 묶음 {pos.attrs['n_conf']:,}개 제외)")
    say(f"- 화자 {pos.speaker.nunique()}명, up {int((pos.dir == 1).sum()):,} / down {int((pos.dir == -1).sum()):,}")
    say(f"- 원 적중률 {pos.hit.mean():.1%}, 평균 p {pos.p.mean():.1%}, 평균 초과 적중 e {pos.e.mean():+.3f}")
    for d, g in pos.groupby("direction"):
        say(f"  - {d}: 적중 {g.hit.mean():.1%}, p {g.p.mean():.1%}, e {g.e.mean():+.3f} (n={len(g):,})")
    pos.to_csv(out / "positions.csv", index=False, encoding="utf-8-sig")

    # 화자별 전체 기간 초과 적중 (서술용, 포트폴리오에는 쓰지 않음)
    spk = pos.groupby("speaker").agg(n=("e", "size"), hit=("hit", "mean"), p=("p", "mean"), e=("e", "mean"))
    # 날짜 군집 표준오차로 e 평균이 0인지
    tvals = {}
    for s, g in pos.groupby("speaker"):
        if len(g) >= 10 and g["entry_date"].nunique() > 2:
            f = sm.OLS(g["e"].values, np.ones(len(g))).fit(cov_type="cluster",
                                                         cov_kwds={"groups": pd.factorize(g["entry_date"])[0]})
            tvals[s] = f.tvalues[0]
    spk["t_cluster_date"] = pd.Series(tvals)
    spk = spk.sort_values("e", ascending=False)
    spk.to_csv(out / "speakers_fullperiod.csv", encoding="utf-8-sig")
    say(f"\n## 화자별 초과 적중 (전체 기간, 서술용)\n- |t|>1.96(날짜 군집): "
        f"양수 {int((spk.t_cluster_date > 1.96).sum())}명, 음수 {int((spk.t_cluster_date < -1.96).sum())}명 / {len(spk)}명")

    sc = monthly_scores(pos, a.k, NQ, window=a.window, split=a.split)
    sc.to_csv(out / "monthly_scores.csv", index=False, encoding="utf-8-sig")
    say(f"\n## 월별 분위\n- 분위 형성 {sc.form_month.nunique()}개월 ({sc.form_month.min()} ~ {sc.form_month.max()}), "
        f"월평균 분류 화자 {sc.groupby('apply_month').size().mean():.1f}명")

    per = persistence(pos, sc, NQ)
    say("\n## 지속성")
    say(f"- 월별 Spearman(t월 점수, t+1월 초과 적중): 평균 {per['monthly_rho_mean']:+.3f}, "
        f"t={per['monthly_rho_t']:.2f}, 양수 비율 {per['monthly_rho_pos']:.0%} ({per['n_months']}개월)")
    say(f"- 겹치지 않는 두 기간(기준 {per['half_cut']}) 점수 순위상관: {per['half_rho']:+.3f} "
        f"(p={per['half_p']:.3f}, 화자 {per['half_n']}명)")
    say("- 분위 전이행렬 (행: 앞 기간, 열: 뒤 기간)\n```\n" + per["transition"].to_string() + "\n```")

    # 포지션에 분위 붙이기
    qmap = sc.set_index(["apply_month", "speaker"])["q"]
    pos["q"] = [qmap.get((m, s), 0) for m, s in zip(pos["call_month"], pos["speaker"])]
    book = Book(pos, px)
    first = pos.loc[pos.q > 0, "entry_date"].min()
    live = book.cal > first
    cal = book.cal[live]
    fac = pd.DataFrame({k: px[v] for k, v in FACTORS.items()})
    fac = fac.reindex(fac.index.union(book.cal)).ffill().pct_change().reindex(cal).fillna(0.0)

    port = {}
    for q in range(1, NQ + 1):
        port[f"P{q}"] = book.returns((pos.q == q).values)[live]
    port["LS"] = port["P1"] - port[f"P{NQ}"]
    port["ALL"] = book.returns(np.ones(len(pos), bool))[live]
    for c in (0.001, 0.002):
        # 롱·숏 양쪽 회전율 비용을 모두 뺀다
        drag = sum(book.returns((pos.q == q).values) - book.returns((pos.q == q).values, c) for q in (1, NQ))
        port[f"LS_cost{c:.1%}"] = port["LS"] - drag[live]
    daily = pd.DataFrame(port, index=cal)
    daily.join(fac).to_csv(out / "daily_returns.csv", encoding="utf-8-sig")

    say(f"\n## 포트폴리오 ({cal[0].date()} ~ {cal[-1].date()}, {len(cal)}일)")
    say("| 포트폴리오 | 연 평균 | 연 변동성 | 샤프 | 3팩터 α(연) | t(NW5) | t(NW20) | 포지션 수 |")
    say("|---|---|---|---|---|---|---|---|")
    for name, r in port.items():
        f5, f20 = nw_reg(r, fac.values, 5), nw_reg(r, fac.values, 20)
        npos = int((pos.q == int(name[1:])).sum()) if name[0] == "P" and name[1:].isdigit() else ""
        sd = r.std(ddof=1) * np.sqrt(252)
        say(f"| {name} | {r.mean() * 252:+.1%} | {sd:.1%} | {r.mean() * 252 / sd if sd else 0:.2f} | "
            f"{f5.params[0] * 252:+.1%} | {f5.tvalues[0]:.2f} | {f20.tvalues[0]:.2f} | {npos} |")
    f = nw_reg(port["LS"], fac.values, 5)
    say(f"- LS 팩터 노출: " + ", ".join(f"{k} {b:+.3f} (t={t:.2f})" for k, b, t in
                                     zip(FACTORS, f.params[1:], f.tvalues[1:])))
    km = fac["KOSPI"].values
    tm = nw_reg(port["LS"], np.column_stack([km, km ** 2]), 5)
    say(f"- Treynor-Mazuy (KOSPI): α {tm.params[0] * 252:+.1%} (t={tm.tvalues[0]:.2f}), "
        f"β {tm.params[1]:+.3f}, γ {tm.params[2]:+.2f} (t={tm.tvalues[2]:.2f})")

    # 순열 검정: 매월 분류된 화자를 분위에 무작위 재배정 (분위 크기 유지)
    if a.perm:
        rng = np.random.default_rng(a.seed)
        obs = nw_reg(port["LS"], fac.values, 5).params[0]
        grp = sc.groupby("apply_month")
        keys = list(pos[["call_month", "speaker"]].itertuples(index=False, name=None))
        null = []
        for _ in range(a.perm):
            qm = {}
            fixed = None
            for m, g in grp:
                if a.split:  # 고정 분할은 한 번 섞은 배정을 모든 달에 쓴다
                    if fixed is None:
                        fixed = dict(zip(g["speaker"].values, rng.permutation(g["q"].values)))
                    qs = [fixed[s] for s in g["speaker"].values]
                else:
                    qs = rng.permutation(g["q"].values)
                qm.update({(m, s): q for s, q in zip(g["speaker"].values, qs)})
            qq = np.array([qm.get(kk, 0) for kk in keys])
            ls = (book.returns(qq == 1) - book.returns(qq == NQ))[live]
            null.append(nw_reg(ls, fac.values, 5).params[0])
        null = np.array(null)
        say(f"- 순열 검정 ({a.perm}회): 실제 LS α {obs * 252:+.1%}, 귀무분포 위로 p={np.mean(null >= obs):.3f}, "
            f"양측 p={np.mean(np.abs(null) >= abs(obs)):.3f}")

    (out / "summary.md").write_text("\n".join(log) + "\n", encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
