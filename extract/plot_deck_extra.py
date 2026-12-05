"""발표 덱용 추가 그림 4장 (results/presentation/figures/).

- calls_by_month.png   월별 콜 수 (up/down)
- calls_top_targets.png 콜이 많은 대상 상위 15개 (대상 유형별 색)
- conviction_hist.png  LLM 확신도(min_all_margin) 분포와 c* 선
- speaker_e.png        화자별 초과 적중 e와 95% CI (익명, 공개 저장소용)

실행: python3 extract/plot_deck_extra.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/presentation/figures"
INK, INK2, GRID, GRAY = "#111111", "#666666", "#E5E5E5", "#BDBDBD"
BLUE, RED = "#1D4ED8", "#DC2626"

for name in ("Pretendard", "AppleGothic", "Apple SD Gothic Neo", "NanumGothic"):
    if any(name == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False


def style(ax, ygrid=True, xgrid=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, lw=0.8)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def title(ax, t, sub=None):
    ax.set_title(t, color=INK, fontsize=11, loc="left", pad=18 if sub else 8)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=7.5, color=INK2, va="bottom")


calls = pd.read_csv(ROOT / "data/full/calls/calls.csv", encoding="utf-8-sig")
calls["month"] = pd.to_datetime(calls.call_date).dt.to_period("M")

# 1. 월별 콜 수
m = calls.groupby(["month", "direction"]).size().unstack(fill_value=0)
m = m[m.index <= pd.Period("2026-09", "M")]
fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=200)
x = np.arange(len(m))
ax.bar(x, m.get("up", 0), color=BLUE, width=0.75, label="up")
ax.bar(x, m.get("down", 0), bottom=m.get("up", 0), color=RED, width=0.75, label="down")
ax.set_xticks(x[::3], [str(p) for p in m.index[::3]])
style(ax)
ax.set_ylabel("콜 수", color=INK2, fontsize=8.5)
ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left")
title(ax, "월별 방향 콜 수", f"c* ≥ 4.5 · 총 {len(calls):,}건 · down 비율 {(calls.direction == 'down').mean():.1%}")
fig.tight_layout()
fig.savefig(OUT / "calls_by_month.png", facecolor="white")
plt.close(fig)

# 2. 대상 상위 15
TYPE = {"sector": ("섹터", BLUE), "stock": ("개별 종목", "#0EA5E9"), "index": ("지수", INK),
        "fx": ("환율", "#F59E0B"), "rate": ("금리", "#8B5CF6"), "commodity": ("원자재", "#10B981"),
        "crypto": ("코인", RED)}
top = calls.groupby(["target", "target_type"]).size().sort_values(ascending=False).head(15)[::-1]
fig, ax = plt.subplots(figsize=(6.0, 4.6), dpi=200)
cols = [TYPE[t][1] for _, t in top.index]
ax.barh(range(len(top)), top.values, color=cols, height=0.7)
ax.set_yticks(range(len(top)), [g for g, _ in top.index], fontsize=8.5, color=INK)
for i, v in enumerate(top.values):
    ax.text(v + 20, i, f"{v:,}", va="center", fontsize=7.5, color=INK2)
style(ax, ygrid=False, xgrid=True)
seen = {}
for _, t in top.index:
    seen[t] = TYPE[t]
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=c, label=l) for l, c in seen.values()], frameon=False, fontsize=7.5,
          labelcolor=INK2, loc="lower right")
title(ax, "콜이 많은 대상 상위 15개", "70개 자산 그룹 중 · 막대 색 = 대상 유형")
fig.tight_layout()
fig.savefig(OUT / "calls_top_targets.png", facecolor="white")
plt.close(fig)

# 3. 확신도 분포
pairs = pd.read_csv(ROOT / "data/full/calls/pairs_all.csv", encoding="utf-8-sig", low_memory=False)
mg = pd.to_numeric(pairs.loc[pairs.direction.isin(["up", "down"]), "min_all_margin"], errors="coerce").dropna()
fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
bins = np.arange(0, min(mg.max(), 25) + 0.5, 0.5)
ax.hist(mg.clip(upper=bins[-1]), bins=bins, color=GRAY, edgecolor="white", lw=0.4)
ax.hist(mg[mg >= 4.5].clip(upper=bins[-1]), bins=bins, color=BLUE, edgecolor="white", lw=0.4)
ytop = ax.get_ylim()[1]
for c, lab, yy in ((4.5, "c* = 4.5 (메인)", 0.97), (7, "7 (강건성)", 0.86), (10.25, "10.25 (강건성)", 0.75)):
    ax.axvline(c, color=RED if c == 4.5 else INK2, lw=1.2 if c == 4.5 else 0.8, ls="-" if c == 4.5 else "--")
    ax.text(c + 0.25, ytop * yy, lab, fontsize=7.5, color=RED if c == 4.5 else INK2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
style(ax)
ax.set_xlabel("min_all_margin (게이트별 1·2위 토큰 logprob 차이의 최솟값)", color=INK2, fontsize=8)
ax.set_ylabel("(영상, 대상) 쌍", color=INK2, fontsize=8.5)
title(ax, "LLM 확신도 분포 (up/down으로 답한 쌍)",
      f"{len(mg):,}쌍 중 {(mg >= 4.5).sum():,}쌍({(mg >= 4.5).mean():.0%})이 콜로 채택 · 파랑 = 채택")
fig.tight_layout()
fig.savefig(OUT / "conviction_hist.png", facecolor="white")
plt.close(fig)

# 4. 화자별 e (익명)
sp = pd.read_csv(ROOT / "data/full/scores/H7_q5_k10/speakers_fullperiod.csv", encoding="utf-8-sig")
sp = sp.sort_values("e").reset_index(drop=True)
se = (sp.e / sp.t_cluster_date).abs()
fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=200)
x = np.arange(len(sp))
sig = sp.t_cluster_date.abs() > 1.96
for i in x:
    c = RED if sig[i] and sp.e[i] < 0 else (BLUE if sig[i] else INK2)
    ax.plot([i, i], [(sp.e[i] - 1.96 * se[i]) * 100, (sp.e[i] + 1.96 * se[i]) * 100], color=c, lw=1, alpha=0.7)
    ax.plot(i, sp.e[i] * 100, "o", color=c, ms=4)
ax.axhline(0, color=INK, lw=0.9)
ax.axhline(sp.e.mean() * 100, color=BLUE, lw=0.8, ls="--")
ax.text(0, 12, f"파란 점선 = 화자 단순 평균 {sp.e.mean() * 100:+.1f}%p", fontsize=7.5, color=BLUE, ha="left")
ax.set_xticks([])
ax.set_xlabel("화자 39명 (e 순서, 익명)", color=INK2, fontsize=8.5)
ax.set_ylabel("초과 적중 e (%p)", color=INK2, fontsize=8.5)
style(ax)
title(ax, "화자별 초과 적중 e와 95% 신뢰구간 (전 기간)",
      f"날짜 군집 표준오차 · 빨강 = 유의한 음수 {int((sig & (sp.e < 0)).sum())}명 · 유의한 양수 {int((sig & (sp.e > 0)).sum())}명")
fig.tight_layout()
fig.savefig(OUT / "speaker_e.png", facecolor="white")
plt.close(fig)
print("ok")
