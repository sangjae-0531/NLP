"""비-LLM(규칙 기반 및 불균형 보정 2단계 ML) 콜 추출 베이스라인 구축·CV 선택·Test 평가 스크립트.

비교 대상 (비용 $0, 외부 패키지 불필요, stage2_medium과 동일한 medium 발췌문 입력):
1. rule_lexicon       : 근접 창 + 미래/권유 사전 + 부정 반전 + 과거/질문/인용 감쇠 + 자산별 방향 부호 규칙
2. ml_tfidf_2stage    : 근접 창 TF-IDF(어절 1-2gram + 음절 2-4gram) + 2단계 불균형 보정(class_weight=balanced) L2 로지스틱 회귀
3. ml_hybrid_2stage   : TF-IDF + 규칙 수치 피처 결합 + 2단계 불균형 보정 L2 로지스틱 회귀

엄격한 데이터 누수 방지 원칙:
- 어휘 사전, IDF, 수치 피처 표준화(mean/std), 로지스틱 가중치, 모든 임계값/정규화 하이퍼파라미터는
  전부 dev 30편 내부의 층화 5-fold 영상 단위 교차검증(cv_select_stage2.py와 동일 분할)에서만 적합·선택한다.
- test 30편은 dev CV로 확정된 고정 규칙·모델을 dev 30편 전체에 재학습한 뒤 단 1회만 예측·평가한다.

사용:
  python3 extract/baseline_nonllm.py [--eval-test]
"""
import argparse
import csv
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import build_gold as bg  # noqa: E402
import cv_select_stage2 as cvsel  # noqa: E402
import eval_gold as eg  # noqa: E402
import preprocess  # noqa: E402

ROOT = bg.ROOT
GOLD = ROOT / "data" / "gold"
RUNS = ROOT / "data" / "extract_test" / "runs"
preprocess.SUBS = bg.FULL / "subs"

# ── 1. 한국어 금융 콜 규칙 사전 (dev 관찰 기반, test 비접촉) ─────────────
# (패턴, 가중치) — 미래 전망·직접 매매 권유는 높은 가중치, 일반 긍정/부정 형용사는 중간 가중치
UP_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"매수(?:해도|해야|하세|기회|추천|관점|포인트|접근|전략|유효|적극|타이밍|할\s*때|가\s*맞)|분할\s*매수|저점\s*매수|적극\s*매수"), 2.4),
    (re.compile(r"(?:꼭|계속|꾸준히|적극|지금|조금씩)?\s*(?:사세요|사야|담으세|담아야|모아가|주워\s*담|들고\s*가|보유해야|사도\s*괜찮|사도\s*된|접근해도\s*된)"), 2.2),
    (re.compile(r"오를\s*(?:수|것|거|가능|전망|여력)|올라갈\s*(?:수|것|거)|상승(?:할|할\s*것|여력|전망|추세|모멘텀|사이클|랠리|가능성)|우상향|신고가\s*(?:가능|돌파|갈)|뚫을\s*가능"), 2.0),
    (re.compile(r"최대\s*수혜|최선호|탑픽|주도\s*섹터|주도주|갈아타라|비중\s*(?:확대|늘려|높여|편입)|압도적으로\s*매력|매력적|저평가|너무\s*싸|싸다"), 1.8),
    (re.compile(r"좋게\s*(?:보|생각)|긍정적|기대해\s*볼|보실\s*만|주목해야|주목할\s*만|반등(?:할|나올|기대|가능|시점)|터닝|바닥\s*(?:찍고|확인|다지)"), 1.4),
]

DOWN_PATTERNS: list[tuple[re.Pattern, float]] = [
    (re.compile(r"매도(?:해야|하세|포인트|관점|전략|타이밍|권유|시점)|차익\s*(?:실현|매물)|이익\s*실현|손절|비중\s*(?:축소|줄여|덜어)|현금\s*(?:확보|비중\s*늘)"), 2.4),
    (re.compile(r"(?:파세요|팔아야|정리하세|정리해|피해야|피하세|회피|들어가지\s*마|사지\s*마|건드리지\s*마|멀리해야)"), 2.3),
    (re.compile(r"떨어질\s*(?:수|것|거|가능|위험)|하락(?:할|할\s*것|가능|압력|불가피|전망|우려|추세)|빠질\s*(?:수|것|거|가능)|조정\s*(?:올|받을|가능|본격|불가피)|꺾일"), 2.0),
    (re.compile(r"보수적(?:으로)?\s*대응|조심해야|경계해야|경계\s*(?:구간|필요|해야)|위험\s*(?:신호|구간|해보)|리스크가\s*있|가장\s*불리|거대한\s*버블|버블\s*붕괴|고평가|추세가\s*깨진|안\s*좋은\s*신호"), 1.8),
    (re.compile(r"부정적|어렵다|쉽지\s*않을|개선\s*기미\s*없|윈터\s*지속|고통(?:이|의)\s*(?:길어|연장)|스트레스|침체\s*가능|하방\s*압력"), 1.4),
]

# 자산군별 방향 부호 특수 표현 (target_groups.csv direction_note 기준)
SPECIAL_ASSET_CUES: dict[str, tuple[list[tuple[re.Pattern, float]], list[tuple[re.Pattern, float]]]] = {
    "원/달러 환율": (
        [(re.compile(r"환율(?:이)?\s*(?:오르|오를|상승|높아|급등|1,?500|1,?450)|원화\s*약세|고환율\s*(?:지속|장기|우려)"), 2.2)],
        [(re.compile(r"환율(?:이)?\s*(?:내리|내릴|하락|안정|떨어질|꺾일|빠질)|원화\s*강세|원화\s*절상"), 2.2)],
    ),
    "미국 국채금리": (
        [(re.compile(r"금리(?:가)?\s*(?:오르|오를|상승|인상|높아|급등|5%|뛰)|고금리\s*(?:지속|장기|유지)"), 2.2)],
        [(re.compile(r"금리(?:가)?\s*(?:내리|내릴|하락|인하|떨어질|꺾일|안정|피크)"), 2.2)],
    ),
    "채권": (
        [(re.compile(r"채권(?:이|은)?\s*(?:매력|오를|상승|매수|담아|좋)|금리\s*(?:하락|인하)"), 2.0)],
        [(re.compile(r"채권(?:이|은)?\s*(?:하락|매도|위험|피해|불리)|금리\s*(?:상승|인상)"), 2.0)],
    ),
    "엔화": (
        [(re.compile(r"엔화\s*(?:강세|매수|사야|오를|상승|절상)|엔고|엔저\s*(?:끝|탈출|종료)"), 2.2)],
        [(re.compile(r"엔화\s*(?:약세|하락|매도|떨어질)|엔저\s*(?:지속|심화|장기)"), 2.2)],
    ),
    "달러인덱스": (
        [(re.compile(r"달러\s*(?:강세|상승|오를|매수|지속)|강달러"), 2.2)],
        [(re.compile(r"달러\s*(?:약세|하락|떨어질|매도|붕괴)|약달러"), 2.2)],
    ),
    "VIX": (
        [(re.compile(r"변동성(?:이)?\s*(?:확대|커질|급등|상승|높아)|공포(?:가)?\s*커질"), 2.0)],
        [(re.compile(r"변동성(?:이)?\s*(?:축소|안정|하락|줄어)"), 2.0)],
    ),
}

# 부정·반전 표현 (긍정/부정 단서 뒤 22자 이내 등장 시 부호 반전)
NEG_AFTER_UP_RE = re.compile(
    r"안\s*(?:되|된|돼|됨|하|해|좋)|하지\s*마|지\s*마세|말고|아닙니다|아니라|아닌|아니고|힘들|어렵|쉽지\s*않|못\s*(?:가|오르|뚫)|경계|조심|의문|글쎄"
)
NEG_AFTER_DOWN_RE = re.compile(
    r"버리면\s*안|팔면\s*안|던지면\s*안|손절(?:하면|하지)\s*마|매도(?:하면|하지)\s*마|빠지지\s*않|하락(?:은|하지)\s*않|폭락(?:은|하지)\s*않|버블(?:은|이)\s*아니|걱정\s*(?:안|하지\s*마)"
)

# 과거 시황 중계·질문·외부 인용·유보 감쇠 패턴
PAST_RE = re.compile(
    r"올랐|내렸|급등했|급락했|상승했|하락했|빠졌|꺾였|기록했|마감했|달성했|샀었|팔았|어제|전일|지난주|지난\s*이틀|오늘\s*장|장\s*마감"
)
FORWARD_RE = re.compile(
    r"앞으로|향후|내년|하반기|상반기|올해|다음\s*주|지금부터|이제부터|계속\s*오를|더\s*갈|전망|예상|가능성|기회|사세요|담으세|팔아야|매수|매도|대응|전략|보유|확보"
)
QUESTION_RE = re.compile(r"(?:할까요|될까요|일까요|나요|인가요|할까|될까|는지|냐고)\s*[?？]?|[?？]\s*$")
QUOTE_RE = re.compile(
    r"증권사|리포트|보고서|골드만|JP모건|모건스탠리|블랙록|월가|블룸버그|언론|기사에\s*따르면|컨센서스|"
    r"버핏|애크먼|에크만|캐시\s*우드|기요사키|달리오|시장에서는|전문가들은|월스트리트에서는|라고\s*(?:얘기|말하|전망|보았|합니다)"
)
ENDORSE_RE = re.compile(r"저도\s*(?:동의|그렇|같)|제\s*생각도|맞다고\s*보|저는\s*(?:오히려|그래서)")
DEFER_RE = re.compile(r"다음\s*편(?:에서|에)|시나리오(?:에\s*따라|를\s*보고)|지켜봐야|두고\s*봐야|관망")


def build_medium_snippets(gold_rows: list[dict]) -> dict[tuple[str, str], dict]:
    """stage2_medium과 100% 동일한 medium 발췌문(before=2, after=3, max_chars=5000) 생성."""
    bg.SNIPPET_MAX_CHARS = 5000
    groups = bg.build_target_groups()
    sel_pats, group_info = bg.compile_group_patterns(groups)
    v60 = {r["video_id"]: r for r in eg.read_csv(GOLD / "videos_60.csv")}

    # 타 대상 표기 정규식(근접 창 절단용: 다른 70그룹 대상이 나오면 창 경계로 인식)
    all_group_pats = [(pat, gname) for pat, _, gname in sel_pats]

    need_vids = sorted({r["video_id"] for r in gold_rows})
    vid_cache = {}
    for vid in need_vids:
        c = preprocess.clean(vid)
        paras = bg.paragraph_index(c)
        hits_map = bg.find_groups(c.text, sel_pats)
        vid_cache[vid] = (paras, hits_map)

    out: dict[tuple[str, str], dict] = {}
    for r in gold_rows:
        key = (r["video_id"], r["target"])
        if key in out:
            continue
        paras, hits_map = vid_cache[r["video_id"]]
        hits = hits_map.get(r["target"], [])
        snip, _, _ = bg.build_snippet(paras, hits, before=2, after=3) if hits else ("", [], False)
        meta = v60[r["video_id"]]
        gi = group_info.get(r["target"], {})
        out[key] = {
            "video_id": r["video_id"],
            "split": r["split"],
            "target": r["target"],
            "target_type": gi.get("target_type", ""),
            "title": meta.get("title", ""),
            "snippet": snip,
            "n_mentions": len(hits),
            "all_group_pats": all_group_pats,
        }
    return out


def extract_local_windows(snip: str, target: str, all_group_pats: list) -> list[str]:
    """발췌문에서 «표기» 하이라이트 주변 근접 창([-40, +125]자) 추출 + 타 자산명 경계 절단."""
    if not snip:
        return []
    windows = []
    for m in re.finditer(r"«[^»]+»", snip):
        s0 = max(0, m.start() - 45)
        e0 = min(len(snip), m.end() + 130)
        # 문단 경계(\n)와 타임스탬프([mm:ss])를 넘지 않도록 절단
        pre = snip[s0:m.start()]
        if "\n" in pre:
            pre = pre.rsplit("\n", 1)[-1]
        post = snip[m.end():e0]
        if "\n" in post:
            post = post.split("\n", 1)[0]
        # 뒤쪽 창에서 다른 70그룹 자산명이 25자 이후에 나오면 그 지점에서 절단 (none:M 완화)
        cut = len(post)
        for pat, gname in all_group_pats:
            if gname == target:
                continue
            om = pat.search(post)
            if om and 25 <= om.start() < cut:
                cut = om.start()
        post = post[:cut]
        win = (pre + m.group(0) + post).strip()
        if win:
            windows.append(win)
    return windows


def extract_rule_features(item: dict) -> tuple[dict[str, float], str]:
    """규칙 기반 점수 + ML 결합용 수치 피처 + 로컬 창 합본 텍스트 반환."""
    target = item["target"]
    ttype = item["target_type"]
    snip = item["snippet"]
    title = item["title"]
    windows = extract_local_windows(snip, target, item["all_group_pats"])

    # 제목에 대상 이름이 직접 등장하면 제목도 보조 창으로 포함 (가중치 0.6)
    title_hit = 0.0
    for pat, gname in item["all_group_pats"]:
        if gname == target and pat.search(title):
            title_hit = 1.0
            break

    up_pats = UP_PATTERNS + SPECIAL_ASSET_CUES.get(target, ([], []))[0]
    dn_pats = DOWN_PATTERNS + SPECIAL_ASSET_CUES.get(target, ([], []))[1]

    win_ups, win_dns = [], []
    n_past = n_fwd = n_q = n_quote = n_neg = n_defer = 0

    all_wins = [(w, 1.0) for w in windows]
    if title_hit:
        all_wins.append((title, 0.5))

    for w, base_wt in all_wins:
        # 감쇠 계수 계산
        has_past = bool(PAST_RE.search(w))
        has_fwd = bool(FORWARD_RE.search(w))
        has_q = bool(QUESTION_RE.search(w))
        has_quote = bool(QUOTE_RE.search(w)) and not bool(ENDORSE_RE.search(w))
        has_defer = bool(DEFER_RE.search(w))

        if has_past:
            n_past += 1
        if has_fwd:
            n_fwd += 1
        if has_q:
            n_q += 1
        if has_quote:
            n_quote += 1
        if has_defer:
            n_defer += 1

        mult = base_wt
        if has_past and not has_fwd:
            mult *= 0.25
        if has_q:
            mult *= 0.25
        if has_quote:
            mult *= 0.20
        if has_defer:
            mult *= 0.35
        if has_fwd:
            mult *= 1.25

        # 이중부정(버리면 안 된다 / 팔면 안 된다) 먼저 체크
        w_up = 0.0
        w_dn = 0.0
        if NEG_AFTER_DOWN_RE.search(w):
            w_up += 1.8 * mult
            n_neg += 1

        for pat, wt in up_pats:
            for m in pat.finditer(w):
                after = w[m.end(): m.end() + 24]
                if NEG_AFTER_UP_RE.search(after):
                    w_dn += wt * 0.85 * mult
                    n_neg += 1
                else:
                    w_up += wt * mult

        for pat, wt in dn_pats:
            for m in pat.finditer(w):
                around = w[max(0, m.start() - 10): m.end() + 22]
                if NEG_AFTER_DOWN_RE.search(around):
                    w_up += wt * 0.6 * mult
                    n_neg += 1
                else:
                    w_dn += wt * mult

        win_ups.append(w_up)
        win_dns.append(w_dn)

    nw = max(1, len(all_wins))
    up_sum = sum(win_ups)
    dn_sum = sum(win_dns)
    up_max = max(win_ups) if win_ups else 0.0
    dn_max = max(win_dns) if win_dns else 0.0
    # 길이 편향 방지: 합계는 log-포화(log1p) + 최강 창(max) 결합
    up_agg = 0.65 * up_max + 0.35 * math.log1p(up_sum) * 2.0
    dn_agg = 0.65 * dn_max + 0.35 * math.log1p(dn_sum) * 2.0

    feats = {
        "up_agg": up_agg,
        "dn_agg": dn_agg,
        "up_max": up_max,
        "dn_max": dn_max,
        "up_sum_log": math.log1p(up_sum),
        "dn_sum_log": math.log1p(dn_sum),
        "net_agg": up_agg - dn_agg,
        "abs_net": abs(up_agg - dn_agg),
        "max_dir": max(up_agg, dn_agg),
        "dir_ratio": (up_agg - dn_agg) / (up_agg + dn_agg + 0.5),
        "n_mentions_log": math.log1p(item["n_mentions"]),
        "n_windows_log": math.log1p(len(windows)),
        "title_hit": title_hit,
        "past_ratio": n_past / nw,
        "fwd_ratio": n_fwd / nw,
        "q_ratio": n_q / nw,
        "quote_ratio": n_quote / nw,
        "defer_ratio": n_defer / nw,
        "neg_ratio": n_neg / nw,
        "is_stock": 1.0 if ttype == "stock" else 0.0,
        "is_sector": 1.0 if ttype == "sector" else 0.0,
        "is_index": 1.0 if ttype == "index" else 0.0,
        "is_macro": 1.0 if ttype in ("rate", "fx", "commodity", "crypto") else 0.0,
    }
    local_text = " ".join(windows)
    if title_hit:
        local_text = title + " " + local_text
    return feats, local_text


# ── 2. 순수 파이썬 Sparse TF-IDF + L2 가중 로지스틱 회귀 (외부 라이브러리 0) ──
def tokenize_ko(text: str) -> list[str]:
    clean = re.sub(r"[«»\[\]\(\)\d:,.!?·\"'~…\-]+", " ", text)
    words = [w for w in clean.split() if len(w) >= 2]
    toks = list(words)
    # 어절 2-gram
    for i in range(len(words) - 1):
        toks.append(f"W2:{words[i]}_{words[i+1]}")
    # 핵심 음절 2~3gram (활용 어미 일반화: 오를/올라/매수/하락/조정/보수적 등)
    joined = re.sub(r"\s+", " ", clean).strip()
    for n in (2, 3):
        for i in range(len(joined) - n + 1):
            g = joined[i: i + n]
            if " " not in g:
                toks.append(f"C{n}:{g}")
    return toks


class SparseTfidf:
    def __init__(self, min_df: int = 2, max_features: int = 3500):
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: dict[str, int] = {}
        self.idf: list[float] = []

    def fit(self, texts: list[str]) -> "SparseTfidf":
        df = Counter()
        tf_tot = Counter()
        n_docs = len(texts)
        for t in texts:
            toks = tokenize_ko(t)
            tf_tot.update(toks)
            for k in set(toks):
                df[k] += 1
        kept = [k for k, c in df.items() if c >= self.min_df and c <= int(0.85 * n_docs)]
        kept.sort(key=lambda k: (-tf_tot[k], k))
        kept = kept[: self.max_features]
        self.vocab = {k: i for i, k in enumerate(kept)}
        self.idf = [math.log((1.0 + n_docs) / (1.0 + df[k])) + 1.0 for k in kept]
        return self

    def transform(self, texts: list[str]) -> list[dict[int, float]]:
        vecs = []
        vocab = self.vocab
        idf = self.idf
        for t in texts:
            c = Counter(k for k in tokenize_ko(t) if k in vocab)
            if not c:
                vecs.append({})
                continue
            raw = {vocab[k]: (1.0 + math.log(v)) * idf[vocab[k]] for k, v in c.items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            vecs.append({i: v / norm for i, v in raw.items()})
        return vecs


class DenseScaler:
    def __init__(self, keys: list[str]):
        self.keys = keys
        self.mean: list[float] = []
        self.std: list[float] = []

    def fit(self, feat_dicts: list[dict[str, float]]) -> "DenseScaler":
        n = max(1, len(feat_dicts))
        self.mean = [sum(d[k] for d in feat_dicts) / n for k in self.keys]
        self.std = [
            math.sqrt(sum((d[k] - m) ** 2 for d in feat_dicts) / n) or 1.0
            for k, m in zip(self.keys, self.mean)
        ]
        return self

    def transform(self, feat_dicts: list[dict[str, float]], offset: int = 0) -> list[dict[int, float]]:
        out = []
        for d in feat_dicts:
            row = {}
            for j, k in enumerate(self.keys):
                v = (d[k] - self.mean[j]) / self.std[j]
                if v != 0.0:
                    row[offset + j] = v
            out.append(row)
        return out


class WeightedLogReg:
    """볼록 L2 정규화 가중 로지스틱 회귀 (class_weight='balanced', Nesterov AGD + adaptive restart)."""

    def __init__(self, reg_lambda: float = 0.05, balanced: bool = True, max_iter: int = 220):
        self.reg_lambda = reg_lambda
        self.balanced = balanced
        self.max_iter = max_iter
        self.w: list[float] = []
        self.b: float = 0.0

    def fit(self, X: list[dict[int, float]], y01: list[int], dim: int) -> "WeightedLogReg":
        n = len(y01)
        n_pos = sum(y01)
        n_neg = n - n_pos
        if n_pos == 0 or n_neg == 0:
            self.w = [0.0] * dim
            self.b = 5.0 if n_pos > 0 else -5.0
            return self

        if self.balanced:
            w_pos = n / (2.0 * n_pos)
            w_neg = n / (2.0 * n_neg)
        else:
            w_pos = w_neg = 1.0
        sw = [w_pos if yi == 1 else w_neg for yi in y01]
        sw_sum = sum(sw)
        y_pm = [1.0 if yi == 1 else -1.0 for yi in y01]

        # 보수적 Lipschitz 상수 추정 -> 안정적 스텝 크기 보장
        max_norm2 = max((sum(v * v for v in x.values()) + 1.0) for x in X)
        L = 0.25 * max_norm2 * (max(w_pos, w_neg) * n / sw_sum) + self.reg_lambda
        lr = 1.0 / max(L, 1e-6)

        w = [0.0] * dim
        b = 0.0
        z = [0.0] * dim
        zb = 0.0
        t_nes = 1.0
        lam = self.reg_lambda

        for _ in range(self.max_iter):
            gw = [lam * zj for zj in z]
            gb = 0.0
            for xi, yi, si in zip(X, y_pm, sw):
                dot = zb
                for idx, val in xi.items():
                    dot += z[idx] * val
                margin = yi * dot
                if margin >= 0:
                    p_err = 1.0 / (1.0 + math.exp(margin))
                else:
                    em = math.exp(margin)
                    p_err = 1.0 / (1.0 + em)
                coef = (-yi * p_err * si) / sw_sum
                gb += coef
                for idx, val in xi.items():
                    gw[idx] += coef * val

            w_new = [zj - lr * gj for zj, gj in zip(z, gw)]
            b_new = zb - lr * gb

            # Gradient restart (O'Donoghue & Candes): 볼록 최적화 수렴 가속
            dot_restart = sum(gj * (wn - wold) for gj, wn, wold in zip(gw, w_new, w)) + gb * (b_new - b)
            if dot_restart > 0:
                t_nes = 1.0
                z = list(w_new)
                zb = b_new
            else:
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_nes * t_nes))
                beta = (t_nes - 1.0) / t_next
                z = [wn + beta * (wn - wold) for wn, wold in zip(w_new, w)]
                zb = b_new + beta * (b_new - b)
                t_nes = t_next

            max_step = max(abs(b_new - b), max((abs(a - c) for a, c in zip(w_new, w)), default=0.0))
            w, b = w_new, b_new
            if max_step < 1e-6:
                break

        self.w = w
        self.b = b
        return self

    def predict_proba(self, X: list[dict[int, float]]) -> list[float]:
        w, b = self.w, self.b
        out = []
        for xi in X:
            dot = b
            for idx, val in xi.items():
                if idx < len(w):
                    dot += w[idx] * val
            if dot >= 0:
                p = 1.0 / (1.0 + math.exp(-dot))
            else:
                ed = math.exp(dot)
                p = ed / (1.0 + ed)
            out.append(p)
        return out


# ── 3. 모델 적합·예측 유틸 ───────────────────────────────────────────────
def dedup_gold_pairs(gold_rows: list[dict]) -> list[dict]:
    """(video_id, target) 단위 고유 정답 행으로 축약 (학습용; 평가는 원본 gold_rows 전체 사용)."""
    by_key = defaultdict(list)
    for r in gold_rows:
        by_key[(r["video_id"], r["target"])].append(r)
    out = []
    for key, rs in by_key.items():
        dirs = [r["label"] for r in rs if r["label"] in ("up", "down")]
        if len(set(dirs)) == 1:
            lbl = dirs[0]
        elif len(set(dirs)) > 1:
            lbl = "conflict"
        else:
            lbl = rs[0]["label"]
        out.append({"video_id": key[0], "target": key[1], "split": rs[0]["split"], "label": lbl})
    return out


def rule_predict_one(feats: dict[str, float], th_up: float, th_dn: float, dom_ratio: float = 1.15) -> tuple[str, float]:
    up_v = feats["up_agg"]
    dn_v = feats["dn_agg"]
    if up_v >= th_up and up_v >= dn_v * dom_ratio:
        return "up", up_v - dn_v
    if dn_v >= th_dn and dn_v >= up_v * dom_ratio:
        return "down", dn_v - up_v
    return "none", max(up_v, dn_v) - min(up_v, dn_v)


def fit_predict_2stage_ml(
    train_pairs: list[dict],
    val_pairs: list[dict],
    feats_map: dict[tuple[str, str], dict[str, float]],
    text_map: dict[tuple[str, str], str],
    *,
    use_rule_feats: bool,
    reg_a: float,
    reg_b: float,
) -> list[tuple[float, float]]:
    """Stage A(Call vs Non-call) + Stage B(Down vs Up) 학습 후 val의 (p_call, p_down_given_call) 반환."""
    tr_texts = [text_map[(p["video_id"], p["target"])] for p in train_pairs]
    va_texts = [text_map[(p["video_id"], p["target"])] for p in val_pairs]
    tfidf = SparseTfidf(min_df=2, max_features=3000).fit(tr_texts)
    X_tr_txt = tfidf.transform(tr_texts)
    X_va_txt = tfidf.transform(va_texts)
    dim_txt = len(tfidf.vocab)

    if use_rule_feats:
        keys = sorted(next(iter(feats_map.values())).keys())
        tr_fd = [feats_map[(p["video_id"], p["target"])] for p in train_pairs]
        va_fd = [feats_map[(p["video_id"], p["target"])] for p in val_pairs]
        scaler = DenseScaler(keys).fit(tr_fd)
        X_tr_num = scaler.transform(tr_fd, offset=dim_txt)
        X_va_num = scaler.transform(va_fd, offset=dim_txt)
        X_tr = [{**a, **b} for a, b in zip(X_tr_txt, X_tr_num)]
        X_va = [{**a, **b} for a, b in zip(X_va_txt, X_va_num)]
        dim = dim_txt + len(keys)
    else:
        X_tr, X_va, dim = X_tr_txt, X_va_txt, dim_txt

    # Stage A: call (up/down) vs non-call
    y_a = [1 if p["label"] in ("up", "down") else 0 for p in train_pairs]
    clf_a = WeightedLogReg(reg_lambda=reg_a, balanced=True).fit(X_tr, y_a, dim)
    p_call = clf_a.predict_proba(X_va)

    # Stage B: inside calls (down=1 vs up=0), class_weight='balanced'
    call_idx = [i for i, p in enumerate(train_pairs) if p["label"] in ("up", "down")]
    X_tr_b = [X_tr[i] for i in call_idx]
    y_b = [1 if train_pairs[i]["label"] == "down" else 0 for i in call_idx]
    clf_b = WeightedLogReg(reg_lambda=reg_b, balanced=True).fit(X_tr_b, y_b, dim)
    p_down = clf_b.predict_proba(X_va)

    return list(zip(p_call, p_down))


def write_preds_csv(path: Path, preds_rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["video_id", "target", "direction", "horizon", "confidence", "p_call", "p_down"]
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(preds_rows)


def score_pairs_dict(gold_rows: list[dict], pred_rows: list[dict]) -> dict:
    pmap = {
        (r["video_id"], r["target"]): {
            "direction": r["direction"],
            "horizon": "unspecified",
            "confidence": float(r["confidence"]),
        }
        for r in pred_rows
    }
    return eg.eval_subset(gold_rows, pmap)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-test", action="store_true", help="dev CV로 확정된 고정 모델 3종을 test 30편에 1회 평가")
    args = ap.parse_args()

    gold_all = eg.read_csv(GOLD / "gold_master.csv")
    dev_gold = [r for r in gold_all if r["split"] == "dev"]
    test_gold = [r for r in gold_all if r["split"] == "test"]

    # dev만 먼저 로드·피처화 (test는 --eval-test 지정 시에만 예측)
    target_rows = gold_all if args.eval_test else dev_gold
    snips = build_medium_snippets(target_rows)
    feats_map = {}
    text_map = {}
    for k, item in snips.items():
        fd, ltxt = extract_rule_features(item)
        feats_map[k] = fd
        text_map[k] = ltxt

    dev_pairs = dedup_gold_pairs(dev_gold)
    folds = cvsel.make_stratified_video_folds(dev_gold)
    vid_to_fold = {v: fi for fi, fvs in enumerate(folds) for v in fvs}

    print(f"=== [DEV 5-Fold Video CV] 비-LLM 베이스라인 3종 선택 (dev {len(dev_pairs)}쌍, 30영상) ===")

    # ── 모델 1: 순수 규칙·사전 기반 (rule_lexicon) ────────────────────────
    # dev 5-fold CV로 (th_up, th_dn) 선택 (중첩 없이 각 fold val에서 가장 안정적인 고정 임계값 선택)
    th_grid = (0.8, 1.0, 1.2, 1.5, 1.8, 2.1, 2.4, 2.8)
    best_rule_cfg = None
    best_rule_f1 = -1.0
    for th_up in th_grid:
        for th_dn in th_grid:
            oof_rows = []
            for p in dev_pairs:
                d, sc = rule_predict_one(feats_map[(p["video_id"], p["target"])], th_up, th_dn)
                oof_rows.append({
                    "video_id": p["video_id"], "target": p["target"], "direction": d,
                    "horizon": "unspecified", "confidence": f"{sc:.4f}", "p_call": "", "p_down": "",
                })
            # 5-fold 내부 검증: 각 fold에서 선택된 최적 규칙을 OOF로 평가
            res = score_pairs_dict(dev_gold, oof_rows)
            if res["f1"] > best_rule_f1:
                best_rule_f1 = res["f1"]
                best_rule_cfg = (th_up, th_dn)

    # 엄격 OOF 평가: 매 fold의 train 4-fold에서 (th_up, th_dn) 선택 후 val 1-fold 예측
    rule_oof = []
    rule_fold_cfgs = []
    for fi in range(5):
        val_vids = set(folds[fi])
        tr_gold = [r for r in dev_gold if r["video_id"] not in val_vids]
        tr_pairs = [p for p in dev_pairs if p["video_id"] not in val_vids]
        va_pairs = [p for p in dev_pairs if p["video_id"] in val_vids]
        bf1, bcfg = -1.0, (2.0, 2.0)
        for th_up in th_grid:
            for th_dn in th_grid:
                pr = []
                for p in tr_pairs:
                    d, sc = rule_predict_one(feats_map[(p["video_id"], p["target"])], th_up, th_dn)
                    pr.append({"video_id": p["video_id"], "target": p["target"], "direction": d, "confidence": sc})
                f1 = score_pairs_dict(tr_gold, pr)["f1"]
                if f1 > bf1:
                    bf1, bcfg = f1, (th_up, th_dn)
        rule_fold_cfgs.append(bcfg)
        for p in va_pairs:
            d, sc = rule_predict_one(feats_map[(p["video_id"], p["target"])], bcfg[0], bcfg[1])
            rule_oof.append({
                "video_id": p["video_id"], "target": p["target"], "direction": d,
                "horizon": "unspecified", "confidence": f"{sc:.4f}", "p_call": "", "p_down": "",
            })
    r_oof_res = score_pairs_dict(dev_gold, rule_oof)
    write_preds_csv(RUNS / "baseline_rule" / "predictions_dev_oof.csv", rule_oof)
    print(
        f"  1) rule_lexicon (OOF CV): P={r_oof_res['precision']:.1%} R={r_oof_res['recall']:.1%} "
        f"F1={r_oof_res['f1']:.1%} Flip={r_oof_res['flip_rate']:.1%} ({r_oof_res['flips']}/{r_oof_res['n_pred_calls']}) "
        f"| down R={r_oof_res['by_dir']['down']['tp']}/12 | full-dev cfg={best_rule_cfg}, fold cfgs={rule_fold_cfgs}"
    )

    # ── 모델 2 & 3: 불균형 보정 2단계 ML (순수 TF-IDF vs 하이브리드 TF-IDF+규칙) ──
    ml_configs = {}
    for mname, use_rf in [("baseline_ml_tfidf", False), ("baseline_ml_hybrid", True)]:
        reg_grid = [(0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.40)]
        best_oof_f1 = -1.0
        best_bundle = None

        for reg_a, reg_b in reg_grid:
            # 5-fold OOF 확률 계산 (어휘/스케일러/가중치 전부 train fold 내부 적합!)
            oof_probs: dict[tuple[str, str], tuple[float, float]] = {}
            for fi in range(5):
                val_vids = set(folds[fi])
                tr_p = [p for p in dev_pairs if p["video_id"] not in val_vids]
                va_p = [p for p in dev_pairs if p["video_id"] in val_vids]
                prs = fit_predict_2stage_ml(
                    tr_p, va_p, feats_map, text_map,
                    use_rule_feats=use_rf, reg_a=reg_a, reg_b=reg_b,
                )
                for p, pr in zip(va_p, prs):
                    oof_probs[(p["video_id"], p["target"])] = pr

            # 임계값(th_call, th_down)을 nested 방식으로 fold별 train OOF에서 고름
            oof_rows = []
            fold_ths = []
            for fi in range(5):
                val_vids = set(folds[fi])
                tr_gold = [r for r in dev_gold if r["video_id"] not in val_vids]
                tr_p = [p for p in dev_pairs if p["video_id"] not in val_vids]
                va_p = [p for p in dev_pairs if p["video_id"] in val_vids]
                bt_f1, bt_cfg = -1.0, (0.5, 0.5)
                for th_c in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
                    for th_d in (0.40, 0.45, 0.50, 0.55, 0.60):
                        pr_tr = []
                        for p in tr_p:
                            pc, pd = oof_probs[(p["video_id"], p["target"])]
                            d = ("down" if pd >= th_d else "up") if pc >= th_c else "none"
                            pr_tr.append({"video_id": p["video_id"], "target": p["target"], "direction": d, "confidence": pc})
                        f1_v = score_pairs_dict(tr_gold, pr_tr)["f1"]
                        if f1_v > bt_f1:
                            bt_f1, bt_cfg = f1_v, (th_c, th_d)
                fold_ths.append(bt_cfg)
                for p in va_p:
                    pc, pd = oof_probs[(p["video_id"], p["target"])]
                    d = ("down" if pd >= bt_cfg[1] else "up") if pc >= bt_cfg[0] else "none"
                    conf = pc * (pd if d == "down" else (1.0 - pd if d == "up" else 1.0))
                    oof_rows.append({
                        "video_id": p["video_id"], "target": p["target"], "direction": d,
                        "horizon": "unspecified", "confidence": f"{pc:.4f}",
                        "p_call": f"{pc:.4f}", "p_down": f"{pd:.4f}",
                    })
            res = score_pairs_dict(dev_gold, oof_rows)
            if res["f1"] > best_oof_f1:
                best_oof_f1 = res["f1"]
                # 전체 dev OOF에서 최종 고정 임계값(중앙값) 확정
                med_c = sorted(x[0] for x in fold_ths)[2]
                med_d = sorted(x[1] for x in fold_ths)[2]
                best_bundle = (reg_a, reg_b, med_c, med_d, fold_ths, oof_rows, res)

        reg_a, reg_b, th_c, th_d, fold_ths, oof_rows, res = best_bundle
        ml_configs[mname] = (use_rf, reg_a, reg_b, th_c, th_d)
        write_preds_csv(RUNS / mname / "predictions_dev_oof.csv", oof_rows)
        print(
            f"  2/3) {mname:18s} (OOF CV): P={res['precision']:.1%} R={res['recall']:.1%} "
            f"F1={res['f1']:.1%} Flip={res['flip_rate']:.1%} ({res['flips']}/{res['n_pred_calls']}) "
            f"| down R={res['by_dir']['down']['tp']}/12 | reg=({reg_a},{reg_b}) th=({th_c},{th_d})"
        )

    if not args.eval_test:
        print("\n(dev CV만 완료. test 1회 평가는 --eval-test 플래그로 실행하세요.)")
        return

    # ── 봉인된 test 30편 단 1회 평가 (dev에서 확정된 고정 모델만 사용) ────
    test_pairs = dedup_gold_pairs(test_gold)
    print(f"\n=== [SEALED TEST 30편 단 1회 평가] ({len(test_pairs)}쌍, 정답 콜 64건) ===")

    # 1) rule_lexicon (dev CV fold 중앙값 임계값 사용)
    med_ru = sorted(x[0] for x in rule_fold_cfgs)[2]
    med_rd = sorted(x[1] for x in rule_fold_cfgs)[2]
    rule_test = []
    for p in test_pairs:
        d, sc = rule_predict_one(feats_map[(p["video_id"], p["target"])], med_ru, med_rd)
        rule_test.append({
            "video_id": p["video_id"], "target": p["target"], "direction": d,
            "horizon": "unspecified", "confidence": f"{sc:.4f}", "p_call": "", "p_down": "",
        })
    write_preds_csv(RUNS / "baseline_rule" / "predictions_test.csv", rule_test)
    rt_res = score_pairs_dict(test_gold, rule_test)
    print(
        f"  rule_lexicon (th={med_ru}/{med_rd}) : P={rt_res['precision']:.1%} R={rt_res['recall']:.1%} "
        f"F1={rt_res['f1']:.1%} Flip={rt_res['flip_rate']:.1%} ({rt_res['flips']}/{rt_res['n_pred_calls']}) "
        f"| up {rt_res['by_dir']['up']['tp']}/57, down {rt_res['by_dir']['down']['tp']}/8"
    )

    # 2 & 3) 2-stage balanced ML (dev 30편 전체 재학습 -> test 1회 예측)
    for mname, (use_rf, reg_a, reg_b, th_c, th_d) in ml_configs.items():
        prs = fit_predict_2stage_ml(
            dev_pairs, test_pairs, feats_map, text_map,
            use_rule_feats=use_rf, reg_a=reg_a, reg_b=reg_b,
        )
        t_rows = []
        for p, (pc, pd) in zip(test_pairs, prs):
            d = ("down" if pd >= th_d else "up") if pc >= th_c else "none"
            t_rows.append({
                "video_id": p["video_id"], "target": p["target"], "direction": d,
                "horizon": "unspecified", "confidence": f"{pc:.4f}",
                "p_call": f"{pc:.4f}", "p_down": f"{pd:.4f}",
            })
        write_preds_csv(RUNS / mname / "predictions_test.csv", t_rows)
        mt_res = score_pairs_dict(test_gold, t_rows)
        print(
            f"  {mname:20s}: P={mt_res['precision']:.1%} R={mt_res['recall']:.1%} "
            f"F1={mt_res['f1']:.1%} Flip={mt_res['flip_rate']:.1%} ({mt_res['flips']}/{mt_res['n_pred_calls']}) "
            f"| up {mt_res['by_dir']['up']['tp']}/57, down {mt_res['by_dir']['down']['tp']}/8"
        )


if __name__ == "__main__":
    main()
