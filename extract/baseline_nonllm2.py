"""비-LLM 베이스라인 2차 (2026-11-30): kiwi 형태소 분석 · 상승 전용 · 한국어 사전학습 인코더 미세조정.

baseline_nonllm.py(규칙·TF-IDF·하이브리드)와 같은 medium 발췌문·근접 창, 같은 dev 5-fold 영상 분할,
같은 임계값 선택 절차(fold별 train OOF에서 (th_call, th_down) 선택 → 중앙값을 test에 고정 적용)를 쓴다.

모델:
  ml_kiwi            : 하이브리드 + kiwi 형태소 TF-IDF + 형태소 기반 술어 극성(부정·시제·명령형) 피처
  ml_hybrid_uponly   : 기존 하이브리드에서 down을 예측하지 않음 (콜 여부만 판단, 방향은 항상 up)
  ml_kiwi_uponly     : ml_kiwi의 상승 전용판
  enc_klue           : klue/roberta-base 3분류(none/up/down) 미세조정
  enc_kcbert         : beomi/kcbert-base (한국어 댓글·구어체 사전학습) 3분류 미세조정

인코더 하이퍼파라미터는 dev에서 고르지 않고 표준값으로 고정한다 (lr 2e-5, 8 epoch, 실질 batch 16, max_len 256,
가중 교차엔트로피(balanced)). 16GB 메모리 때문에 max_len 256, 8개씩 나눠 2번 누적. dev CV로는 임계값만 정한다.

실행 (.venv-enc 환경: torch, transformers, kiwipiepy 필요):
  ../.venv-enc/bin/python baseline_nonllm2.py --models ml_kiwi,ml_hybrid_uponly,ml_kiwi_uponly
  ../.venv-enc/bin/python baseline_nonllm2.py --models enc_klue,enc_kcbert
  ... --eval-test   # dev CV로 확정된 설정을 test 30편에 1회 평가
"""
import argparse
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import baseline_nonllm as B  # noqa: E402
import cv_select_stage2 as cvsel  # noqa: E402
import eval_gold as eg  # noqa: E402

RUNS = B.RUNS
TH_C_GRID = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TH_D_GRID = (0.40, 0.45, 0.50, 0.55, 0.60)
REG_GRID = [(0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, 0.40)]
ENCODERS = {"enc_klue": "klue/roberta-base", "enc_kcbert": "beomi/kcbert-base"}

# ── 1. kiwi 형태소 기반 피처 ─────────────────────────────────────────────
_KIWI = None


def kiwi():
    global _KIWI
    if _KIWI is None:
        from kiwipiepy import Kiwi
        _KIWI = Kiwi()
    return _KIWI


# 술어 어간 극성 (VV/VA 어간 또는 NNG+하(XSV) 결합). 주식·지수 기준 방향.
PRED_UP = {"오르", "올라가", "올라오", "뛰", "치솟", "상승", "반등", "급등", "랠리", "회복", "돌파", "우상향",
           "사", "담", "모으", "매수", "늘리", "확대", "편입", "보유", "버티", "들고가"}
PRED_DN = {"빠지", "떨어지", "내리", "내려가", "꺾이", "무너지", "하락", "급락", "폭락", "조정", "붕괴",
           "팔", "매도", "정리", "줄이", "축소", "피하", "덜", "손절", "털"}
NEG_VX = {"않", "말", "못하"}
NEG_MAG = {"안", "못"}
PAST_EP = {"었", "았", "였", "었었", "았었"}
IMP_EF = {"세요", "어라", "아라", "자", "ㅂ시다", "십시오", "으세요", "어야지"}


def _pred_units(toks):
    """(어간, 시작 index, 끝 index) 술어 단위 목록. NNG+XSV(하)는 NNG를 어간으로 본다."""
    units = []
    for i, t in enumerate(toks):
        if t.tag in ("VV", "VA", "VV-R", "VA-R", "VV-I", "VA-I"):
            units.append((t.form, i))
        elif t.tag == "NNG" and i + 1 < len(toks) and toks[i + 1].tag in ("XSV", "XSA"):
            units.append((t.form, i + 1))
        elif t.tag == "NNG" and t.form in ("우상향", "랠리", "손절"):
            units.append((t.form, i))
    return units


def kiwi_analyze(text: str) -> tuple[list[str], dict[str, float]]:
    """형태소 TF-IDF 토큰 목록 + 술어 극성·부정·시제·명령형 피처."""
    text = text.replace("«", " ").replace("»", " ")
    toks = kiwi().tokenize(text) if text.strip() else []
    feat_toks = []
    keep_tags = ("NNG", "NNP", "VV", "VA", "VX", "MAG", "EP", "EF", "XSV", "XSA", "ETM", "NNB", "SL")
    seq = []
    for t in toks:
        tag = t.tag.split("-")[0]
        if tag in keep_tags:
            seq.append(f"{t.form}/{tag}")
    feat_toks.extend(seq)
    feat_toks.extend(f"M2:{a}_{b}" for a, b in zip(seq, seq[1:]))

    f = Counter()
    for stem, j in _pred_units(toks):
        pol = 1 if stem in PRED_UP else (-1 if stem in PRED_DN else 0)
        if pol == 0:
            continue
        # 앞쪽 부사 부정 (안 오른다, 못 오른다)
        neg = any(toks[k].tag == "MAG" and toks[k].form in NEG_MAG for k in range(max(0, j - 2), j))
        past = fut = imp = False
        for k in range(j + 1, min(len(toks), j + 9)):
            tk = toks[k]
            if tk.tag == "VX" and tk.form in NEG_VX:
                neg = True
            elif tk.tag in ("VCN",) or (tk.form == "아니" and tk.tag.startswith("V")):
                neg = True
            elif tk.tag == "EP" and tk.form in PAST_EP:
                past = True
            elif tk.tag == "EP" and tk.form == "겠":
                fut = True
            elif tk.tag == "ETM" and tk.form in ("ᆯ", "을", "를") and k + 1 < len(toks) \
                    and toks[k + 1].form in ("것", "거", "수", "가능성"):
                fut = True
            elif tk.tag == "EF":
                if tk.form in IMP_EF:
                    imp = True
                break
            if tk.tag.startswith("S") and tk.form in (".", "?", "!"):
                break
        if neg:
            pol = -pol
            f["neg"] += 1
        d = "up" if pol > 0 else "dn"
        tense = "past" if past and not fut else ("fut" if fut else "pres")
        f[f"{d}_{tense}"] += 1
        if imp:
            f[f"{d}_imp"] += 1
        feat_toks.append(f"PRED:{d}:{tense}" + (":imp" if imp else ""))
    keys = ["up_past", "up_fut", "up_pres", "up_imp", "dn_past", "dn_fut", "dn_pres", "dn_imp", "neg"]
    feats = {f"k_{k}": math.log1p(f[k]) for k in keys}
    up_fwd = f["up_fut"] + f["up_pres"] + 2 * f["up_imp"]
    dn_fwd = f["dn_fut"] + f["dn_pres"] + 2 * f["dn_imp"]
    feats["k_net_fwd"] = math.log1p(up_fwd) - math.log1p(dn_fwd)
    return feat_toks, feats


class TokTfidf:
    """미리 토큰화된 목록용 TF-IDF (B.SparseTfidf와 같은 가중 방식)."""

    def __init__(self, min_df: int = 2, max_features: int = 3000):
        self.min_df, self.max_features = min_df, max_features
        self.vocab, self.idf = {}, []

    def fit(self, docs):
        df, tf_tot = Counter(), Counter()
        n = len(docs)
        for toks in docs:
            tf_tot.update(toks)
            df.update(set(toks))
        kept = [k for k, c in df.items() if self.min_df <= c <= int(0.85 * n)]
        kept.sort(key=lambda k: (-tf_tot[k], k))
        kept = kept[: self.max_features]
        self.vocab = {k: i for i, k in enumerate(kept)}
        self.idf = [math.log((1.0 + n) / (1.0 + df[k])) + 1.0 for k in kept]
        return self

    def transform(self, docs):
        out = []
        for toks in docs:
            c = Counter(k for k in toks if k in self.vocab)
            raw = {self.vocab[k]: (1.0 + math.log(v)) * self.idf[self.vocab[k]] for k, v in c.items()}
            norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
            out.append({i: v / norm for i, v in raw.items()})
        return out


def fit_predict_kiwi(train_pairs, val_pairs, feats_map, text_map, kiwi_map, reg_a, reg_b):
    """하이브리드(음절·어절 TF-IDF + 규칙 피처) + kiwi 형태소 TF-IDF + kiwi 술어 피처, 2단계 로지스틱."""
    key = lambda p: (p["video_id"], p["target"])  # noqa: E731
    tr_t = [text_map[key(p)] for p in train_pairs]
    va_t = [text_map[key(p)] for p in val_pairs]
    tf1 = B.SparseTfidf(min_df=2, max_features=3000).fit(tr_t)
    X_tr, X_va = tf1.transform(tr_t), tf1.transform(va_t)
    off = len(tf1.vocab)

    tr_k = [kiwi_map[key(p)][0] for p in train_pairs]
    va_k = [kiwi_map[key(p)][0] for p in val_pairs]
    tf2 = TokTfidf(min_df=2, max_features=2000).fit(tr_k)
    shift = lambda vs, o: [{i + o: v for i, v in d.items()} for d in vs]  # noqa: E731
    X_tr = [{**a, **b} for a, b in zip(X_tr, shift(tf2.transform(tr_k), off))]
    X_va = [{**a, **b} for a, b in zip(X_va, shift(tf2.transform(va_k), off))]
    off += len(tf2.vocab)

    dense = lambda p: {**feats_map[key(p)], **kiwi_map[key(p)][1]}  # noqa: E731
    keys = sorted(dense(train_pairs[0]).keys())
    tr_d, va_d = [dense(p) for p in train_pairs], [dense(p) for p in val_pairs]
    sc = B.DenseScaler(keys).fit(tr_d)
    X_tr = [{**a, **b} for a, b in zip(X_tr, sc.transform(tr_d, offset=off))]
    X_va = [{**a, **b} for a, b in zip(X_va, sc.transform(va_d, offset=off))]
    dim = off + len(keys)

    y_a = [1 if p["label"] in ("up", "down") else 0 for p in train_pairs]
    p_call = B.WeightedLogReg(reg_lambda=reg_a, balanced=True).fit(X_tr, y_a, dim).predict_proba(X_va)
    ci = [i for i, p in enumerate(train_pairs) if p["label"] in ("up", "down")]
    y_b = [1 if train_pairs[i]["label"] == "down" else 0 for i in ci]
    p_down = B.WeightedLogReg(reg_lambda=reg_b, balanced=True).fit([X_tr[i] for i in ci], y_b, dim).predict_proba(X_va)
    return list(zip(p_call, p_down))


# ── 2. 한국어 사전학습 인코더 미세조정 ───────────────────────────────────
ENC_CFG = dict(lr=2e-5, epochs=8, batch=16, micro_batch=8, max_len=256, weight_decay=0.01, warmup=0.1)
LBL = {"up": 1, "down": 2}


def _enc_inputs(pairs, snips, text_map):
    tg, tx, y = [], [], []
    for p in pairs:
        k = (p["video_id"], p["target"])
        tg.append(p["target"])
        tx.append(text_map[k] or snips[k]["title"])
        y.append(LBL.get(p["label"], 0))
    return tg, tx, y


def fit_predict_encoder(model_name, train_pairs, val_pairs, snips, text_map, seed):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    random.seed(seed)
    torch.manual_seed(seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=3).to(dev)
    max_len = min(ENC_CFG["max_len"], tok.model_max_length if tok.model_max_length < 10**6 else 512)

    tg, tx, y = _enc_inputs(train_pairs, snips, text_map)
    cnt = Counter(y)
    n = len(y)
    cw = torch.tensor([n / (3.0 * max(1, cnt[c])) for c in range(3)], dtype=torch.float32, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=cw)

    def batches(tg_, tx_, idx, size):
        for s in range(0, len(idx), size):
            b = idx[s: s + size]
            enc = tok([tg_[i] for i in b], [tx_[i] for i in b], truncation="only_second",
                      max_length=max_len, padding=True, return_tensors="pt")
            # klue/roberta는 BertTokenizer라 token_type_ids=1을 내보내지만 type_vocab_size가 1이다
            if getattr(model.config, "type_vocab_size", 2) <= 1:
                enc.pop("token_type_ids", None)
            yield b, {k: v.to(dev) for k, v in enc.items()}

    steps = math.ceil(n / ENC_CFG["batch"]) * ENC_CFG["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=ENC_CFG["lr"], weight_decay=ENC_CFG["weight_decay"])
    sch = get_linear_schedule_with_warmup(opt, int(ENC_CFG["warmup"] * steps), steps)
    yt = torch.tensor(y, device=dev)
    rng = random.Random(seed)
    model.train()
    for _ in range(ENC_CFG["epochs"]):
        idx = list(range(n))
        rng.shuffle(idx)
        # 16GB 통합 메모리 한도: micro_batch씩 나눠 계산하고 batch마다 한 번 갱신 (gradient accumulation)
        for s in range(0, n, ENC_CFG["batch"]):
            big = idx[s: s + ENC_CFG["batch"]]
            for b, enc in batches(tg, tx, big, ENC_CFG["micro_batch"]):
                loss = loss_fn(model(**enc).logits, yt[b]) * (len(b) / len(big))
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            opt.zero_grad()

    model.eval()
    vg, vx, _ = _enc_inputs(val_pairs, snips, text_map)
    out = [None] * len(val_pairs)
    with torch.no_grad():
        for b, enc in batches(vg, vx, list(range(len(val_pairs))), ENC_CFG["micro_batch"]):
            pr = torch.softmax(model(**enc).logits.float(), dim=-1).cpu().tolist()
            for i, (pn, pu, pd) in zip(b, pr):
                out[i] = (1.0 - pn, pd / max(pu + pd, 1e-9))
    del model
    if dev.type == "mps":
        torch.mps.empty_cache()
    return out


def fit_predict_encoder_avg(model_name, train_pairs, val_pairs, snips, text_map, seeds):
    runs = [fit_predict_encoder(model_name, train_pairs, val_pairs, snips, text_map, s) for s in seeds]
    return [(sum(r[i][0] for r in runs) / len(runs), sum(r[i][1] for r in runs) / len(runs))
            for i in range(len(val_pairs))]


# ── 3. 임계값 선택 (baseline_nonllm.py와 같은 절차) ──────────────────────
def to_rows(pairs, probs, th_c, th_d):
    rows = []
    for p in pairs:
        pc, pd = probs[(p["video_id"], p["target"])]
        d = ("down" if pd >= th_d else "up") if pc >= th_c else "none"
        rows.append({"video_id": p["video_id"], "target": p["target"], "direction": d,
                     "horizon": "unspecified", "confidence": f"{pc:.4f}",
                     "p_call": f"{pc:.4f}", "p_down": f"{pd:.4f}"})
    return rows


def select_thresholds(oof_probs, dev_pairs, dev_gold, folds, uponly=False):
    """fold마다 나머지 4 fold의 OOF 확률로 (th_c, th_d)를 고르고 해당 fold에 적용 → OOF 결과와 중앙값 임계값."""
    th_d_grid = (9.9,) if uponly else TH_D_GRID
    oof_rows, fold_ths = [], []
    for fi in range(5):
        vv = set(folds[fi])
        tr_gold = [r for r in dev_gold if r["video_id"] not in vv]
        tr_p = [p for p in dev_pairs if p["video_id"] not in vv]
        va_p = [p for p in dev_pairs if p["video_id"] in vv]
        best = (-1.0, (0.5, th_d_grid[0]))
        for tc in TH_C_GRID:
            for td in th_d_grid:
                f1 = B.score_pairs_dict(tr_gold, to_rows(tr_p, oof_probs, tc, td))["f1"]
                if f1 > best[0]:
                    best = (f1, (tc, td))
        fold_ths.append(best[1])
        oof_rows.extend(to_rows(va_p, oof_probs, *best[1]))
    med = (sorted(x[0] for x in fold_ths)[2], sorted(x[1] for x in fold_ths)[2])
    return oof_rows, med, fold_ths, B.score_pairs_dict(dev_gold, oof_rows)


def cv_probs(fn, dev_pairs, folds):
    probs = {}
    for fi in range(5):
        vv = set(folds[fi])
        tr = [p for p in dev_pairs if p["video_id"] not in vv]
        va = [p for p in dev_pairs if p["video_id"] in vv]
        t0 = time.time()
        for p, pr in zip(va, fn(tr, va)):
            probs[(p["video_id"], p["target"])] = pr
        print(f"    fold {fi}: {time.time() - t0:.0f}s", flush=True)
    return probs


def report(name, res, n_down):
    return (f"P={res['precision']:.1%} R={res['recall']:.1%} F1={res['f1']:.1%} "
            f"Flip={res['flip_rate']:.1%} ({res['flips']}/{res['n_pred_calls']}) "
            f"| up {res['by_dir']['up']['tp']}, down {res['by_dir']['down']['tp']}/{n_down}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--eval-test", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    models = args.models.split(",")
    seeds = [int(s) for s in args.seeds.split(",")]

    gold_all = eg.read_csv(B.GOLD / "gold_master.csv")
    dev_gold = [r for r in gold_all if r["split"] == "dev"]
    test_gold = [r for r in gold_all if r["split"] == "test"]
    snips = B.build_medium_snippets(gold_all if args.eval_test else dev_gold)
    feats_map, text_map = {}, {}
    for k, it in snips.items():
        feats_map[k], text_map[k] = B.extract_rule_features(it)
    need_kiwi = any("kiwi" in m for m in models)
    kiwi_map = {k: kiwi_analyze(t) for k, t in text_map.items()} if need_kiwi else {}

    dev_pairs = B.dedup_gold_pairs(dev_gold)
    test_pairs = B.dedup_gold_pairs(test_gold)
    folds = cvsel.make_stratified_video_folds(dev_gold)

    for m in models:
        print(f"=== {m} (dev 5-fold 영상 CV, {len(dev_pairs)}쌍) ===", flush=True)
        state_path = RUNS / f"baseline_{m}" / "cv_state.json"
        uponly = m.endswith("_uponly")
        base = m[: -len("_uponly")] if uponly else m

        if base in ("ml_kiwi", "ml_hybrid"):
            best = None
            for ra, rb in REG_GRID:
                if base == "ml_kiwi":
                    fn = lambda tr, va, ra=ra, rb=rb: fit_predict_kiwi(tr, va, feats_map, text_map, kiwi_map, ra, rb)  # noqa: E731
                else:
                    fn = lambda tr, va, ra=ra, rb=rb: B.fit_predict_2stage_ml(  # noqa: E731
                        tr, va, feats_map, text_map, use_rule_feats=True, reg_a=ra, reg_b=rb)
                probs = cv_probs(fn, dev_pairs, folds)
                rows, med, fths, res = select_thresholds(probs, dev_pairs, dev_gold, folds, uponly)
                print(f"  reg=({ra},{rb}) OOF {report(m, res, 12)}", flush=True)
                if best is None or res["f1"] > best[0]:
                    best = (res["f1"], (ra, rb), rows, med, fths, res)
            _, reg, rows, med, fths, res = best
            state = {"reg": reg, "th": med, "fold_ths": fths}
            final_fn = (lambda tr, va: fit_predict_kiwi(tr, va, feats_map, text_map, kiwi_map, *reg)) if base == "ml_kiwi" \
                else (lambda tr, va: B.fit_predict_2stage_ml(tr, va, feats_map, text_map, use_rule_feats=True,
                                                             reg_a=reg[0], reg_b=reg[1]))
        elif base in ENCODERS:
            name = ENCODERS[base]
            if state_path.exists() and not args.eval_test:
                print("  (기존 cv_state.json 덮어씀)")
            if args.eval_test and state_path.exists():
                state = json.loads(state_path.read_text())
                med = tuple(state["th"])
                rows = None
            else:
                fn = lambda tr, va: fit_predict_encoder_avg(name, tr, va, snips, text_map, seeds)  # noqa: E731
                probs = cv_probs(fn, dev_pairs, folds)
                rows, med, fths, res = select_thresholds(probs, dev_pairs, dev_gold, folds, uponly)
                state = {"model": name, "cfg": ENC_CFG, "seeds": seeds, "th": med, "fold_ths": fths,
                         "oof_probs": {f"{k[0]}|{k[1]}": v for k, v in probs.items()}}
            final_fn = lambda tr, va: fit_predict_encoder_avg(name, tr, va, snips, text_map, seeds)  # noqa: E731
        else:
            raise SystemExit(f"unknown model {m}")

        if rows is not None:
            print(f"  ▶ 선택: th={med} | OOF {report(m, res, 12)}", flush=True)
            state_path.parent.mkdir(parents=True, exist_ok=True)
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=1))
            B.write_preds_csv(RUNS / f"baseline_{m}" / "predictions_dev_oof.csv", rows)

        if args.eval_test:
            t0 = time.time()
            prs = final_fn(dev_pairs, test_pairs)
            probs_t = {(p["video_id"], p["target"]): pr for p, pr in zip(test_pairs, prs)}
            t_rows = to_rows(test_pairs, probs_t, *med)
            B.write_preds_csv(RUNS / f"baseline_{m}" / "predictions_test.csv", t_rows)
            tres = B.score_pairs_dict(test_gold, t_rows)
            print(f"  ■ TEST (1회, th={med}, {time.time() - t0:.0f}s): {report(m, tres, 8)}", flush=True)


if __name__ == "__main__":
    main()
