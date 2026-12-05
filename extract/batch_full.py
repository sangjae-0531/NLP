"""전체 수집분 stage2_medium 추출을 OpenAI Batch API로 실행 (2026-11-30).

요청 본문은 extract/stage2.py의 call_one()과 똑같이 만든다
(SYSTEM, SCHEMA, build_user_prompt('medium'), 발췌 앞 2문단 + 뒤 3문단, 상한 5,000자,
gpt-4.1-mini-2025-04-14, temperature=0, logprobs=True, top_logprobs=20).
후보 (영상, 자산 그룹)과 메타 필드는 build_gold.py / expand_gold_60.py가 gold 후보를 만든 방식과 같다.

단계 (API를 쓰는 단계는 submit·collect·resync뿐):
  python3 extract/batch_full.py build          # 요청 JSONL + manifest 생성 (로컬, 무료)
  python3 extract/batch_full.py verify-gold    # gold 60편: 이 빌더 프롬프트 == stage2.py 프롬프트인지 대조 (로컬)
  python3 extract/batch_full.py check          # 요청 파일 점검 (중복 id, 크기, 개수, 본문 설정) (로컬)
  python3 extract/batch_full.py submit --part 0  # 파트 하나 제출 (이미 제출된 파트는 거부)
  python3 extract/batch_full.py status         # 제출한 배치 상태
  python3 extract/batch_full.py collect        # 끝난 배치 결과 받기 → 행별 레코드
  python3 extract/batch_full.py resync         # logprobs 누락·실패 행만 일반 호출로 재요청

산출물: data/full/stage2_batch/ (data/full/은 .gitignore 대상)
"""
import argparse
import csv
import gzip
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).parent))
import build_gold as bg  # noqa: E402
import costlog  # noqa: E402
import eval_gold as eg  # noqa: E402
import preprocess  # noqa: E402
import stage2 as s2  # noqa: E402
from run_extract import load_key  # noqa: E402

ROOT = bg.ROOT
FULL = ROOT / "data" / "full"
OUTD = FULL / "stage2_batch"
REQD = OUTD / "requests"
RAWD = OUTD / "raw"
RECD = OUTD / "records"
MANIFEST = OUTD / "manifest.csv"
STATE = OUTD / "batches.json"

MODEL = s2.MODEL_DEFAULT            # gpt-4.1-mini-2025-04-14 (gold 평가와 같은 스냅샷)
MODE = "medium"
BEFORE, AFTER = 2, 3
SNIPPET_MAX = 5000
MAX_REQ_PER_PART = 50_000           # Batch API 한도
MAX_BYTES_PER_PART = 150 * 1024**2  # 한도 200 MB(10^6 기준일 수 있음)보다 넉넉히
BATCH_DISCOUNT = 0.5

MANIFEST_COLS = ["custom_id", "part", "video_id", "source", "channel", "guest", "upload_date",
                 "title", "target", "target_type", "ticker", "rank", "n_mentions"]


def fmt_date(d: str) -> str:
    return f"{d[:4]}-{d[4:6]}-{d[6:]}"


def read_meta() -> dict[tuple[str, str], dict]:
    """(source, video_id) → meta. build_gold.load_eligible_videos와 같은 열 해석."""
    out = {}
    for src, path in (("main", FULL / "meta_main.tsv"), ("guest", FULL / "meta_guest.tsv")):
        for line in open(path, encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            key = (src, p[0])
            if key not in out:
                out[key] = {"channel": p[2], "upload_date": p[3], "title": p[6]}
    return out


def guest_names() -> dict[str, str]:
    return {r["video_id"]: r["guests"] for r in csv.DictReader(open(FULL / "guests_by_video.csv", encoding="utf-8-sig"))
            if r.get("n_guests") == "1"}


def setup_patterns():
    groups = bg.build_target_groups()
    sel_pats, group_info = bg.compile_group_patterns(groups)
    preprocess.SUBS = FULL / "subs"
    bg.SNIPPET_MAX_CHARS = SNIPPET_MAX
    return groups, sel_pats, group_info


def video_pairs(vid: str, source: str, meta: dict, guests: dict, sel_pats, group_info):
    """한 영상의 (cand, snippet) 목록. 순서는 gold와 같이 첫 등장 순."""
    c = preprocess.clean(vid)
    paras = bg.paragraph_index(c)
    found = bg.find_groups(c.text, sel_pats)
    order = sorted(found, key=lambda g: found[g][0][0])
    out = []
    for gname in order:
        hits = found[gname]
        # gold 후보의 hit_times는 build_snippet 기본 인자로 만든 값 (인자와 무관하게 같음)
        _, hit_times, _ = bg.build_snippet(paras, hits)
        snippet, _, _ = bg.build_snippet(paras, hits, before=BEFORE, after=AFTER)
        surfs = list(dict.fromkeys(s for _, _, s in hits))
        gi = group_info[gname]
        cand = {
            "video_id": vid,
            "source": source,
            "channel": meta["channel"],
            # gold 규칙: 게스트 소스 영상만 게스트 이름, 본채널 영상은 빈칸(→ '없음')
            "guest": guests.get(vid, "") if source == "guest" else "",
            "upload_date": fmt_date(meta["upload_date"]),
            "title": meta["title"],
            "target": gname,
            "target_type": gi["target_type"],
            "ticker": gi["ticker"],
            "rank": gi["rank"],
            "direction_note": gi["direction_note"],
            "n_mentions": len(hits),
            "matched_surfaces": ", ".join(surfs[:8]),
            "hit_times": ", ".join(hit_times[:10]),
        }
        cand["custom_id"] = f"{vid}|{gi['rank']}"
        out.append((cand, snippet))
    return out


def request_body(cand: dict, snippet: str) -> dict:
    return {
        "model": MODEL,
        "temperature": 0,
        "logprobs": True,
        "top_logprobs": 20,
        "response_format": {"type": "json_schema", "json_schema": s2.SCHEMA},
        "messages": [
            {"role": "system", "content": s2.SYSTEM},
            {"role": "user", "content": s2.build_user_prompt(MODE, cand, snippet)},
        ],
    }


# ── build ────────────────────────────────────────────────────────────────
def cmd_build(_args) -> None:
    if STATE.exists() and json.loads(STATE.read_text()).get("batches"):
        sys.exit("이미 제출된 배치가 있어 요청 파일을 다시 만들지 않습니다 (batches.json 확인).")
    REQD.mkdir(parents=True, exist_ok=True)
    _, sel_pats, group_info = setup_patterns()
    meta = read_meta()
    guests = guest_names()
    vids = [r for r in csv.DictReader(open(FULL / "video_speakers.csv", encoding="utf-8-sig"))
            if r["include_in_extract"] == "1"]
    vids.sort(key=lambda r: (r["upload_date"], r["video_id"]))

    part, n_in_part, bytes_in_part = 0, 0, 0
    fh = open(REQD / f"part_{part:02d}.jsonl", "w", encoding="utf-8")
    man = open(MANIFEST, "w", encoding="utf-8-sig", newline="")
    mw = csv.DictWriter(man, MANIFEST_COLS, extrasaction="ignore")
    mw.writeheader()
    t0 = time.time()
    n_pairs = n_zero = 0
    errors = []
    for i, r in enumerate(vids):
        key = (r["source"], r["video_id"])
        if key not in meta:
            errors.append((r["video_id"], "meta 없음"))
            continue
        try:
            pairs = video_pairs(r["video_id"], r["source"], meta[key], guests, sel_pats, group_info)
        except Exception as e:  # noqa: BLE001
            errors.append((r["video_id"], repr(e)))
            continue
        n_zero += not pairs
        # 한 영상의 쌍은 같은 파트에 넣는다
        lines = [json.dumps({"custom_id": c["custom_id"], "method": "POST", "url": "/v1/chat/completions",
                             "body": request_body(c, s)}, ensure_ascii=False) + "\n" for c, s in pairs]
        add_bytes = sum(len(x.encode("utf-8")) for x in lines)
        if n_in_part and (n_in_part + len(lines) > MAX_REQ_PER_PART or bytes_in_part + add_bytes > MAX_BYTES_PER_PART):
            fh.close()
            part += 1
            n_in_part, bytes_in_part = 0, 0
            fh = open(REQD / f"part_{part:02d}.jsonl", "w", encoding="utf-8")
        fh.writelines(lines)
        n_in_part += len(lines)
        bytes_in_part += add_bytes
        n_pairs += len(lines)
        for c, _ in pairs:
            mw.writerow({**c, "part": part})
        if i % 1000 == 0:
            print(f"  {i}/{len(vids)} videos, {n_pairs} pairs, part {part}, {time.time()-t0:.0f}s", flush=True)
    fh.close()
    man.close()
    print(f"\n[build] videos {len(vids)}, pairs {n_pairs}, zero-candidate videos {n_zero}, parts {part + 1}")
    if errors:
        print(f"  ERRORS {len(errors)}:", errors[:10])


# ── verify-gold ──────────────────────────────────────────────────────────
def cmd_verify_gold(_args) -> None:
    """gold 후보 CSV + stage2.py 방식으로 만든 프롬프트와, 이 빌더로 만든 프롬프트를 쌍마다 대조."""
    _, sel_pats, group_info = setup_patterns()
    meta = read_meta()
    guests = guest_names()
    gold = eg.read_csv(s2.GOLD / "candidates_all.csv")
    by_vid: dict[str, list[dict]] = {}
    for r in gold:
        by_vid.setdefault(r["video_id"], []).append(r)
    src_of = {r["video_id"]: r["source"] for r in csv.DictReader(open(FULL / "video_speakers.csv", encoding="utf-8-sig"))}

    n_same = n_diff = 0
    problems = []
    for vid, rows in by_vid.items():
        src = src_of.get(vid) or ("guest" if rows[0]["guest"] else "main")
        mine = video_pairs(vid, src, meta[(src, vid)], guests, sel_pats, group_info)
        mine_by_t = {c["target"]: (c, s) for c, s in mine}
        if [c["target"] for c, _ in mine] != [r["target"] for r in rows]:
            problems.append((vid, "후보 대상 목록/순서 불일치",
                             [c["target"] for c, _ in mine], [r["target"] for r in rows]))
        # stage2.py main()과 같은 방식으로 기준 프롬프트 생성
        c0 = preprocess.clean(vid)
        paras = bg.paragraph_index(c0)
        hits_map = bg.find_groups(c0.text, sel_pats)
        for r in rows:
            snip, _, _ = bg.build_snippet(paras, hits_map.get(r["target"], []), before=2, after=3)
            ref = request_body(r, snip)
            if r["target"] not in mine_by_t:
                n_diff += 1
                problems.append((r["row_id"], "빌더에 없는 대상", r["target"]))
                continue
            got = request_body(*mine_by_t[r["target"]])
            if json.dumps(ref, ensure_ascii=False) == json.dumps(got, ensure_ascii=False):
                n_same += 1
            else:
                n_diff += 1
                um_ref, um_got = ref["messages"][1]["content"], got["messages"][1]["content"]
                k = next((i for i in range(min(len(um_ref), len(um_got))) if um_ref[i] != um_got[i]), None)
                problems.append((r["row_id"], "프롬프트 불일치",
                                 um_ref[max(0, (k or 0) - 40):(k or 0) + 60], um_got[max(0, (k or 0) - 40):(k or 0) + 60]))
    print(f"[verify-gold] gold 영상 {len(by_vid)}편, 쌍 {n_same + n_diff}개: 일치 {n_same}, 불일치 {n_diff}")
    for p in problems[:15]:
        print("  ", p)


# ── check ────────────────────────────────────────────────────────────────
def cmd_check(_args) -> None:
    ids = set()
    dup = 0
    tot = 0
    bad = []
    for f in sorted(REQD.glob("part_*.jsonl")):
        n = 0
        models = set()
        for line in open(f, encoding="utf-8"):
            q = json.loads(line)
            n += 1
            if q["custom_id"] in ids:
                dup += 1
            ids.add(q["custom_id"])
            b = q["body"]
            models.add(b["model"])
            if not (b["temperature"] == 0 and b["logprobs"] is True and b["top_logprobs"] == 20
                    and q["url"] == "/v1/chat/completions" and b["messages"][0]["content"] == s2.SYSTEM
                    and b["response_format"]["json_schema"] == s2.SCHEMA and len(b["messages"]) == 2
                    and "[해당 대상 등장 구간 발췌" in b["messages"][1]["content"]):
                bad.append(q["custom_id"])
        size = f.stat().st_size / 1024**2
        tot += n
        print(f"  {f.name}: {n:,} requests, {size:.1f} MB, models={models}")
        if n > MAX_REQ_PER_PART or f.stat().st_size > 190 * 10**6:
            print("    !! 한도 초과")
    man = list(csv.DictReader(open(MANIFEST, encoding="utf-8-sig")))
    print(f"[check] total {tot:,} requests, unique ids {len(ids):,}, duplicates {dup}, "
          f"body mismatches {len(bad)}, manifest rows {len(man):,}")


# ── submit / status ──────────────────────────────────────────────────────
def load_state() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"batches": {}}


def save_state(st: dict) -> None:
    STATE.write_text(json.dumps(st, ensure_ascii=False, indent=1))


def client():
    load_key()
    from openai import OpenAI
    return OpenAI(timeout=600, max_retries=3)


def cmd_submit(args) -> None:
    st = load_state()
    name = f"part_{args.part:02d}"
    if name in st["batches"] and not args.force:
        sys.exit(f"{name}은 이미 제출됨: {st['batches'][name]['batch_id']} (중복 제출 방지)")
    path = REQD / f"{name}.jsonl"
    cl = client()
    fobj = cl.files.create(file=open(path, "rb"), purpose="batch")
    b = cl.batches.create(input_file_id=fobj.id, endpoint="/v1/chat/completions", completion_window="24h",
                          metadata={"project": "human-indicator", "part": name})
    st["batches"][name] = {"batch_id": b.id, "input_file_id": fobj.id,
                           "submitted": datetime.now().isoformat(timespec="seconds")}
    save_state(st)
    print(f"submitted {name}: {b.id} ({b.status})")


def cmd_status(_args) -> None:
    st = load_state()
    cl = client()
    for name, info in sorted(st["batches"].items()):
        b = cl.batches.retrieve(info["batch_id"])
        print(f"  {name} {b.id} {b.status} {b.request_counts} errors={b.errors}")


# ── collect / resync ─────────────────────────────────────────────────────
def ns(x):
    if isinstance(x, dict):
        return SimpleNamespace(**{k: ns(v) for k, v in x.items()})
    if isinstance(x, list):
        return [ns(v) for v in x]
    return x


def make_record(cand: dict, parsed: dict, metrics: dict, usage: dict, cost_usd: float, via: str) -> dict:
    """stage2.call_one()의 레코드와 같은 판정 규칙 (medium, qfirst 아님)."""
    is_call = bool(parsed["is_forward"] and parsed["is_own_view"] and parsed["is_price_view"])
    raw_dir = parsed["direction"]
    final_dir = raw_dir if is_call else "none"
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return {
        "custom_id": cand["custom_id"], "video_id": cand["video_id"], "target": cand["target"],
        "target_type": cand["target_type"], "ticker": cand["ticker"], "mode": MODE, "model": MODEL, "via": via,
        "is_target_match": True,
        "is_forward": parsed["is_forward"], "is_own_view": parsed["is_own_view"],
        "is_price_view": parsed["is_price_view"], "is_call": is_call,
        "raw_direction": raw_dir, "direction": final_dir,
        "horizon": parsed["horizon"] if final_dir in ("up", "down", "neutral") else "unspecified",
        "quote": parsed["quote"], **metrics,
        "prompt_tokens": usage.get("prompt_tokens", 0), "cached_tokens": cached,
        "completion_tokens": usage.get("completion_tokens", 0), "cost_usd": round(cost_usd, 6),
    }


def parse_batch_line(rec: dict, cand: dict):
    """(record | None, problem | None). logprobs 누락은 problem으로 돌려 resync 대상."""
    resp = rec.get("response") or {}
    if resp.get("status_code") != 200:
        return None, f"http {resp.get('status_code')} {rec.get('error')}"
    body = resp["body"]
    ch = body["choices"][0]
    if ch.get("finish_reason") != "stop":
        return None, f"finish_reason {ch.get('finish_reason')}"
    lp = (ch.get("logprobs") or {}).get("content")
    if not lp:
        return None, "logprobs missing"
    raw = ch["message"]["content"] or ""
    parsed = json.loads(raw)
    metrics = s2.extract_logprob_metrics(raw, parsed, ns(lp))
    if metrics["min_all_margin"] is None:
        return None, "margin not computable"
    usage = body["usage"]
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    usd = costlog.cost(MODEL, usage["prompt_tokens"], cached, usage["completion_tokens"]) * BATCH_DISCOUNT
    return make_record(cand, parsed, metrics, usage, usd, "batch"), None


def load_manifest() -> dict[str, dict]:
    return {r["custom_id"]: r for r in csv.DictReader(open(MANIFEST, encoding="utf-8-sig"))}


def download_file(cl, fid: str, dest: Path) -> None:
    """배치 출력 파일 받기. 파트당 ~1.6–1.9GB(logprobs 포함)인데 서버가 ~15분(약 2MB/s)에 연결을 끊고
    이어받기(Range)도 지원하지 않는다. 그래서 curl로 받은 만큼 쓰고, 잘린 마지막 줄만 버린다.
    빠진 행은 collect가 problems에 'no result'로 남기고 resync가 일반 호출로 채운다."""
    import os
    import subprocess
    expected = cl.files.retrieve(fid).bytes
    tmp = dest.with_suffix(".part")
    t0 = time.time()
    best = 0
    for attempt in range(5):  # 연결이 일찍 끊기면 다시 받고, 가장 많이 받은 것을 쓴다
        try_path = tmp.with_suffix(f".try{attempt}")
        r = subprocess.run(
            ["curl", "-sS", "-K", "-", "--max-time", "3000", "-o", str(try_path),
             f"https://api.openai.com/v1/files/{fid}/content"],
            input=f'header = "Authorization: Bearer {os.environ["OPENAI_API_KEY"]}"\n',
            text=True, capture_output=True)
        got = try_path.stat().st_size if try_path.exists() else 0
        print(f"    try {attempt}: {got / 1024**2:,.0f} MB, curl exit {r.returncode} {r.stderr.strip()}", flush=True)
        if got > best:
            best = got
            try_path.replace(tmp)
        else:
            try_path.unlink(missing_ok=True)
        if best >= 0.98 * expected:
            break
        time.sleep(120)
    if best == 0:
        sys.exit(f"download failed {dest.name}")
    with open(tmp, "rb+") as f:  # 마지막 줄이 잘렸으면 마지막 개행 뒤를 버림
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - 2_000_000))
        tail = f.read()
        if not tail.endswith(b"\n"):
            f.truncate(size - len(tail) + tail.rfind(b"\n") + 1)
    tmp.rename(dest)
    got = dest.stat().st_size
    note = "complete" if got >= expected - 1 else f"PARTIAL {got / expected:.1%} (curl: {r.stderr.strip()})"
    print(f"  downloaded {dest.name}: {got / 1024**2:,.0f} / {expected / 1024**2:,.0f} MB, "
          f"{time.time() - t0:.0f}s, {note}", flush=True)


def cmd_collect(_args) -> None:
    st = load_state()
    cl = client()
    RAWD.mkdir(parents=True, exist_ok=True)
    RECD.mkdir(parents=True, exist_ok=True)
    man = load_manifest()
    for name, info in sorted(st["batches"].items()):
        b = cl.batches.retrieve(info["batch_id"])
        print(f"{name}: {b.status} {b.request_counts}")
        if b.status not in ("completed", "expired", "cancelled", "failed"):
            continue
        for kind, fid in (("output", b.output_file_id), ("error", b.error_file_id)):
            dest = RAWD / f"{name}_{kind}.jsonl"
            # raw는 받은 뒤 gzip으로 보관한다(15GB → 약 2GB). .gz가 있으면 다시 받지 않는다.
            if fid and not dest.exists() and not dest.with_suffix(".jsonl.gz").exists():
                download_file(cl, fid, dest)
        out_path = RECD / f"{name}.jsonl"
        prob_path = RECD / f"{name}_problems.csv"
        n_ok, probs, seen = 0, [], set()
        with open(out_path, "w", encoding="utf-8") as fo:
            for kind in ("output", "error"):
                p = RAWD / f"{name}_{kind}.jsonl"
                if p.exists():
                    fh = open(p, encoding="utf-8")
                elif p.with_suffix(".jsonl.gz").exists():
                    fh = gzip.open(p.with_suffix(".jsonl.gz"), "rt", encoding="utf-8")
                else:
                    continue
                for line in fh:
                    rec = json.loads(line)
                    cid = rec["custom_id"]
                    seen.add(cid)
                    try:
                        r, prob = parse_batch_line(rec, man[cid])
                    except Exception as e:  # noqa: BLE001
                        r, prob = None, f"parse error {e!r}"
                    if r:
                        fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                        n_ok += 1
                    else:
                        probs.append((cid, prob))
        part_no = int(name.split("_")[1])
        missing = [cid for cid, m in man.items() if int(m["part"]) == part_no and cid not in seen]
        probs += [(cid, "no result (expired/cancelled)") for cid in missing]
        with open(prob_path, "w", encoding="utf-8-sig", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["custom_id", "problem"])
            w.writerows(probs)
        info.update({"collected": datetime.now().isoformat(timespec="seconds"), "ok": n_ok, "problems": len(probs)})
        save_state(st)
        print(f"  records {n_ok:,}, problems {len(probs):,} → {prob_path.name}")


def cmd_resync(args) -> None:
    """problems CSV에 있는 행만 일반 호출(stage2.call_one과 같은 설정)로 다시 받는다."""
    from concurrent.futures import ThreadPoolExecutor
    man = load_manifest()
    cl = client()
    todo = []
    for p in sorted(RECD.glob("part_*_problems.csv")):
        todo += [r["custom_id"] for r in csv.DictReader(open(p, encoding="utf-8-sig"))]
    done = set()
    resync_path = RECD / "resync.jsonl"
    if resync_path.exists():
        done = {json.loads(x)["custom_id"] for x in open(resync_path, encoding="utf-8")}
    todo = [c for c in todo if c not in done]
    print(f"[resync] {len(todo)} rows")
    if args.dry_run or not todo:
        return
    _, sel_pats, group_info = setup_patterns()
    meta, guests = read_meta(), guest_names()

    def one(cid: str):
        m = man[cid]
        pairs = video_pairs(m["video_id"], m["source"], meta[(m["source"], m["video_id"])], guests, sel_pats, group_info)
        cand, snip = next((c, s) for c, s in pairs if c["custom_id"] == cid)
        for attempt in range(3):
            resp = cl.chat.completions.create(**request_body(cand, snip))
            ch = resp.choices[0]
            usage = resp.usage.model_dump()
            usd = costlog.log(usage, script="batch_full.py/resync", prompt_version="stage2_medium",
                              run=s2.RUN_NAME, model=MODEL, video_id=m["video_id"], stage=cid)
            if ch.finish_reason == "length":  # temperature 0이라 다시 불러도 또 잘린다 → 포기
                return None, "finish_reason length"
            if ch.logprobs and ch.logprobs.content:
                raw = ch.message.content or ""
                parsed = json.loads(raw)
                metrics = s2.extract_logprob_metrics(raw, parsed, ch.logprobs.content)
                return make_record(cand, parsed, metrics, usage, usd, "sync"), None
            time.sleep(2 * (attempt + 1))
        return None, "no logprobs after 3 tries"

    def safe(cid: str):
        try:
            return (cid, *one(cid))
        except Exception as e:  # noqa: BLE001 — 한 행 실패로 전체를 멈추지 않는다
            return cid, None, f"error {e!r}"[:200]

    n_ok, fails = 0, []
    with open(resync_path, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=8) as ex:
        for cid, r, why in ex.map(safe, todo):
            if r:
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                fo.flush()
                n_ok += 1
            else:
                fails.append((cid, why))
    print(f"[resync] ok {n_ok}, failed {len(fails)}")
    for cid, why in fails:
        print(f"  {cid}: {why}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    sub.add_parser("verify-gold")
    sub.add_parser("check")
    p = sub.add_parser("submit")
    p.add_argument("--part", type=int, required=True)
    p.add_argument("--force", action="store_true")
    sub.add_parser("status")
    sub.add_parser("collect")
    p = sub.add_parser("resync")
    p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    {"build": cmd_build, "verify-gold": cmd_verify_gold, "check": cmd_check, "submit": cmd_submit,
     "status": cmd_status, "collect": cmd_collect, "resync": cmd_resync}[args.cmd](args)


if __name__ == "__main__":
    main()
