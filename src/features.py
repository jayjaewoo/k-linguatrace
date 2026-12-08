"""§6 특징 계산. 사용:
  kl.py features fam Q|K|G     계열 LLM 특징(반복 채점 seed 1–3 + 원문 쌍 비교 2순서) → results/v2/feat_<f>.csv
  kl.py features rr            리랭커 → feat_rr.csv
  kl.py features rule          규칙 특징 → feat_rule.csv
  kl.py features merge         변형 200개로 합침 → features.csv (결측 표시 {f}_missing; 채우기는 filter_ml에서 학습 평균으로)
대상: 학습 변형 112 + 시험 변형 88 (원문은 비교 기준·채점 후보에만 쓴다)."""
import hashlib
import json
import random
import statistics
import sys
import time

from .common import (LLM_CACHE, LLM_RAW, MODEL_DIRS, OFFLINE, RESULTS, load_doc, load_train, log, log_timing,
                     nospace, order_of, original_text, pattern_of, read_csv, write_csv)
from .llmq import FAMILY_MODEL, ask, pair_prompt, parse_pair
from .orders import candidates

LABELS = "가나다라마바사아"
SEEDS = (1, 2, 3)
PREAMBLE = "당신은 한국어 업무 문서의 문장 품질을 평가하는 검토자입니다.\n\n"
# v1 채점 프롬프트 + 출력 예시는 자리표시만(§6.1-1). gemma 호환을 위해 시스템 문장은 user 메시지 앞에 붙임(모든 계열 같게).
TEMPLATE = PREAMBLE + """아래 [원문]과 같은 내용을 어순만 바꾼 [후보] 문장들이 있습니다(원문도 후보에 섞여 있을 수 있습니다).
문장을 새로 쓰거나 고치지 말고 평가만 하십시오.

[원문]
{original}

[후보]
{cands}

각 후보에 대해:
- naturalness: 사내 보안 지침에 실린 문장으로서 자연스러운 정도 (1~5, 5=전혀 어색하지 않음)
- meaning: 원문과 같은 사실을 전달하는 정도 (1~5)
- role_changed: 주어·목적어 해석이 바뀌었거나 바뀌어 읽힐 수 있으면 true
- noticeable: 원문 대신 이 문장이 문서에 있으면 독자가 "누가 어순을 일부러 바꿨다"고 느낄 것 같으면 true
판단이 불확실하면 낮은 점수를 주십시오.
모든 후보를 빠짐없이 평가하고 JSON만 출력하십시오.
{{"candidates":[{{"label":"<라벨>","naturalness":<1-5>,"meaning":<1-5>,"role_changed":<true|false>,"noticeable":<true|false>}}]}}"""

FAM_COLS = ["nat_mean", "nat_sd", "meaning_mean", "notice_rate", "role_any", "pair", "pair_cons"]
RULE_COLS = ["obj_before_subj", "subj_last", "adv_first", "kendall", "moved_len", "topic_obj", "has_prefix",
             "orig_is_canonical", "n_blocks"]
KEY = ("set", "sentence_id", "pattern", "order")


def all_sentences():
    return load_train()["sentences"] + load_doc()["sentences"]


def target_sentences():
    return [s for s in all_sentences() if pattern_of(s["blocks"]) in ("P3", "P2")]


def _parse_scores(text):
    from .common import parse_json
    d = parse_json(text, expect=None)
    if isinstance(d, list):
        d = {"candidates": d}
    if not isinstance(d, dict) or not isinstance(d.get("candidates"), list):
        raise ValueError("candidates 목록 없음")
    return d


def _valid(c):
    try:
        return (isinstance(c, dict) and int(c["naturalness"]) in range(1, 6) and int(c["meaning"]) in range(1, 6)
                and isinstance(c["role_changed"], bool) and isinstance(c["noticeable"], bool))
    except (KeyError, TypeError, ValueError):
        return False


def score_once(model, sent, seed):
    """한 문장의 모든 순서 후보를 섞은 라벨로 한 번에 채점. 섞는 순서는 계열과 무관(seed·문장으로만 정함)."""
    cands = candidates(sent)
    shown = cands[:]
    random.Random(f"score-{seed}-{sent['id']}").shuffle(shown)
    labels = {LABELS[i]: c for i, c in enumerate(shown)}
    user = TEMPLATE.format(original=original_text(sent),
                           cands="\n".join(f"{lab}) {c['text']}" for lab, c in labels.items()))
    parsed, text, retried, meta = ask(model, user, 800, tag=f"score_s{seed}_{sent['id']}", parse=_parse_scores)
    by = {}
    if parsed:
        for c in parsed["candidates"]:
            lab = str(c.get("label", "")).strip().strip("<>()[] ").rstrip(")").strip() if isinstance(c, dict) else ""
            if _valid(c) and lab in labels and lab not in by:  # '가)'·'<가>' 형식도 인정 (design_notes 17)
                by[lab] = c
    out = {}
    for lab, c in labels.items():
        s = by.get(lab)
        out[c["order"]] = None if s is None else {"nat": int(s["naturalness"]), "mea": int(s["meaning"]),
                                                  "rc": bool(s["role_changed"]), "nt": bool(s["noticeable"])}
    return out, retried, parsed is None


def pair_once(model, sent, cand_text, order, first):
    orig = original_text(sent)
    a, b = (orig, cand_text) if first == "orig" else (cand_text, orig)
    ans, text, retried, meta = ask(model, pair_prompt(a, b), 60, tag=f"pair_{sent['id']}_{order}_{first}",
                                   parse=parse_pair)
    if ans is None:
        return None, retried
    if ans == "같음":
        return 0.5, retried
    cand_label = "나" if first == "orig" else "가"
    return (1.0 if ans == cand_label else 0.0), retried


def family(f):
    model = FAMILY_MODEL[f]
    t_all = time.time()
    log(f"[{f}] 특징 계산 시작: 모델 {model} ({MODEL_DIRS[model].name})")
    sents = target_sentences()
    scores = {}  # (sid, order) -> [per seed dict|None]
    n_retry = n_fail = 0
    for seed in SEEDS:
        for i, s in enumerate(sents, 1):
            t0 = time.time()
            out, retried, failed = score_once(model, s, seed)
            n_retry += retried
            n_fail += failed
            for o, v in out.items():
                scores.setdefault((s["id"], o), [None] * len(SEEDS))[seed - 1] = v
            dt = time.time() - t0
            if dt > 0.5:
                log_timing(f"score_{f}_s{seed}", s["id"], dt)
            log(f"[{f}] 채점 s{seed} {i}/{len(sents)} {s['id']} {dt:.1f}s "
                + " ".join(f"{o}:{'-' if v is None else v['nat']}" for o, v in out.items()))
    log(f"[{f}] 반복 채점 끝: 재요청 {n_retry}, 실패 {n_fail} / {len(sents) * len(SEEDS)}")
    rows = []
    p_retry = p_fail = 0
    for i, s in enumerate(sents, 1):
        t0 = time.time()
        for c in candidates(s):
            if c["is_original"]:
                continue
            p = []
            for first in ("orig", "cand"):
                v, retried = pair_once(model, s, c["text"], c["order"], first)
                p_retry += retried
                p_fail += v is None
                p.append(v)
            runs = scores.get((s["id"], c["order"]), [None] * len(SEEDS))
            ok = [r for r in runs if r]
            row = {k: c[k] for k in KEY}
            if ok:
                nats = [r["nat"] for r in ok]
                row.update({f"{f}_nat_mean": round(statistics.mean(nats), 4),
                            f"{f}_nat_sd": round(statistics.pstdev(nats), 4),
                            f"{f}_meaning_mean": round(statistics.mean(r["mea"] for r in ok), 4),
                            f"{f}_notice_rate": round(sum(r["nt"] for r in ok) / len(ok), 4),
                            f"{f}_role_any": int(any(r["rc"] for r in ok))})
            else:
                row.update({f"{f}_{k}": "" for k in FAM_COLS[:5]})
            pv = [x for x in p if x is not None]
            row[f"{f}_pair"] = round(sum(pv) / len(pv), 4) if pv else ""
            row[f"{f}_pair_cons"] = (int(abs(p[0] - p[1]) < 1) if len(pv) == 2 else "")
            row[f"{f}_score_runs_ok"] = len(ok)
            row[f"{f}_pair_ok"] = len(pv)
            for j, r in enumerate(runs, 1):  # 손 규칙 F1·F2용 회차별 값
                row[f"{f}_nat_s{j}"] = r["nat"] if r else ""
                row[f"{f}_mea_s{j}"] = r["mea"] if r else ""
                row[f"{f}_rc_s{j}"] = int(r["rc"]) if r else ""
                row[f"{f}_nt_s{j}"] = int(r["nt"]) if r else ""
            row[f"{f}_pair_raw"] = "/".join("-" if x is None else str(x) for x in p)
            rows.append(row)
        dt = time.time() - t0
        if dt > 0.5:
            log_timing(f"pair_{f}", s["id"], dt)
        log(f"[{f}] 쌍 비교 {i}/{len(sents)} {s['id']} {dt:.1f}s")
    write_csv(RESULTS / f"feat_{f}.csv", rows)
    meta = {"family": f, "model": model, "model_dir": MODEL_DIRS[model].name, "variants": len(rows),
            "score_calls": len(sents) * len(SEEDS), "score_retry": n_retry, "score_fail": n_fail,
            "pair_calls": len(rows) * 2, "pair_retry": p_retry, "pair_fail": p_fail,
            "variants_missing_scores": sum(1 for r in rows if r[f"{f}_score_runs_ok"] == 0),
            "variants_missing_pair": sum(1 for r in rows if r[f"{f}_pair_ok"] == 0),
            "seconds": round(time.time() - t_all, 1)}
    (RESULTS / f"feat_{f}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log_timing(f"features_{f}", "all", time.time() - t_all)
    log(f"[{f}] 저장: feat_{f}.csv {len(rows)}행, {meta}")


# ---- 리랭커 (§6.2, '소설 분석 노트' concept.py 방식 그대로) ----
RR_INSTRUCT = "Judge whether the document is a natural Korean sentence that conveys exactly the same meaning as the query."
_RR_PREFIX = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
              'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
_RR_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def rerank_cached(rr_holder, query, docs):
    key = hashlib.sha256(json.dumps(["RR", MODEL_DIRS["RR"].name, query, docs], ensure_ascii=False).encode()).hexdigest()[:24]
    path = LLM_CACHE / f"rr_{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["scores"]
    if OFFLINE:
        raise RuntimeError("오프라인 모드: 리랭커 캐시 없음")
    if not rr_holder:
        import openvino_genai as g
        c = g.TextRerankPipeline.Config()
        c.top_n = 1000
        c.max_length = 512
        cache_dir = LLM_CACHE.parent / "ov_cache"
        cache_dir.mkdir(exist_ok=True)
        for dev in ("GPU", "CPU"):
            try:
                rr_holder.append(g.TextRerankPipeline(str(MODEL_DIRS["RR"]), dev, c, CACHE_DIR=str(cache_dir)))
                rr_holder.append(dev)
                break
            except Exception as e:  # GPU 실패 시 CPU
                log(f"리랭커 {dev} 실패: {e}")
        if not rr_holder:
            raise RuntimeError("리랭커 로딩 실패")
    t0 = time.time()
    res = rr_holder[0].rerank(query, docs)
    scores = [0.0] * len(docs)
    for i, s in res:
        scores[i] = float(s)
    path.write_text(json.dumps({"model": MODEL_DIRS["RR"].name, "device": rr_holder[1], "query": query, "docs": docs,
                                "scores": scores, "seconds": round(time.time() - t0, 3)}, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    return scores


def rerank():
    t0 = time.time()
    holder, rows = [], []
    for s in target_sentences():
        cands = candidates(s)
        query = f"{_RR_PREFIX}<Instruct>: {RR_INSTRUCT}\n<Query>: {original_text(s)}\n"
        docs = [f"<Document>: {c['text']}{_RR_SUFFIX}" for c in cands]
        sc = rerank_cached(holder, query, docs)
        orig_score = next(x for x, c in zip(sc, cands) if c["is_original"])
        for x, c in zip(sc, cands):
            if not c["is_original"]:
                rows.append({**{k: c[k] for k in KEY}, "rerank": round(x, 6), "rerank_orig": round(orig_score, 6)})
        log(f"리랭커 {s['id']}: " + " ".join(f"{c['order']}:{x:.3f}" for x, c in zip(sc, cands)))
    write_csv(RESULTS / "feat_rr.csv", rows)
    (LLM_RAW / "RR").mkdir(parents=True, exist_ok=True)
    log_timing("features_rr", "all", time.time() - t0, holder[1] if len(holder) > 1 else "cache")
    log(f"feat_rr.csv {len(rows)}행")


# ---- 규칙 특징 (§6.3) ----
def _kendall(a, b):
    pos = {c: i for i, c in enumerate(b)}
    seq = [pos[c] for c in a]
    return sum(1 for i in range(len(seq)) for j in range(i + 1, len(seq)) if seq[i] > seq[j])


def rule_row(sent, c):
    blocks = sent["blocks"]
    orig = order_of(blocks)
    o = c["order"]
    text_of = {r: t for r, t in blocks}
    roles = [r for r, _ in blocks]
    obj_text = nospace(text_of.get("O", "")).rstrip(".")
    moved = sum(len(nospace(text_of[r])) for i, r in enumerate(o) if orig[i] != r)
    return {**{k: c[k] for k in KEY},
            "obj_before_subj": int("O" in o and "S" in o and o.index("O") < o.index("S")),
            "subj_last": int("S" in o and o[-1] == "S"),
            "adv_first": int("A" in o and o[0] == "A"),
            "kendall": _kendall(o, orig),
            "moved_len": moved,
            "topic_obj": int(obj_text.endswith(("은", "는"))),
            "has_prefix": int(any(r in ("AX", "SUB") for r in roles)),
            "orig_is_canonical": int(_kendall(orig, "".join(ch for ch in "SAO" if ch in orig)) == 0),
            "n_blocks": len(blocks)}


def rule():
    rows = [rule_row(s, c) for s in target_sentences() for c in candidates(s) if not c["is_original"]]
    write_csv(RESULTS / "feat_rule.csv", rows)
    log(f"feat_rule.csv {len(rows)}행")


def merge():
    base = {}
    for r in read_csv(RESULTS / "feat_rule.csv"):
        base[(r["sentence_id"], r["order"])] = dict(r)
    fams = []
    for f in ("Q", "K", "G"):
        p = RESULTS / f"feat_{f}.csv"
        if not p.exists():
            log(f"merge: {f} 계열 없음 → 빠짐")
            continue
        fams.append(f)
        for r in read_csv(p):
            b = base[(r["sentence_id"], r["order"])]
            for k in FAM_COLS:
                b[f"{f}_{k}"] = r[f"{f}_{k}"]
            for k in r:
                if k.startswith(f"{f}_") and k.split("_", 1)[1] not in FAM_COLS:
                    b[k] = r[k]
            b[f"{f}_missing"] = int(any(r[f"{f}_{k}"] == "" for k in FAM_COLS))
    rr = RESULTS / "feat_rr.csv"
    has_rr = rr.exists()
    if has_rr:
        for r in read_csv(rr):
            base[(r["sentence_id"], r["order"])]["rerank"] = r["rerank"]
    rows = list(base.values())
    write_csv(RESULTS / "features.csv", rows)
    (RESULTS / "features_meta.json").write_text(json.dumps({"families": fams, "rerank": has_rr, "rows": len(rows),
                                                            "missing": {f: sum(int(r[f"{f}_missing"]) for r in rows) for f in fams}},
                                                           ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"features.csv {len(rows)}행, 계열 {fams}, 리랭커 {has_rr}")


def main():
    cmd = sys.argv[1]
    if cmd == "fam":
        for f in sys.argv[2:]:
            family(f)
            from .common import unload
            unload(FAMILY_MODEL[f])
    elif cmd == "rr":
        rerank()
    elif cmd == "rule":
        rule()
    elif cmd == "merge":
        merge()


if __name__ == "__main__":
    main()
