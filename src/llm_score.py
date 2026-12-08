"""§5.2 J14 순서 채점. 사용: kl.py llm_score r1 | r2 [문장 수 제한]"""
import json
import random
import sys
import time

from .common import (LLM_RAW, RESULTS, chat_cached, load_config, load_doc, log, log_timing,
                     original_text, parse_json, pattern_of, read_csv, write_csv)
from .orders import candidates

LABELS = "가나다라마바사아"
SYSTEM = "당신은 한국어 업무 문서의 문장 품질을 평가하는 검토자입니다."
TEMPLATE = """아래 [원문]과 같은 내용을 어순만 바꾼 [후보] 문장들이 있습니다(원문도 후보에 섞여 있을 수 있습니다).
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
JSON만 출력하십시오.
{{"candidates":[{{"label":"가","naturalness":5,"meaning":5,"role_changed":false,"noticeable":false}}]}}"""


def _parse(text):
    """최상위가 후보 목록만인 응답도 인정한다(2026-12-08 B01에서 발견, 점수 기준과 무관한 형식 처리)."""
    d = parse_json(text, expect=None)
    if isinstance(d, list):
        d = {"candidates": d}
    if not isinstance(d, dict):
        raise ValueError("JSON 형식 아님")
    return d


def _valid(c):
    try:
        return (int(c["naturalness"]) in range(1, 6) and int(c["meaning"]) in range(1, 6)
                and isinstance(c["role_changed"], bool) and isinstance(c["noticeable"], bool))
    except (KeyError, TypeError, ValueError):
        return False


def score_sentence(sent, run, seed, thr):
    cands = candidates(sent)
    rng = random.Random(f"{seed}-{run}-{sent['id']}")
    shown = cands[:]
    rng.shuffle(shown)
    labels = {LABELS[i]: c for i, c in enumerate(shown)}
    user = TEMPLATE.format(original=original_text(sent),
                           cands="\n".join(f"{lab}) {c['text']}" for lab, c in labels.items()))
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    t0 = time.time()
    text, meta = chat_cached("J14", msgs, 800, tag=f"score_{run}_{sent['id']}")
    parsed, retried, err = None, False, ""
    try:
        parsed = _parse(text)
    except ValueError as e:
        err = str(e)
    if not parsed or not isinstance(parsed.get("candidates"), list):
        retried = True
        msgs2 = msgs + [{"role": "assistant", "content": text},
                        {"role": "user", "content": "JSON만 다시 출력하십시오."}]
        text2, _ = chat_cached("J14", msgs2, 800, tag=f"score_{run}_{sent['id']}_retry")
        try:
            parsed = _parse(text2)
            text = text + "\n---retry---\n" + text2
        except ValueError as e:
            err = str(e)
            parsed = None
    by_label = {}
    if parsed and isinstance(parsed.get("candidates"), list):
        for c in parsed["candidates"]:
            if isinstance(c, dict) and c.get("label") in labels and _valid(c):
                by_label[c["label"]] = c
    rows = []
    for lab, c in labels.items():
        s = by_label.get(lab)
        row = {"run": run, "sentence_id": sent["id"], "pattern": c["pattern"], "order": c["order"],
               "label": lab, "is_original": c["is_original"], "in_K2": c["in_K2"], "in_K4": c["in_K4"],
               "text": c["text"]}
        if s:
            nat, mea, rc, nt = int(s["naturalness"]), int(s["meaning"]), s["role_changed"], s["noticeable"]
            row.update(naturalness=nat, meaning=mea, role_changed=rc, noticeable=nt, parse_error=False,
                       approved=(nat >= thr["min_naturalness"] and mea >= thr["min_meaning"]
                                 and not (thr["forbid_role_changed"] and rc)))
        else:
            row.update(naturalness="", meaning="", role_changed="", noticeable="", parse_error=True,
                       approved=False)
        rows.append(row)
    (LLM_RAW / f"score_{run}_{sent['id']}.json").write_text(json.dumps({
        "sentence_id": sent["id"], "run": run, "labels": {k: v["order"] for k, v in labels.items()},
        "prompt": user, "response": text, "parsed": parsed, "retried": retried, "error": err,
        "seconds": meta.get("seconds"), "prompt_tokens": meta.get("prompt_tokens"),
        "output_tokens": meta.get("output_tokens")}, ensure_ascii=False, indent=1), encoding="utf-8")
    return rows, time.time() - t0, meta


def main():
    run = sys.argv[1] if len(sys.argv) > 1 else "r1"
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
    cfg = load_config()
    thr = cfg["llm_order_threshold"]
    doc = load_doc()
    targets = [s for s in doc["sentences"] if pattern_of(s["blocks"]) in ("P3", "P2")]
    if limit:  # r2 시간 부족 시: P3 문장 앞에서부터 limit개
        targets = [s for s in targets if pattern_of(s["blocks"]) == "P3"][:limit]
    path = RESULTS / "llm_scores.csv"
    old = [r for r in read_csv(path) if r["run"] != run] if path.exists() else []
    rows = []
    for i, s in enumerate(targets, 1):
        r, dt, meta = score_sentence(s, run, cfg["seed"], thr)
        rows += r
        cached = "캐시" if meta.get("time") and dt < 0.5 else ""
        log(f"채점 {run} {i}/{len(targets)} {s['id']} {dt:.1f}s {cached} "
            + " ".join(f"{x['order']}:{x['naturalness']}/{x['meaning']}{'✓' if x['approved'] else '✗'}" for x in r))
        if dt >= 0.5:
            log_timing(f"score_{run}", s["id"], dt, f"out_tokens={meta.get('output_tokens')}")
        write_csv(path, old + rows)
    log(f"채점 {run} 완료: {len(targets)}문장, 행 {len(rows)}, 파싱 실패 {sum(1 for x in rows if x['parse_error'])}")


if __name__ == "__main__":
    main()
