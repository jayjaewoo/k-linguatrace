"""§7.2 J9 판독기 + D7 의역 + 판독 정확도(§7.4).
사용: kl.py parse_llm paraphrase | parse | eval"""
import json
import sys
import time

from .codebook import RECIPIENTS
from .common import (OUTPUT, RESULTS, chat_cached, load_config, load_doc, log, log_timing, nospace,
                     parse_json, write_csv)
from .decode import LLM_PARSE_CACHE, decode, parse_gold, split_sentences, PARSERS
from . import decode as D

ROLES = {"S", "O", "A", "V", "AX", "SUB"}
PROMPT = """한국어 문장을 문장 성분 블록으로 나누고 각 블록의 역할을 표시하십시오.
역할: S(주어 또는 주제가 되는 행위자), O(목적어: 동작의 대상, 은/는이 붙어도 대상이면 O),
A(부사어: 때·장소·방법·대상자·조건), V(서술어와 그 앞의 보조 표현, 문장 끝),
AX(접속부사 또는 쉼표가 붙은 문두 부사어, '~에는' 같은 문두 주제 부사어), SUB(종속절 전체).
관형어(예: "어제 퇴사한 직원의")는 뒤의 명사와 한 블록입니다.
블록을 공백으로 이으면 원래 문장과 정확히 같아야 합니다. 글자를 바꾸지 마십시오.
JSON만 출력하십시오.
{{"sentences":[{{"n":1,"blocks":[["S","..."],["A","..."],["O","..."],["V","..."]]}}]}}

{items}"""
PARA_PROMPT = "다음 글을 같은 뜻으로 자연스럽게 다듬어 다시 써 주세요. 다시 쓴 글만 출력하세요.\n\n{text}"
BATCH = 6
ATT = OUTPUT / "attacks"


def cache_path(model="J9"):
    return LLM_PARSE_CACHE if model == "J9" else RESULTS / f"parse_llm_cache_{model}.json"


def load_cache(model="J9"):
    p = cache_path(model)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_cache(c, model="J9"):
    cache_path(model).write_text(json.dumps(c, ensure_ascii=False, indent=0), encoding="utf-8")


def _valid(sent, blocks):
    if not isinstance(blocks, list) or not blocks:
        return False
    try:
        if any(len(b) != 2 or b[0] not in ROLES or not isinstance(b[1], str) for b in blocks):
            return False
    except TypeError:
        return False
    return nospace("".join(b[1] for b in blocks)) == nospace(sent)


def _call(sents, tag):
    items = "\n".join(f"{i}) {s}" for i, s in enumerate(sents, 1))
    msgs = [{"role": "user", "content": PROMPT.format(items=items)}]
    text, meta = chat_cached("J9", msgs, 300 * len(sents) + 200, tag=tag)
    out = {}
    try:
        d = parse_json(text, expect=None)
        if isinstance(d, list):
            d = {"sentences": d}
        for e in d.get("sentences", []):
            n = int(e.get("n", 0))
            if 1 <= n <= len(sents):
                out[n] = [list(b) for b in e.get("blocks", []) if isinstance(b, (list, tuple))]
    except (ValueError, AttributeError, TypeError):
        pass
    return out, meta


def parse_all_v1(sentences):
    cache = load_cache()
    todo = [s for s in dict.fromkeys(sentences) if s not in cache]
    log(f"LLM 판독: 전체 {len(set(sentences))}문장, 새로 {len(todo)}문장")
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        t0 = time.time()
        out, meta = _call(chunk, f"parse_batch_{i}")
        for n, s in enumerate(chunk, 1):
            b = out.get(n)
            if not _valid(s, b):
                o1, _ = _call([s], "parse_retry")
                b = o1.get(1)
                if not _valid(s, b):
                    b = None
            cache[s] = b
        dt = time.time() - t0
        log_timing("parse_llm_batch", f"{len(chunk)}문장", dt, f"문장당 {dt / len(chunk):.2f}s")
        save_cache(cache)
        log(f"LLM 판독 {min(i + BATCH, len(todo))}/{len(todo)} ({dt:.1f}s)")
    return cache


# ---- v2: 어절마다 역할만 붙인다 (원문 글자를 모델이 다시 쓰지 않음) ----
PROMPT_V2 = """다음 한국어 문장의 어절(띄어쓰기 단위)마다 문장 성분 역할을 하나씩 붙이십시오.
역할: S(주어 또는 주제가 되는 행위자), O(목적어: 동작의 대상, 은/는이 붙어도 대상이면 O),
A(부사어: 때·장소·방법·대상자·조건), V(서술어와 그 앞의 보조 표현, 문장 끝),
AX(접속부사 또는 쉼표가 붙은 문두 부사어, '~에는' 같은 문두 주제 부사어), SUB(종속절 전체).
관형어(예: "어제 퇴사한 직원의")는 뒤의 명사와 같은 역할입니다. 한 성분이 여러 어절이면 모두 같은 역할을 붙이십시오.
어절 수와 역할 수가 같아야 합니다. JSON만 출력하십시오.
{{"roles":["S","A","A","O","V"]}}

문장: {sent}
어절: {toks}"""


def _call_v2(sent, tag, model="J9"):
    toks = sent.split()
    content = PROMPT_V2.format(sent=sent, toks=" ".join(f"{i}){t}" for i, t in enumerate(toks, 1)))
    if model == "J14":
        content += "\n/no_think"  # Qwen3-14B가 일부 호출에서 생각 모드로 들어가 출력 한도에 잘림(03:29 발견)
    msgs = [{"role": "user", "content": content}]
    text, meta = chat_cached(model, msgs, 120, tag=tag)
    try:
        d = parse_json(text, expect=None)
        roles = d.get("roles") if isinstance(d, dict) else d
        roles = [str(r).strip().upper() for r in roles]
    except (ValueError, AttributeError, TypeError):
        return None, meta
    if len(roles) != len(toks) or any(r not in ROLES for r in roles):
        return None, meta
    blocks = []
    for r, t in zip(roles, toks):
        if blocks and blocks[-1][0] == r:
            blocks[-1][1] += " " + t
        else:
            blocks.append([r, t])
    return blocks, meta


def parse_all(sentences, model="J9"):
    cache = load_cache(model)
    todo = [s for s in dict.fromkeys(sentences) if s not in cache]
    log(f"LLM 판독(v2 어절 태깅, {model}): 전체 {len(set(sentences))}문장, 새로 {len(todo)}문장")
    for n, s in enumerate(todo, 1):
        t0 = time.time()
        b, meta = _call_v2(s, "parse_v2", model)
        if b is None:
            b, meta = _call_v2(s + " ", "parse_v2_retry", model)  # 재요청 1회 (캐시 키를 달리하려고 공백 추가, 내용 동일)
        cache[s] = b
        dt = time.time() - t0
        log_timing(f"parse_llm_v2_{model}", "1문장", dt, "실패" if b is None else "")
        if n % 12 == 0 or n == len(todo):
            save_cache(cache, model)
            log(f"LLM 판독 v2 {model} {n}/{len(todo)} ({dt:.1f}s/문장)")
    save_cache(cache, model)
    return cache


def v1_summary():
    """v1(설계서 방식: 블록 글자를 다시 쓰게 함, 6문장 묶음) 부분 실행 결과 요약."""
    path = RESULTS / "parse_llm_cache_v1_partial.json"
    if not path.exists():
        return None
    c = json.loads(path.read_text(encoding="utf-8"))
    import glob
    import re as _re
    calls = []
    for f in glob.glob(str(RESULTS / "llm_cache" / "*.json")):
        j = json.loads(open(f, encoding="utf-8").read())
        if j.get("tag", "").startswith("parse_batch") or j.get("tag") == "parse_retry":
            calls.append(j)
    relaxed_ok = 0
    for j in calls:
        if not j["tag"].startswith("parse_batch"):
            continue
    return {"sentences": len(c), "passed": sum(1 for v in c.values() if v), "calls": len(calls),
            "batch_calls": sum(1 for j in calls if j["tag"].startswith("parse_batch")),
            "seconds": sum(j["seconds"] for j in calls)}

def paraphrase():
    cfg = load_config()
    src = OUTPUT / cfg["main_config"] / "USER_B.txt"
    text = src.read_text(encoding="utf-8")
    t0 = time.time()
    out, meta = chat_cached("J9", [{"role": "user", "content": PARA_PROMPT.format(text=text)}], 1500, tag="D7")
    log_timing("D7_paraphrase", "USER-B", time.time() - t0)
    (ATT / f"D7_{cfg['main_config']}_USER-B.txt").write_text(out.strip() + "\n", encoding="utf-8")
    log(f"D7 의역 저장 ({len(out)}자)")


def all_attack_sentences():
    idx = json.loads((ATT / "index.json").read_text(encoding="utf-8"))
    sents = []
    for it in idx:
        sents += split_sentences((ATT / f"{it['test_id']}.txt").read_text(encoding="utf-8"))
    return sents


def evaluate():
    """§7.4 판독 정확도. 정답 = 원문 참조 판독(정답 주석)."""
    cfg = load_config()
    key = cfg["key"]
    doc = load_doc()
    gid = {nospace(" ".join(t for _, t in s["blocks"])): s["id"] for s in doc["sentences"]}
    from .crypto import inv
    gid_inv = {inv(" ".join(t for _, t in s["blocks"])): s["id"] for s in doc["sentences"]}
    groups = {}
    for cname in cfg["configs"]:
        for r in RECIPIENTS:
            for s in split_sentences((OUTPUT / cname / f"{r.replace('-', '_')}.txt").read_text(encoding="utf-8")):
                groups.setdefault(("copy", s), set()).add(cname)
    for s in split_sentences((OUTPUT / "MASTER.txt").read_text(encoding="utf-8")):
        groups.setdefault(("copy", s), set()).update(cfg["configs"])
    idx = json.loads((ATT / "index.json").read_text(encoding="utf-8"))
    for it in idx:
        if it["condition"] == "D1":
            for s in split_sentences((ATT / f"{it['test_id']}.txt").read_text(encoding="utf-8")):
                groups.setdefault(("D1", s), set()).add(it["config"])
    D._LLM = {}
    rows = []
    for (grp, s), cfgs in groups.items():
        sid = gid_inv.get(inv(s), "?")
        g = parse_gold(s)
        for p in [x for x in ("rule", "llm", "llm14") if x == "rule" or D.llm_cache("J9" if x == "llm" else "J14")]:
            t0 = time.time()
            b = PARSERS[p](s)
            dt = time.time() - t0
            ok_b = isinstance(b, list)
            role_ok = ok_b and [x[0] for x in b] == [x[0] for x in g]
            bound_ok = ok_b and [nospace(x[1]) for x in b] == [nospace(x[1]) for x in g]
            sym_total = sym_ok = 0
            for c in sorted(cfgs):
                bits_g, ev_g, _ = decode(s, key, cfg["configs"][c], "gold")
                if not ev_g or not isinstance(ev_g[0]["bits"], list):
                    continue  # 이 구성에서 운반 문장이 아님
                sym_total += 1
                bits_p, _, _ = decode(s, key, cfg["configs"][c], p)
                sym_ok += int(bits_p == bits_g)
            rows.append({"group": grp, "sentence_id": sid, "kind": sid[0] if sid != "?" else "?", "parser": p,
                         "sentence": s, "parsed": json.dumps(b, ensure_ascii=False) if ok_b else str(b),
                         "gold": json.dumps(g, ensure_ascii=False), "role_ok": role_ok, "boundary_ok": bound_ok,
                         "sym_total": sym_total, "sym_ok": sym_ok, "rule_ms": f"{dt * 1000:.3f}" if p == "rule" else ""})
    write_csv(RESULTS / "expB_parse.csv", rows)
    log(f"expB_parse.csv {len(rows)}행")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "paraphrase":
        paraphrase()
    elif cmd == "parse":
        parse_all(all_attack_sentences())
    elif cmd == "eval":
        evaluate()
