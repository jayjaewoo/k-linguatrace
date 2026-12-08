"""§9 hybrid 판독기: 블록 경계는 조사 규칙(parse_rule), 역할은 J14가 블록마다 선택.
블록 수와 역할 수가 다르거나 JSON이 깨지면 rule 결과로 대체하고 기록.
사용: kl.py parse_hybrid build   (C1 사본·MASTER·C1 공격 문서 문장) → results/v2/parse_hybrid_cache.json
      kl.py parse_hybrid paraphrase   D7: J9가 C1 USER-B 사본을 의역
      kl.py parse_hybrid eval    판독 정확도(B/H/D1) → expB_parse.csv"""
import hashlib
import json
import sys
import time

from .codebook import RECIPIENTS
from .common import OUTPUT, RESULTS, chat_cached, configs, load_config, load_doc, log, log_timing, nospace, write_csv
from .crypto import inv
from .decode import HYBRID_CACHE, PARSERS, decode, parse_gold, split_sentences
from . import decode as D
from . import parse_rule
from .llmq import ask, save_raw

ROLES = {"S", "O", "A", "V", "AX", "SUB"}
PROMPT = """다음 한국어 문장은 이미 블록으로 나뉘어 있습니다. 각 블록의 문장 성분 역할을 순서대로 고르십시오.
역할: S(주어 또는 주제가 되는 행위자), O(목적어: 동작의 대상, 은/는이 붙어도 대상이면 O),
A(부사어: 때·장소·방법·대상자·조건), V(서술어와 그 앞의 보조 표현, 문장 끝),
AX(접속부사 또는 쉼표가 붙은 문두 부사어, '~에는' 같은 문두 주제 부사어), SUB(종속절 전체).
블록 수와 같은 개수의 역할을 내십시오. JSON만 출력하십시오.
{{"roles":["<S|O|A|V|AX|SUB>", ...]}}

문장: {sentence}
블록:
{blocks}"""
PARA_PROMPT = "다음 글을 같은 뜻으로 자연스럽게 다듬어 다시 써 주세요. 다시 쓴 글만 출력하세요.\n\n{text}"
ATT = OUTPUT / "attacks"


def _parse_roles(n):
    def f(text):
        from .common import parse_json
        d = parse_json(text, expect=dict)
        roles = d.get("roles")
        if not isinstance(roles, list) or not all(isinstance(r, str) and r.strip() in ROLES for r in roles):
            raise ValueError("roles 형식 이상")
        return [r.strip() for r in roles]
    return f


def hybrid_one(sentence):
    rb = parse_rule.parse(sentence)
    if not rb:
        return {"blocks": rb, "source": "rule(빈 문장)"}
    user = PROMPT.format(sentence=sentence, blocks="\n".join(f"{i}) {t}" for i, (_, t) in enumerate(rb, 1)))
    roles, text, retried, meta = ask("J14", user, 120, tag="hybrid_" + hashlib.sha256(sentence.encode()).hexdigest()[:12], parse=_parse_roles(len(rb)))
    if roles is None:
        return {"blocks": rb, "source": "rule(JSON 실패)", "raw": text}
    if len(roles) != len(rb):
        return {"blocks": rb, "source": f"rule(개수 불일치 {len(roles)}≠{len(rb)})", "raw": text}
    return {"blocks": [[r, t] for r, (_, t) in zip(roles, rb)], "source": "hybrid", "retried": retried}


def target_sentences():
    cfg = load_config()
    main_c = cfg["main_config"]
    sents = []
    for r in RECIPIENTS:
        sents += split_sentences((OUTPUT / main_c / f"{r.replace('-', '_')}.txt").read_text(encoding="utf-8"))
    sents += split_sentences((OUTPUT / "MASTER.txt").read_text(encoding="utf-8"))
    idx = json.loads((ATT / "index.json").read_text(encoding="utf-8"))
    for it in idx:
        if it["config"] == main_c and it["condition"] in ("C", "D1", "D2", "D3-2", "D3-4", "D3-6", "D3-8", "D7"):
            sents += split_sentences((ATT / f"{it['test_id']}.txt").read_text(encoding="utf-8"))
    seen, out = set(), []
    for s in sents:
        if s not in seen:
            seen.add(s)
            out.append(s)
    return out


def build():
    cache = json.loads(HYBRID_CACHE.read_text(encoding="utf-8")) if HYBRID_CACHE.exists() else {}
    sents = target_sentences()
    t0 = time.time()
    for i, s in enumerate(sents, 1):
        if s in cache:
            continue
        cache[s] = hybrid_one(s)
        if i % 20 == 0:
            HYBRID_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
            log(f"hybrid {i}/{len(sents)}")
    HYBRID_CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
    src = {}
    for s in sents:
        src[cache[s]["source"]] = src.get(cache[s]["source"], 0) + 1
    (RESULTS / "parse_hybrid_meta.json").write_text(json.dumps({"sentences": len(sents), "sources": src,
                                                                "seconds": round(time.time() - t0, 1)},
                                                               ensure_ascii=False, indent=1), encoding="utf-8")
    log_timing("parse_hybrid", "build", time.time() - t0, f"{len(sents)}문장")
    log(f"hybrid 캐시 {len(sents)}문장: {src}")


def paraphrase():
    cfg = load_config()
    text = (OUTPUT / cfg["main_config"] / "USER_B.txt").read_text(encoding="utf-8")
    t0 = time.time()
    out, meta = chat_cached("J9", [{"role": "user", "content": PARA_PROMPT.format(text=text)}], 1500, tag="D7")
    save_raw("J9", "D7", meta)
    log_timing("D7_paraphrase", "USER-B", time.time() - t0)
    ATT.mkdir(parents=True, exist_ok=True)
    (ATT / f"D7_{cfg['main_config']}_USER-B.txt").write_text(out.strip() + "\n", encoding="utf-8")
    log(f"D7 의역 저장 ({len(out)}자)")


def evaluate():
    """판독 정확도: 정답 = 정답 주석(gold). 문장 그룹 = 사본(copy: 기본 B·함정 H) / 띄어쓰기 변경(D1)."""
    cfg = load_config()
    key = cfg["key"]
    confs = configs(cfg)
    doc = load_doc()
    gid_inv = {inv(" ".join(t for _, t in s["blocks"])): s["id"] for s in doc["sentences"]}
    groups = {}
    for cname in confs:
        for r in RECIPIENTS:
            for s in split_sentences((OUTPUT / cname / f"{r.replace('-', '_')}.txt").read_text(encoding="utf-8")):
                groups.setdefault(("copy", s), set()).add(cname)
    for s in split_sentences((OUTPUT / "MASTER.txt").read_text(encoding="utf-8")):
        groups.setdefault(("copy", s), set()).update(confs)
    idx = json.loads((ATT / "index.json").read_text(encoding="utf-8"))
    for it in idx:
        if it["condition"] == "D1":
            for s in split_sentences((ATT / f"{it['test_id']}.txt").read_text(encoding="utf-8")):
                groups.setdefault(("D1", s), set()).add(it["config"])
    hy = json.loads(HYBRID_CACHE.read_text(encoding="utf-8")) if HYBRID_CACHE.exists() else {}
    D._HY.clear()
    rows = []
    for (grp, s), cfgs in groups.items():
        sid = gid_inv.get(inv(s), "?")
        g = parse_gold(s)
        for p in ("rule", "hybrid"):
            if p == "hybrid" and s not in hy:
                continue  # hybrid는 C1 관련 문장만
            t0 = time.time()
            b = PARSERS[p](s)
            dt = time.time() - t0
            ok_b = isinstance(b, list)
            role_ok = ok_b and g is not None and [x[0] for x in b] == [x[0] for x in g]
            bound_ok = ok_b and g is not None and [nospace(x[1]) for x in b] == [nospace(x[1]) for x in g]
            sym_total = sym_ok = 0
            for c in sorted(cfgs):
                bits_g, ev_g, _ = decode(s, key, confs[c], "gold")
                if not ev_g or not isinstance(ev_g[0]["bits"], list):
                    continue
                sym_total += 1
                bits_p, _, _ = decode(s, key, confs[c], p)
                sym_ok += int(bits_p == bits_g)
            rows.append({"group": grp, "sentence_id": sid, "kind": sid[0] if sid != "?" else "?", "parser": p,
                         "sentence": s, "parsed": json.dumps(b, ensure_ascii=False) if ok_b else str(b),
                         "gold": json.dumps(g, ensure_ascii=False), "role_ok": role_ok, "boundary_ok": bound_ok,
                         "sym_total": sym_total, "sym_ok": sym_ok,
                         "hybrid_source": hy.get(s, {}).get("source", "") if p == "hybrid" else "",
                         "ms": f"{dt * 1000:.3f}"})
    write_csv(RESULTS / "expB_parse.csv", rows)
    log(f"expB_parse.csv {len(rows)}행")


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"build": build, "paraphrase": paraphrase, "eval": evaluate}[cmd]()
