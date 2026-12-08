"""원문 없는 복원과 대조. 판독기: gold(원문 참조, 상한선) / rule(조사 규칙) / hybrid(규칙 경계 + J14 역할, 캐시).
v2: 판정 규칙 v2(match_v2, direct_v2)를 v1 규칙(match, direct)과 나란히 둔다."""
import json
import re

from .common import RESULTS, load_doc, moving_roles, norm, nospace, pattern_of
from .crypto import (L, alphabet_for, bits_to_str, crc4, hval, inv, is_carrier, nbits_of, slots_for,
                     symbol_table)
from . import parse_rule

LLM_PARSE_CACHE = RESULTS / "parse_llm_cache.json"


def split_sentences(text):
    t = norm(text)
    parts = re.findall(r"[^.?!]+[.?!]?", t)
    return [p.strip() for p in parts if p.strip()]


# ---------- 판독기 ----------
_GOLD = None


def parse_gold(sentence):
    """원문 참조: 별도 보관한 정답 주석(블록 목록)으로 블록 위치를 찾는다. 원문이 있어야 가능한 방식."""
    global _GOLD
    if _GOLD is None:
        _GOLD = {inv(" ".join(t for _, t in s["blocks"])): s["blocks"] for s in load_doc()["sentences"]}
    blocks = _GOLD.get(inv(sentence))
    if not blocks:
        return None
    ns = nospace(sentence)
    pos = []
    for r, t in blocks:
        k = ns.find(nospace(t))
        if k < 0:
            return None
        pos.append((k, r, t))
    return [[r, t] for _, r, t in sorted(pos)]


_LLM = {}


def llm_cache(model="J9"):
    if model not in _LLM:
        p = LLM_PARSE_CACHE if model == "J9" else RESULTS / f"parse_llm_cache_{model}.json"
        _LLM[model] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return _LLM[model]


def _llm_parser(model):
    def parse(sentence):
        c = llm_cache(model)
        return c[sentence] if sentence in c else "MISSING"
    return parse


HYBRID_CACHE = RESULTS / "parse_hybrid_cache.json"
_HY = {}


def parse_hybrid(sentence):
    """parse_hybrid.py가 만든 캐시(문장 → 블록). 캐시에 없으면 rule로(기록은 parse_hybrid 쪽)."""
    if "c" not in _HY:
        _HY["c"] = json.loads(HYBRID_CACHE.read_text(encoding="utf-8")) if HYBRID_CACHE.exists() else {}
    v = _HY["c"].get(sentence)
    return v["blocks"] if v else parse_rule.parse(sentence)


PARSERS = {"gold": parse_gold, "rule": parse_rule.parse, "hybrid": parse_hybrid}


def read_order(blocks):
    """블록 → (패턴, 순서). 읽을 수 없으면 (None, None)."""
    if not blocks or blocks == "MISSING":
        return None, None
    pat = pattern_of(blocks)
    if pat not in ("P3", "P2"):
        return pat, None
    return pat, "".join(moving_roles(blocks))


# ---------- 복원 ----------
def decode(text, key, config, parser, L_=L):
    alphabet, rate = config["alphabet"], config["carrier_rate"]
    votes = [[0, 0] for _ in range(L_)]
    evidence, missing = [], 0
    for s in split_sentences(text):
        h = hval(key, s)
        blocks = PARSERS[parser](s)
        if blocks == "MISSING":
            missing += 1
        pat, order = read_order(blocks)
        ev = {"sentence": s, "pattern": pat, "order": order, "carrier": None, "bits": None}
        if order:
            roles = list(order)
            orders = alphabet_for(pat, roles, alphabet)
            if orders and is_carrier(h, rate):
                ev["carrier"] = True
                table = symbol_table(h, orders)
                if order in table:
                    sym = table.index(order)
                    nb = nbits_of(orders)
                    bits = [(sym >> (nb - 1 - i)) & 1 for i in range(nb)]
                    sl = slots_for(h, nb)
                    for b, k in zip(bits, sl):
                        votes[k][b] += 1
                    ev["bits"] = list(zip(sl, bits))
                else:
                    ev["bits"] = "?"
        evidence.append(ev)
    decoded = []
    for z, o in votes:
        decoded.append("?" if z == o else ("1" if o > z else "0"))
    return "".join(decoded), evidence, missing


def match(decoded, registry):
    """registry: {recipient: payload_bits(list)}. 대조 모드 판정."""
    known = [i for i, c in enumerate(decoded) if c != "?"]
    if not known:
        return {"decision": "실패", "matched": "", "min_dist": "", "second_dist": "", "known_bits": 0}
    dists = sorted((sum(1 for i in known if int(decoded[i]) != p[i]), r) for r, p in registry.items())
    best = [r for d, r in dists if d == dists[0][0]]
    second = dists[1][0] if len(dists) > 1 else ""
    if len(best) > 1:
        dec, m = "판정 불가", ""
    elif dists[0][0] == 0:
        dec, m = "일치", best[0]
    else:
        dec, m = "근접", best[0]
    return {"decision": dec, "matched": m, "min_dist": dists[0][0], "second_dist": second,
            "known_bits": len(known)}


def direct(decoded):
    """직접 모드: ?가 없고 CRC가 맞으면 수신자 번호."""
    if "?" in decoded:
        return ""
    b = [int(c) for c in decoded]
    if crc4(b[:8]) != b[8:]:
        return "CRC불일치"
    return str(int(bits_to_str(b[:8]), 2))


def match_v2(decoded, registry, min_known=8):
    """판정 규칙 v2(§10.2): 확정 비트 < min_known 이면 '일치' 대신 '판정 보류', 근접은 '근접(참고)'."""
    m = match(decoded, registry)
    if m["decision"] == "일치" and m["known_bits"] < min_known:
        m = {**m, "decision": "판정 보류"}
    elif m["decision"] == "근접":
        m = {**m, "decision": "근접(참고)"}
    return m


def direct_v2(decoded, max_erasures=1):
    """직접 모드 v2: ?가 정확히 1개면 0/1을 넣어 CRC 통과 후보가 하나일 때만 번호."""
    q = [i for i, c in enumerate(decoded) if c == "?"]
    if not q:
        return direct(decoded)
    if len(q) > max_erasures:
        return ""
    ok = []
    for v in "01":
        d = decoded[:q[0]] + v + decoded[q[0] + 1:]
        r = direct(d)
        if r not in ("", "CRC불일치"):
            ok.append(r)
    return ok[0] if len(ok) == 1 else ("보정 후보 2개" if ok else "CRC불일치")
