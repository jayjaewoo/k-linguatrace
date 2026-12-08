"""§4 데이터 검증 + §5.1 순서 후보 생성."""
from itertools import permutations

from .common import (OUTPUT, RESULTS, load_doc, load_train, log, moving_roles, norm, order_of, original_text,
                     pattern_of, render, write_csv)
from .crypto import ALPHABET_P3, alphabet_for

P3_ALL = ["SAO", "ASO", "SOA", "OSA", "OAS", "AOS"]


def candidates(sent):
    pat = pattern_of(sent["blocks"])
    orig = order_of(sent["blocks"])
    roles = moving_roles(sent["blocks"])
    if pat == "P3":
        orders = P3_ALL
    elif pat == "P2":
        c = "".join(sorted(roles))
        orders = [c, c[::-1]]
    else:
        orders = [orig]
    out = []
    for o in orders:
        k2 = alphabet_for(pat, roles, "K2") or []
        k4 = alphabet_for(pat, roles, "K4") or []
        out.append({"set": "train" if sent["id"].startswith("T") else "test", "sentence_id": sent["id"], "pattern": pat, "order": o,
                    "text": render(sent["blocks"], o) if pat != "P0" else original_text(sent),
                    "in_K2": o in k2, "in_K4": o in k4, "is_original": o == orig})
    return out


def master_text(doc, sentences_per_line=6):
    lines, cur = [], []
    for s in doc["sentences"]:
        cur.append(original_text(s))
        if len(cur) == sentences_per_line:
            lines.append(" ".join(cur))
            cur = []
    if cur:
        lines.append(" ".join(cur))
    return "\n".join(lines) + "\n"


def main():
    doc = load_doc()
    pats = {}
    for s in doc["sentences"]:
        t = original_text(s)
        assert norm(t) == t, s["id"]
        assert render(s["blocks"], order_of(s["blocks"])) == t or pattern_of(s["blocks"]) == "P0", s["id"]
        pats[s["id"]] = pattern_of(s["blocks"])
        log(f"{s['id']} [{pats[s['id']]} {order_of(s['blocks'])}] {t}")
    p3 = sorted(k for k, v in pats.items() if v == "P3")
    p2 = sorted(k for k, v in pats.items() if v == "P2")
    p0 = sorted(k for k, v in pats.items() if v == "P0")
    log(f"P3={len(p3)} {p3}\nP2={len(p2)} {p2}\nP0={len(p0)} {p0}")
    assert len(p3) == 17 and set(p2) == {"B13", "B15", "H01"} and set(p0) == {"B14", "B16"}
    k4 = sum({"P3": 2, "P2": 1}.get(v, 0) for v in pats.values())
    k2 = sum(1 if v == "P3" else (1 if alphabet_for(v, moving_roles(s["blocks"]), "K2") else 0)
             for s, v in zip(doc["sentences"], pats.values()) if v in ("P3", "P2"))
    log(f"비트 기여 상한: K4={k4}, K2={k2}")
    assert (k4, k2) == (37, 18)
    tr = load_train()
    tp = {}
    for s in tr["sentences"]:
        t = original_text(s)
        assert norm(t) == t and render(s["blocks"], order_of(s["blocks"])) == t, s["id"]
        tp[s["id"]] = pattern_of(s["blocks"])
    assert sum(v == "P3" for v in tp.values()) == 22 and {k for k, v in tp.items() if v == "P2"} == {"T18", "T19"}, tp
    assert order_of(next(x for x in tr["sentences"] if x["id"] == "T22")["blocks"]) == "ASO"
    rows = [c for s in tr["sentences"] for c in candidates(s)] + [c for s in doc["sentences"] for c in candidates(s)]
    n_tr = sum(r["set"] == "train" for r in rows)
    assert (n_tr, len(rows) - n_tr) == (136, 110), (n_tr, len(rows))
    write_csv(RESULTS / "orders.csv", rows)
    (OUTPUT / "MASTER.txt").write_text(master_text(doc), encoding="utf-8")
    log(f"orders.csv {len(rows)}개, MASTER.txt 저장")


if __name__ == "__main__":
    main()
