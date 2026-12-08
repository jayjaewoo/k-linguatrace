"""§10 공격 시험 v2. 사용:
  kl.py attacks build      공격 문서 만들기(D7은 parse_hybrid paraphrase가 만든 파일이 있으면 색인에 추가)
  kl.py attacks decode [parsers...]   expD.csv (기본 gold rule; hybrid는 C1의 C·D1·D2·D3·D7만)
  kl.py attacks sim        확장 시뮬레이션(수신자 100명)
판정 규칙 v1(match·direct)과 v2(match_v2·direct_v2)를 나란히 기록."""
import json
import random
import sys
import time
from itertools import combinations

from .codebook import RECIPIENTS, SIMPLE
from .common import (OUTPUT, REGISTRY, RESULTS, configs, load_config, load_doc, log, log_timing, moving_roles,
                     pattern_of, render, write_csv)
from .crypto import payload_for
from .decode import HYBRID_CACHE, decode, direct, direct_v2, match, match_v2, split_sentences
from .embed import embed_doc, load_approval, to_text

ATT = OUTPUT / "attacks"
ATT.mkdir(parents=True, exist_ok=True)


def registry():
    reg = json.loads((REGISTRY / "registry.json").read_text(encoding="utf-8"))
    main = {r["token"]: [int(c) for c in r["payload"]] for r in reg["recipients"]}
    simple = {r["token"]: [int(c) for c in r["payload"]] for r in reg["simple_recipients"]}
    return main, simple


def copy_sents(cname, rec):
    return split_sentences((OUTPUT / cname / f"{rec.replace('-', '_')}.txt").read_text(encoding="utf-8"))


def respace(text, rng):
    toks = text.split(" ")
    out = []
    for t in toks:
        if len(t) > 2 and rng.random() < 0.1:
            k = rng.randint(1, len(t) - 2)
            if t[k - 1] not in ".,?!" and t[k] not in ".,?!":
                t = t[:k] + " " + t[k:]
        out.append(t)
    s = out[0]
    for t in out[1:]:
        s += ("" if rng.random() < 0.15 else " ") + t
    return s.replace(". ", ".")


def gold_bits(sent, key, conf):
    _, ev, _ = decode(sent, key, conf, "gold")
    b = ev[0]["bits"] if ev else None
    return b if isinstance(b, list) else []


def build():
    cfg = load_config()
    key, seed, main_c = cfg["key"], cfg["seed"], cfg["main_config"]
    confs = configs(cfg)
    doc = load_doc()
    rng = random.Random(seed)
    index = []

    def add(tid, cname, cond, src, sents, reg="main", note="", third=""):
        (ATT / f"{tid}.txt").write_text(to_text(sents) if isinstance(sents, list) else sents, encoding="utf-8")
        index.append({"test_id": tid, "config": cname, "condition": cond, "source": src, "registry": reg,
                      "note": note, "third": third})

    master = (OUTPUT / "MASTER.txt").read_text(encoding="utf-8")
    for cname in confs:
        for r in RECIPIENTS:
            add(f"C_{cname}_{r}", cname, "C", r, copy_sents(cname, r))
        add(f"D0_{cname}", cname, "D0", "MASTER", master)
        for r in RECIPIENTS:
            s = copy_sents(cname, r)
            for k in range(3):
                x = s[:]
                rng.shuffle(x)
                add(f"D2_{cname}_{r}_{k}", cname, "D2", r, x)
            for n in (2, 4, 6, 8):
                for k in range(3):
                    keep = sorted(rng.sample(range(len(s)), len(s) - n))
                    add(f"D3-{n}_{cname}_{r}_{k}", cname, f"D3-{n}", r, [s[i] for i in keep])
    conf = confs[main_c]
    for cname in confs:  # v2: D1·D6·D6b도 모든 구성
        for r in RECIPIENTS:
            s = copy_sents(cname, r)
            for k in range(3):
                add(f"D1_{cname}_{r}_{k}", cname, "D1", r, respace(" ".join(s), rng))
            # D6: 지문 존재와 원문 순서를 아는 공격자 → 모든 문장을 원문 순서로
            add(f"D6_{cname}_{r}", cname, "D6", r, [" ".join(t for _, t in x["blocks"]) for x in doc["sentences"]])
            # D6b: 원문 모름 → P3는 SAO, P2는 정순 (블록은 정확히 읽었다고 가정)
            out = []
            for x, cur in zip(doc["sentences"], s):
                pat = pattern_of(x["blocks"])
                if pat == "P3":
                    out.append(render(x["blocks"], "SAO"))
                elif pat == "P2":
                    out.append(render(x["blocks"], "".join(sorted(moving_roles(x["blocks"])))))
                else:
                    out.append(cur)
            add(f"D6b_{cname}_{r}", cname, "D6b", r, out)
    # D5 공모: 본 번호와 단순 번호
    main_reg, simple_reg = registry()
    for regname, reg in (("main", main_reg), ("simple", simple_reg)):
        names = list(reg)
        for i, j in combinations(names, 2):
            k = [n for n in names if n not in (i, j)][0]
            si, sj = copy_sents(main_c, i), copy_sents(main_c, j)
            pk = reg[k]
            # (a) 제3자 페이로드를 만들도록 문장 선택 (키와 제3자 페이로드를 안다고 가정한 최악의 경우)
            out = []
            for a, b in zip(si, sj):
                if a == b:
                    out.append(a)
                    continue
                for v in (a, b):
                    if all(pk[sl] == bit for sl, bit in gold_bits(v, key, conf)):
                        out.append(v)
                        break
            add(f"D5a_{regname}_{i}+{j}", main_c, "D5a", f"{i}+{j}", out, regname, "제3자 페이로드 겨냥 선택", k)
            for t in range(10):
                add(f"D5b_{regname}_{i}+{j}_{t}", main_c, "D5b", f"{i}+{j}",
                    [rng.choice((a, b)) for a, b in zip(si, sj)], regname, "무작위 혼합", k)
            add(f"D5c_{regname}_{i}+{j}", main_c, "D5c", f"{i}+{j}", [a for a, b in zip(si, sj) if a == b],
                regname, "다른 문장 모두 삭제", k)
            # (d) 추가: 키를 아는 공격자가 (a)에 더해 두 사본에 공통인 문장 중 제3자 비트와 충돌하는 문장도 삭제
            out_d = []
            for a, b in zip(si, sj):
                for v in ((a,) if a == b else (a, b)):
                    if all(pk[sl] == bit for sl, bit in gold_bits(v, key, conf)):
                        out_d.append(v)
                        break
            add(f"D5d_{regname}_{i}+{j}", main_c, "D5d", f"{i}+{j}", out_d, regname,
                "키 앎: 제3자와 충돌하는 공통 문장까지 삭제", k)
    d7 = ATT / f"D7_{main_c}_USER-B.txt"
    if d7.exists():
        index.append({"test_id": d7.stem, "config": main_c, "condition": "D7", "source": "USER-B",
                      "registry": "main", "note": "J9 의역(C1 USER-B)", "third": ""})
    (ATT / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"공격 문서 {len(index)}개")


def add_d7_to_index():
    cfg = load_config()
    idx = json.loads((ATT / "index.json").read_text(encoding="utf-8"))
    tid = f"D7_{cfg['main_config']}_USER-B"
    if (ATT / f"{tid}.txt").exists() and not any(x["test_id"] == tid for x in idx):
        idx.append({"test_id": tid, "config": cfg["main_config"], "condition": "D7", "source": "USER-B",
                    "registry": "main", "note": "J9 의역(C1 USER-B)", "third": ""})
        (ATT / "index.json").write_text(json.dumps(idx, ensure_ascii=False, indent=1), encoding="utf-8")


HYBRID_CONDS = ("C", "D1", "D2", "D3-2", "D3-4", "D3-6", "D3-8", "D7")


def decode_all(parsers):
    cfg = load_config()
    key = cfg["key"]
    confs = configs(cfg)
    min_known, max_er = cfg["decision_min_known_bits"], cfg["direct_fix_max_erasures"]
    main_reg, simple_reg = registry()
    idx = json.loads((ATT / "index.json").read_text(encoding="utf-8"))
    rows = []
    for p in parsers:
        t_p = time.time()
        for it in idx:
            if p == "hybrid" and not (it["config"] == cfg["main_config"] and it["condition"] in HYBRID_CONDS):
                continue
            text = (ATT / f"{it['test_id']}.txt").read_text(encoding="utf-8")
            reg = main_reg if it["registry"] == "main" else simple_reg
            t0 = time.time()
            bits, ev, missing = decode(text, key, confs[it["config"]], p)
            m = match(bits, reg)
            m2 = match_v2(bits, reg, min_known)
            dt = (time.time() - t0) * 1000
            src = it["source"]
            true_pl = "".join(map(str, reg[src])) if src in reg else ""
            rows.append({"test_id": it["test_id"], "config": it["config"], "parser": p,
                         "condition": it["condition"], "registry": it["registry"], "source_recipient": src,
                         "true_payload": true_pl, "decoded_bits": bits, "known_bits": m["known_bits"],
                         "decision": m["decision"], "matched": m["matched"],
                         "correct": (m["matched"] == src) if src in reg else "",
                         "framed_third": (m["matched"] == it["third"] and m["decision"] == "일치") if it["third"] else "",
                         "decision_v2": m2["decision"],
                         "correct_v2": (m2["decision"] == "일치" and m2["matched"] == src) if src in reg else "",
                         "framed_third_v2": (m2["matched"] == it["third"] and m2["decision"] == "일치") if it["third"] else "",
                         "min_dist": m["min_dist"], "second_dist": m["second_dist"], "direct_id": direct(bits),
                         "direct_id_v2": direct_v2(bits, max_er),
                         "true_id": str(int("".join(map(str, reg[src][:8])), 2)) if src in reg else "",
                         "time_ms": f"{dt:.1f}", "n_sentences": len(ev), "llm_missing": missing,
                         "note": it["note"]})
        log_timing("decode_all", p, time.time() - t_p, f"{len(idx)}개 문서")
    write_csv(RESULTS / "expD.csv", rows)
    log(f"expD.csv {len(rows)}행 ({', '.join(parsers)})")


def sim(n=100, parsers=("gold", "rule")):
    cfg = load_config()
    key, main_c = cfg["key"], cfg["main_config"]
    conf = configs(cfg)[main_c]
    doc = load_doc()
    approved = load_approval()[conf["filter"]]
    rng = random.Random(cfg["seed"] + 100)
    ids = rng.sample(range(1, 256), n)
    reg = {f"R{i:03d}": payload_for(v) for i, v in enumerate(ids)}
    rows = []
    for name, pl in reg.items():
        sents, _ = embed_doc(doc, key, main_c, conf, pl, approved)
        trials = [("C", sents)]
        for d in (2, 4, 6, 8):
            for k in range(3):
                keep = sorted(rng.sample(range(len(sents)), len(sents) - d))
                trials.append((f"D3-{d}", [sents[i] for i in keep]))
        for cond, ss in trials:
            for p in parsers:
                bits, _, _ = decode(" ".join(ss), key, conf, p)
                m = match(bits, reg)
                m2 = match_v2(bits, reg, cfg["decision_min_known_bits"])
                rows.append({"parser": p, "condition": cond, "source": name, "known_bits": m["known_bits"],
                             "decision_v2": m2["decision"],
                             "correct_v2": m2["decision"] == "일치" and m2["matched"] == name,
                             "wrong_v2": m2["decision"] == "일치" and m2["matched"] != name,
                             "decision": m["decision"], "matched": m["matched"],
                             "correct_match": m["decision"] == "일치" and m["matched"] == name,
                             "wrong_match": m["decision"] == "일치" and m["matched"] != name,
                             "min_dist": m["min_dist"], "second_dist": m["second_dist"]})
    write_csv(RESULTS / "sim100.csv", rows)
    log(f"sim100.csv {len(rows)}행")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "decode":
        ps = sys.argv[2:] or (["gold", "rule"] + (["hybrid"] if HYBRID_CACHE.exists() else []))
        decode_all(ps)
    elif cmd == "sim":
        sim()
    elif cmd == "add_d7":
        add_d7_to_index()
