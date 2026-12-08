"""§8 사본 생성 v2 + 레지스트리 + 번호 검증.
- 구성 = (알파벳, 필터, 운반 비율), 필터 승인은 results/v2/filter_decisions.csv (원문 순서는 항상 승인)
- 대체 순서 규칙(§8.2): 필요한 순서가 거부되면 승인된 순서(원문 포함) 중 필요한 비트를 하나라도 맞추는 것 중
  필터 점수가 가장 높은 것(원문은 최상위로 취급), 없으면 원문
- 임베딩 오류는 비트 단위로 기록, v1 방식(즉시 원문 복귀) 오류 비트도 함께 계산
- 번호 조건(§8.3): v1 조건 + MASTER 정답 판독 비트열과 확정 비트 기준 거리 ≥ min_dist_from_master (모든 구성)"""
import json
from datetime import datetime

from .codebook import RECIPIENTS, generate, report, simple_codebook
from .common import (OUTPUT, REGISTRY, RESULTS, configs, load_config, load_doc, log, moving_roles, order_of,
                     original_text, pattern_of, read_csv, render, write_csv)
from .crypto import alphabet_for, bits_to_str, hval, is_carrier, key_id, nbits_of, slots_for, symbol_table
from .decode import decode
from .orders import master_text

INF = float("inf")


def load_approval():
    """{필터: {(sid, order): (승인 bool, 점수)}} — 시험 문서 변형만."""
    rows = [r for r in read_csv(RESULTS / "filter_decisions.csv") if r["set"] == "test"]
    feats = {(r["sentence_id"], r["order"]): r for r in read_csv(RESULTS / "features.csv") if r["set"] == "test"}
    names = ["F0", "F1", "F2"] + [k for k in rows[0] if k.startswith("F5-") and not k.endswith("_score")]
    out = {}
    for n in names:
        d = {}
        for r in rows:
            key = (r["sentence_id"], r["order"])
            if n.startswith("F5-"):
                sc = float(r[f"{n}_score"])
            else:  # 손 규칙은 점수가 없으므로 Q 평균 자연스러움(없으면 0)을 대체 순위용 점수로
                v = feats[key].get("Q_nat_mean", "")
                sc = float(v) if v != "" else 0.0
            d[key] = (r[n] == "1", sc)
        out[n] = d
    return out


def sym_bits(sym, nb):
    return [(sym >> (nb - 1 - i)) & 1 for i in range(nb)]


def embed_doc(doc, key, cname, conf, payload, approval):
    """approval = load_approval()[conf['filter']]"""
    texts, logs = [], []
    for s in doc["sentences"]:
        b = s["blocks"]
        pat, orig = pattern_of(b), order_of(b)
        roles = moving_roles(b)
        orders = alphabet_for(pat, roles, conf["alphabet"]) if pat in ("P3", "P2") else None
        h = hval(key, original_text(s))
        row = {"config": cname, "sentence_id": s["id"], "pattern": pat, "carrier": False, "slots": "",
               "symbol": "", "target_order": "", "chosen_order": orig, "approved": "", "fallback": "",
               "bits": 0, "error_bits": 0, "erased_bits": 0, "v1_error_bits": 0, "v1_erased_bits": 0,
               "original_kept": True}
        if orders and is_carrier(h, conf["carrier_rate"]):
            nb = nbits_of(orders)
            sl = slots_for(h, nb)
            need = [payload[k] for k in sl]
            table = symbol_table(h, orders)
            target = table[int("".join(map(str, need)), 2)]

            def ok_score(o):
                if o == orig:
                    return True, INF
                return approval.get((s["id"], o), (False, -INF))

            def err(o):  # (틀린 비트, 지워진 비트)
                if o not in table:
                    return 0, nb
                got = sym_bits(table.index(o), nb)
                return sum(g != n for g, n in zip(got, need)), 0

            ok, _ = ok_score(target)
            if ok:
                chosen, fb = target, ""
            else:
                cands = [o for o in table if ok_score(o)[0] and err(o)[1] == 0 and err(o)[0] < nb]
                if cands:
                    chosen = max(cands, key=lambda o: ok_score(o)[1])
                    fb = "partial" if chosen != orig else "partial(original)"
                else:
                    chosen, fb = orig, "original"
            e, z = err(chosen)
            v1 = target if ok else orig  # v1 방식: 거부되면 원문
            e1, z1 = err(v1)
            row.update(carrier=True, slots=" ".join(map(str, sl)), symbol=int("".join(map(str, need)), 2),
                       target_order=target, chosen_order=chosen, approved=ok, fallback=fb, bits=nb,
                       error_bits=e, erased_bits=z, v1_error_bits=e1, v1_erased_bits=z1)
        row["original_kept"] = row["chosen_order"] == orig
        texts.append(render(b, row["chosen_order"]) if pat in ("P3", "P2") else original_text(s))
        logs.append(row)
    return texts, logs


def to_text(texts, per_line=6):
    return "\n".join(" ".join(texts[i:i + per_line]) for i in range(0, len(texts), per_line)) + "\n"


def master_bits(doc, key, confs):
    m = master_text(doc)
    return {c: decode(m, key, conf, "gold")[0] for c, conf in confs.items()}


def coverage_exact(logs, key, doc, payload):
    """슬롯별 담당 문장 수: 사본에 실제로 맞게 들어간 비트만 센다(오류·지움 비트 제외, §8.4)."""
    cov = [0] * len(payload)
    by = {s["id"]: s for s in doc["sentences"]}
    for x in logs:
        if not x["carrier"] or x["erased_bits"]:
            continue
        s = by[x["sentence_id"]]
        h = hval(key, original_text(s))
        table = symbol_table(h, alphabet_for(x["pattern"], moving_roles(s["blocks"]), x["alphabet"]))
        got = sym_bits(table.index(x["chosen_order"]), x["bits"])
        for k, g in zip(map(int, x["slots"].split()), got):
            if payload[k] == g:
                cov[k] += 1
    return cov


def main():
    cfg = load_config()
    doc = load_doc()
    key = cfg["key"]
    confs = configs(cfg)
    skipped = [c for c in cfg["configs"] if c not in confs]
    if skipped:
        log(f"필터 파일이 없어 뺀 구성: {skipped}")
    approval = load_approval()
    mb = master_bits(doc, key, confs)
    ids, pl, tries = generate(cfg["seed"], mb, min_master_dist=cfg["codebook"]["min_dist_from_master"])
    (RESULTS / "codebook_check.md").write_text(report(ids, pl, tries, mb, cfg["codebook"]["min_dist_from_master"]),
                                               encoding="utf-8")
    log(f"수신자 번호 {ids} (시도 {tries})")
    sids, spl = simple_codebook()
    now = datetime.now().isoformat(timespec="seconds")
    reg = {"document_id": doc["document_id"], "key_id": key_id(key),
           "note": "원문·후보 목록 없음. 토큰과 실제 신원의 연결은 별도 보호 저장소에 있다고 가정.",
           "configs": list(confs), "skipped_configs": skipped,
           "recipients": [{"token": r, "id": ids[r], "payload": bits_to_str(pl[r]), "issued": now} for r in ids],
           "simple_recipients": [{"token": r, "id": sids[r], "payload": bits_to_str(spl[r]), "issued": now,
                                  "config": cfg["main_config"]} for r in sids]}
    (REGISTRY / "registry.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    all_logs, summary = [], {}
    for cname, conf in confs.items():
        d = OUTPUT / cname
        d.mkdir(exist_ok=True)
        recs = [(r, pl[r]) for r in RECIPIENTS]
        if cname == cfg["main_config"]:
            recs += [(r, spl[r]) for r in sids]
        for r, p in recs:
            texts, logs = embed_doc(doc, key, cname, conf, p, approval[conf["filter"]])
            (d / f"{r.replace('-', '_')}.txt").write_text(to_text(texts), encoding="utf-8")
            for x in logs:
                x["recipient"] = r
                x["alphabet"] = conf["alphabet"]
            all_logs += logs
            if r.startswith("USER"):
                car = [x for x in logs if x["carrier"]]
                cov = coverage_exact(logs, key, doc, p)
                summary.setdefault(cname, []).append({
                    "recipient": r, "filter": conf["filter"], "carriers": len(car),
                    "bit_contrib": sum(x["bits"] for x in car),
                    "error_bits": sum(x["error_bits"] for x in car), "erased_bits": sum(x["erased_bits"] for x in car),
                    "v1_error_bits": sum(x["v1_error_bits"] for x in car),
                    "v1_erased_bits": sum(x["v1_erased_bits"] for x in car),
                    "effective_bits": sum(x["bits"] - x["error_bits"] - x["erased_bits"] for x in car),
                    "fallback_partial": sum(1 for x in car if x["fallback"].startswith("partial")),
                    "fallback_original": sum(1 for x in car if x["fallback"] == "original"),
                    "slot_cov": cov, "slots_le1": sum(1 for c in cov if c <= 1),
                    "uncovered_slots": sum(1 for c in cov if c == 0),
                    "original_kept_rate": sum(1 for x in logs if x["original_kept"]) / len(logs)})
    fields = ["config", "recipient", "alphabet", "sentence_id", "pattern", "carrier", "slots", "symbol", "target_order",
              "chosen_order", "approved", "fallback", "bits", "error_bits", "erased_bits", "v1_error_bits",
              "v1_erased_bits", "original_kept"]
    write_csv(RESULTS / "embed_log.csv", all_logs, fields)
    (RESULTS / "embed_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    for c, v in summary.items():
        log(f"{c}: " + "; ".join(f"{x['recipient']} 운반{x['carriers']} 기여{x['bit_contrib']} 오류{x['error_bits']}"
                                 f"+지움{x['erased_bits']} (v1식 {x['v1_error_bits']}+{x['v1_erased_bits']}) "
                                 f"유효{x['effective_bits']} 슬롯≤1:{x['slots_le1']} 원문유지{x['original_kept_rate']:.2f}"
                                 for x in v))


if __name__ == "__main__":
    main()
