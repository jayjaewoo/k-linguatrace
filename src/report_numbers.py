"""§12 결과 요약 v2 → results/v2/report_numbers.md. 보고서 수치는 이 파일에서만 가져온다(각 절에 근거 파일).
사용: kl.py report_numbers"""
import json
from collections import Counter, defaultdict

from .common import DATA, RESULTS, ROOT, configs, load_config, read_csv

V1 = ROOT / "results" / "v1"


def pct(k, n):
    return f"{100 * k / n:.1f}% ({k}/{n})" if n else "–"


def md_section(path, start=None, stop=None):
    if not path.exists():
        return [f"(파일 없음: {path.name})"]
    lines = path.read_text(encoding="utf-8").splitlines()
    if start:
        i = next((k for k, l in enumerate(lines) if l.startswith(start)), None)
        if i is None:
            return []
        lines = lines[i:]
    if stop:
        j = next((k for k, l in enumerate(lines[1:], 1) if l.startswith(stop)), None)
        lines = lines[:j] if j else lines
    return lines


def sec_env(L):
    L += ["## 1. 환경·모델·적합성  <!-- 근거: results/v2/run_manifest.json, timing.csv, model_check.md -->", ""]
    man = RESULTS / "run_manifest.json"
    if man.exists():
        m = json.loads(man.read_text(encoding="utf-8"))
        L.append(f"- Python {m['python']}, openvino_genai {m['openvino_genai']}, {m['platform']}")
        L.append("- 모델: " + ", ".join(f"{k}=`{v}`" for k, v in m["models"].items()))
    L.append("- 계열: Q = Qwen3-14B(J14, 판별은 Qwen3.5-9B J9), K = Kanana-1.5-8B-Instruct(KN, WSL에서 int4 변환; "
             "처음 정한 EXAONE-4.0-1.2B는 적합성 0/20(JSON 실패 19)이라 사용자 결정으로 교체, EXAONE-3.5-2.4B는 변환 오류), "
             "G = gemma-2-9b-it(OpenVINO 공식 int4), 리랭커 = Qwen3-Reranker-0.6B")
    loads = [r for r in read_csv(RESULTS / "timing.csv") if r["stage"] == "model_load"] if (RESULTS / "timing.csv").exists() else []
    if loads:
        L.append("- 모델 로딩: " + ", ".join(f"{r['item'].split(':')[0]} {float(r['seconds']):.1f}s({r['note']})" for r in loads))
    L.append("")
    L += md_section(RESULTS / "model_check.md", "| 모델", "")
    L.append("")


def sec_labels(L):
    L += ["## 2. 라벨 (Claude 블라인드 판단, 사람 판단 아님)  <!-- 근거: data/labels/labels_final.csv, results/v2/labels_summary.md -->", ""]
    L += [l for l in md_section(RESULTS / "labels_summary.md")[3:] if l.strip()][:7]
    L.append("")


def sec_filter(L):
    L += ["## 3·4·5. 필터 비교 (시험 변형 88개, Claude 라벨 기준)  <!-- 근거: results/v2/expA_filter.csv, expA_summary.md, filters/*.json -->", ""]
    L += md_section(RESULTS / "expA_summary.md")[2:]
    rows = {r["filter"]: r for r in read_csv(RESULTS / "expA_filter.csv")}
    fams = [f for f in ("Q", "K", "G") if f"F5-{f}only" in rows]
    if fams:
        L += ["", "### 계열별 기여 (시험 변형 88개)", "", "| 비교 | 승인 | 정밀도 | 재현율 | F0.5 |", "|---|---|---|---|---|"]
        for n in ["F5-all", "F5-LLM", "F5-rule"] + [f"F5-{f}only" for f in fams] + [f"F5-no{f}" for f in fams]:
            if n in rows:
                r = rows[n]
                fm = lambda k: f"{float(r[k]):.3f}" if r.get(k) not in (None, "", "nan") else "–"
                L.append(f"| {n} | {r['test_approved']}/{r['test_n']} | {fm('test_precision')} | {fm('test_recall')} | {fm('test_f05')} |")
    L.append("")


def emb_avg(summary):
    out = {}
    for c, v in summary.items():
        n = len(v)
        g = lambda k: sum(x[k] for x in v) / n
        out[c] = {k: g(k) for k in v[0] if isinstance(v[0][k], (int, float)) and not isinstance(v[0][k], bool)}
        out[c]["filter"] = v[0].get("filter", "")
        out[c]["eff_range"] = (min(x["effective_bits"] for x in v), max(x["effective_bits"] for x in v))
    return out


def sec_capacity(L):
    L += ["## 6. 구성별 용량  <!-- 근거: results/v2/embed_summary.json, embed_log.csv, codebook_check.md -->", "",
          "| 구성 | 필터 | 운반 문장 | 비트 기여 | 오류 비트 v2(대체 규칙) | 오류 비트 v1 방식(원문 복귀) | 유효 비트(평균, 범위) | 부분 대체 문장 | 원문 대체 문장 | 담당 ≤1 슬롯 | 원문 순서 유지율 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    s = emb_avg(json.loads((RESULTS / "embed_summary.json").read_text(encoding="utf-8")))
    for c, a in s.items():
        L.append(f"| {c} | {a['filter']} | {a['carriers']:.1f} | {a['bit_contrib']:.1f} | {a['error_bits'] + a['erased_bits']:.2f} | "
                 f"{a['v1_error_bits'] + a['v1_erased_bits']:.2f} | {a['effective_bits']:.1f} ({a['eff_range'][0]}~{a['eff_range'][1]}) | "
                 f"{a['fallback_partial']:.1f} | {a['fallback_original']:.1f} | {a['slots_le1']:.1f} | {100 * a['original_kept_rate']:.1f}% |")
    L += ["- 수신자 3명 평균, 페이로드 12비트(번호 8 + CRC-4). 오류 비트 = 틀린 비트 + 지워진 비트. 유효 비트 = 비트 기여 − 오류 비트(v2).", ""]
    L += [("**" + l[3:] + "**") if l.startswith("## ") else l for l in md_section(RESULTS / "codebook_check.md", "| 수신자", "## 비교용")]
    L.append("")


def sec_parse(L):
    L += ["## 7. 판독기 비교 (정답 = 정답 주석)  <!-- 근거: results/v2/expB_parse.csv, parse_hybrid_meta.json -->", "",
          "| 판독기 | 문장 묶음 | 문장 수 | 역할 순서 정확 | 블록 경계 정확 | 기호(비트) 정확 |", "|---|---|---|---|---|---|"]
    p = RESULTS / "expB_parse.csv"
    if not p.exists():
        L += ["(없음)", ""]
        return
    rows = read_csv(p)
    for parser in ("rule", "hybrid"):
        for grp, kinds, name in (("copy", ("B",), "사본·기본(B)"), ("copy", ("H",), "사본·함정(H)"), ("D1", ("B", "H"), "띄어쓰기 변경(D1)")):
            rs = [r for r in rows if r["parser"] == parser and r["group"] == grp and r["kind"] in kinds]
            if parser == "hybrid":  # hybrid는 C1 관련 문장만 있으므로 rule도 같은 문장으로 비교하는 줄을 따로 둔다
                pass
            if not rs:
                continue
            st = sum(int(r["sym_total"]) for r in rs)
            so = sum(int(r["sym_ok"]) for r in rs)
            L.append(f"| {parser} | {name} | {len(rs)} | {pct(sum(r['role_ok'] == 'True' for r in rs), len(rs))} | "
                     f"{pct(sum(r['boundary_ok'] == 'True' for r in rs), len(rs))} | {pct(so, st)} |")
    hy = {r["sentence"] for r in rows if r["parser"] == "hybrid"}
    if hy:
        L += ["", "같은 문장(hybrid 대상 = C1 사본·MASTER·C1 공격 문서)으로 맞춘 비교:", "",
              "| 판독기 | 문장 수 | 역할 순서 정확 | 기호(비트) 정확 |", "|---|---|---|---|"]
        for parser in ("rule", "hybrid"):
            rs = [r for r in rows if r["parser"] == parser and r["sentence"] in hy]
            st = sum(int(r["sym_total"]) for r in rs)
            L.append(f"| {parser} | {len(rs)} | {pct(sum(r['role_ok'] == 'True' for r in rs), len(rs))} | "
                     f"{pct(sum(int(r['sym_ok']) for r in rs), st)} |")
        meta = RESULTS / "parse_hybrid_meta.json"
        if meta.exists():
            m = json.loads(meta.read_text(encoding="utf-8"))
            L.append(f"- hybrid 출처: {m['sources']} (rule로 대체된 문장은 개수 불일치·JSON 실패). 블록 경계는 rule과 같으므로 경계 오류는 hybrid도 못 고친다.")
    L.append("- v1의 LLM 단독 판독기는 다시 돌리지 않음(v1 결과: results/v1/report_numbers.md 3절).")
    L.append("")


def sec_tracking(L):
    L += ["## 8. 추적 결과 (판정 규칙 v1 / v2)  <!-- 근거: results/v2/expD.csv -->", "",
          "> v2 규칙: 확정 비트 < 8이면 '일치' 대신 '판정 보류', 근접은 참고. 직접 모드 v2는 ?가 1개면 0/1 대입 후 CRC 통과 후보가 하나일 때만 번호.", ""]
    rows = read_csv(RESULTS / "expD.csv")
    conds = ["C", "D0", "D1", "D2", "D3-2", "D3-4", "D3-6", "D3-8", "D6", "D6b", "D7"]
    L += ["| 구성 | 판독기 | 조건 | 문서 | v1 정답 일치 | v1 오인 일치 | v2 정답 일치 | v2 오인 일치 | v2 판정 보류 | 직접 v1 정답 | 직접 v2 정답 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in configs():
        for p in ("gold", "rule", "hybrid"):
            for cond in conds:
                rs = [r for r in rows if r["config"] == c and r["parser"] == p and r["condition"] == cond and r["registry"] == "main"]
                if not rs:
                    continue
                n = len(rs)
                ok1 = sum(r["decision"] == "일치" and r["correct"] == "True" for r in rs)
                bad1 = sum(r["decision"] == "일치" and r["correct"] != "True" for r in rs)
                ok2 = sum(r["decision_v2"] == "일치" and r["correct_v2"] == "True" for r in rs)
                bad2 = sum(r["decision_v2"] == "일치" and r["correct_v2"] != "True" for r in rs)
                hold = sum(r["decision_v2"] == "판정 보류" for r in rs)
                d1 = sum(r["direct_id"] == r["true_id"] and r["true_id"] != "" for r in rs)
                d2 = sum(r["direct_id_v2"] == r["true_id"] and r["true_id"] != "" for r in rs)
                L.append(f"| {c} | {p} | {cond} | {n} | {ok1} | {bad1} | {ok2} | {bad2} | {hold} | {d1} | {d2} |")
    L += ["- D0(원문)은 정답 수신자가 없으므로 '일치'가 나오면 모두 오인(누명).", ""]


def sec_collusion(L):
    L += ["## 9. 공모 시험과 100명 시뮬레이션  <!-- 근거: results/v2/expD.csv (D5*), sim100.csv -->", "",
          "| 번호 체계 | 판독기 | 조건 | 문서 | v1 제3자 누명 | v2 제3자 누명 | v1 공모자 중 한 명 일치 | v2 공모자 중 한 명 일치 | v2 판정 보류 |",
          "|---|---|---|---|---|---|---|---|---|"]
    rows = read_csv(RESULTS / "expD.csv")
    for reg in ("main", "simple"):
        for p in ("gold", "rule"):
            for cond in ("D5a", "D5b", "D5c", "D5d"):
                rs = [r for r in rows if r["registry"] == reg and r["parser"] == p and r["condition"] == cond]
                if not rs:
                    continue
                col = lambda r, k: r[k] == "일치" and r["matched"] in r["source_recipient"].split("+")
                L.append(f"| {reg} | {p} | {cond} | {len(rs)} | {sum(r['framed_third'] == 'True' for r in rs)} | "
                         f"{sum(r['framed_third_v2'] == 'True' for r in rs)} | {sum(col(r, 'decision') for r in rs)} | "
                         f"{sum(col(r, 'decision_v2') for r in rs)} | {sum(r['decision_v2'] == '판정 보류' for r in rs)} |")
    sim = read_csv(RESULTS / "sim100.csv")
    L += ["", "100명 시뮬레이션(C1, 레지스트리 100명):", "",
          "| 판독기 | 조건 | 시행 | v1 정답 일치 | v1 오인 일치 | v2 정답 일치 | v2 오인 일치 | v2 판정 보류 |", "|---|---|---|---|---|---|---|---|"]
    for p in ("gold", "rule"):
        for cond in ("C", "D3-2", "D3-4", "D3-6", "D3-8"):
            rs = [r for r in sim if r["parser"] == p and r["condition"] == cond]
            if rs:
                L.append(f"| {p} | {cond} | {len(rs)} | {pct(sum(r['correct_match'] == 'True' for r in rs), len(rs))} | "
                         f"{sum(r['wrong_match'] == 'True' for r in rs)} | {pct(sum(r['correct_v2'] == 'True' for r in rs), len(rs))} | "
                         f"{sum(r['wrong_v2'] == 'True' for r in rs)} | {sum(r['decision_v2'] == '판정 보류' for r in rs)} |")
    L.append("")


def sec_stealth(L):
    L += ["## 10. 비가시성  <!-- 근거: results/v2/expE_detect_*.csv, expE_detect_summary.csv, expE_stats.csv, expE_summary.md -->", ""]
    L += md_section(RESULTS / "expE_summary.md")[2:]
    p = RESULTS / "expE_detect_summary.csv"
    if p.exists():
        rows = read_csv(p)
        L += ["", "### 독립 배치 AUC와 같은 판별기의 C0 대비 차이 (문장 단위)", "",
              "| 판별기 | 주 대상 | AUC | C0 AUC | 차이(주 − C0) |", "|---|---|---|---|---|"]
        for f in ("Q", "K", "G"):
            a = next((r for r in rows if r["detector"] == f and r["unit"] == "sentence" and r["config"] == f"C1-{f}"), None)
            b = next((r for r in rows if r["detector"] == f and r["unit"] == "sentence" and r["config"] == "C0"), None)
            if a and b:
                L.append(f"| {f}({a['model']}) | C1-{f} | {float(a['auc']):.3f} {a['auc_ci']} | {float(b['auc']):.3f} | "
                         f"{float(a['auc']) - float(b['auc']):+.3f} |")
    L.append("")


def v1_metrics():
    """v1 결과 파일에서 같은 지표를 다시 계산(같은 정의만)."""
    labs = {(r["sentence_id"], r["order"]): r["label"] == "True" for r in read_csv(DATA / "labels" / "labels_final.csv")}
    sc = read_csv(V1 / "llm_scores.csv")
    r1 = [r for r in sc if r["run"] == "r1" and r["is_original"] == "False"]
    appr = [r for r in r1 if r["approved"] == "True"]
    tp = sum(labs[(r["sentence_id"], r["order"])] for r in appr)
    r2 = {(r["sentence_id"], r["order"]): r["approved"] for r in sc if r["run"] == "r2" and r["is_original"] == "False"}
    both = [r for r in r1 if (r["sentence_id"], r["order"]) in r2]
    agree = sum(r["approved"] == r2[(r["sentence_id"], r["order"])] for r in both)
    emb = json.loads((V1 / "embed_summary.json").read_text(encoding="utf-8"))["C1_K4_LLM_r100"]
    d = read_csv(V1 / "expD.csv")
    cg = [r for r in d if r["config"] == "C1_K4_LLM_r100" and r["parser"] == "gold" and r["condition"] == "C"]
    d0 = [r for r in d if r["condition"] == "D0" and r["parser"] in ("gold", "rule")]
    d5a = [r for r in d if r["condition"] == "D5a" and r["registry"] == "main" and r["parser"] in ("gold", "rule")]
    sim = [r for r in read_csv(V1 / "sim100.csv") if r["parser"] == "gold"]
    return {"approve": (len(appr), len(r1)), "precision": (tp, len(appr)), "agree": (agree, len(both)),
            "eff_bits": sum(x["effective_bits"] for x in emb) / len(emb), "err_bits": sum(x["error_bits"] for x in emb) / len(emb),
            "c_gold": (sum(r["decision"] == "일치" and r["correct"] == "True" for r in cg), len(cg)),
            "d0_false": (sum(r["decision"] == "일치" for r in d0), len(d0)),
            "d5a_frame": (sum(r["framed_third"] == "True" for r in d5a), len(d5a)),
            "sim_wrong": (sum(r["wrong_match"] == "True" for r in sim), len(sim))}


def v2_metrics():
    cfg = load_config()
    main = cfg["main_config"]
    dec = [r for r in read_csv(RESULTS / "filter_decisions.csv") if r["set"] == "test"]
    appr = [r for r in dec if r["F5-all"] == "1"]
    feats = [r for r in read_csv(RESULTS / "features.csv") if r["set"] == "test"]

    def f1(r, j):
        try:
            return int(r[f"Q_nat_s{j}"]) >= 4 and int(r[f"Q_mea_s{j}"]) >= 4 and int(r[f"Q_rc_s{j}"]) == 0
        except (KeyError, ValueError):
            return None
    pairs = [(f1(r, 1), f1(r, 2)) for r in feats]
    pairs = [p for p in pairs if None not in p]
    emb = json.loads((RESULTS / "embed_summary.json").read_text(encoding="utf-8"))[main]
    d = read_csv(RESULTS / "expD.csv")
    cg = [r for r in d if r["config"] == main and r["parser"] == "gold" and r["condition"] == "C"]
    d0 = [r for r in d if r["condition"] == "D0" and r["parser"] in ("gold", "rule")]
    d5a = [r for r in d if r["condition"] == "D5a" and r["registry"] == "main" and r["parser"] in ("gold", "rule")]
    sim = [r for r in read_csv(RESULTS / "sim100.csv") if r["parser"] == "gold"]
    return {"approve": (len(appr), len(dec)), "precision": (sum(int(r["y"]) for r in appr), len(appr)),
            "agree": (sum(a == b for a, b in pairs), len(pairs)),
            "eff_bits": sum(x["effective_bits"] for x in emb) / len(emb),
            "err_bits": sum(x["error_bits"] + x["erased_bits"] for x in emb) / len(emb),
            "c_gold": (sum(r["decision"] == "일치" and r["correct"] == "True" for r in cg), len(cg)),
            "c_gold_v2": (sum(r["decision_v2"] == "일치" and r["correct_v2"] == "True" for r in cg), len(cg)),
            "d0_false": (sum(r["decision"] == "일치" for r in d0), len(d0)),
            "d0_false_v2": (sum(r["decision_v2"] == "일치" for r in d0), len(d0)),
            "d5a_frame": (sum(r["framed_third"] == "True" for r in d5a), len(d5a)),
            "d5a_frame_v2": (sum(r["framed_third_v2"] == "True" for r in d5a), len(d5a)),
            "sim_wrong": (sum(r["wrong_match"] == "True" for r in sim), len(sim)),
            "sim_wrong_v2": (sum(r["wrong_v2"] == "True" for r in sim), len(sim))}


def sec_v1v2(L):
    L += ["## 11. v1 대비 변화 (같은 정의로 다시 계산한 지표만)  <!-- 근거: results/v1/*, results/v2/* -->", "",
          "| 지표 | v1 (C1_K4_LLM_r100, J14 1회 채점 규칙) | v2 (C1, F5-all) | 비고 |", "|---|---|---|---|"]
    a, b = v1_metrics(), v2_metrics()
    L.append(f"| 시험 변형 승인율 | {pct(*a['approve'])} | {pct(*b['approve'])} | 같은 88개 변형 |")
    L.append(f"| 승인한 변형의 Claude 양성 비율(정밀도) | {pct(*a['precision'])} | {pct(*b['precision'])} | v1 승인도 v2 Claude 라벨로 채점 |")
    L.append(f"| 재채점 승인 일치(v1 규칙, 원문 아닌 후보) | {pct(*a['agree'])} (r1 vs r2) | {pct(*b['agree'])} (seed 1 vs 2) | v2는 F1 규칙 기준, v2 프롬프트 |")
    L.append(f"| 사본당 오류 비트(평균) | {a['err_bits']:.2f} | {b['err_bits']:.2f} | v2는 대체 순서 규칙 적용 |")
    L.append(f"| 사본당 유효 비트(평균) | {a['eff_bits']:.1f} | {b['eff_bits']:.1f} | |")
    L.append(f"| 사본 그대로(C, gold) 정답 일치 | {pct(*a['c_gold'])} | v1 규칙 {pct(*b['c_gold'])}, v2 규칙 {pct(*b['c_gold_v2'])} | |")
    L.append(f"| 원문(D0) 오인 일치 (모든 구성, gold·rule) | {pct(*a['d0_false'])} | v1 규칙 {pct(*b['d0_false'])}, v2 규칙 {pct(*b['d0_false_v2'])} | v2 번호는 MASTER와 거리 ≥4 |")
    L.append(f"| 공모 D5a 제3자 누명 (gold·rule) | {pct(*a['d5a_frame'])} | v1 규칙 {pct(*b['d5a_frame'])}, v2 규칙 {pct(*b['d5a_frame_v2'])} | |")
    L.append(f"| 100명 시뮬레이션 오인 일치 (gold) | {pct(*a['sim_wrong'])} | v1 규칙 {pct(*b['sim_wrong'])}, v2 규칙 {pct(*b['sim_wrong_v2'])} | |")
    L.append("- 비가시성은 v1(두 글 나란히·발췌 단위, J14·J9)과 v2(한 편씩, 독립 판별기)의 방식이 달라 같은 표에 넣지 않는다.")
    L.append("")


def sec_failures(L):
    L += ["## 12. 실패 사례 (원문 그대로)  <!-- 근거: results/v2/filter_decisions.csv, labels_final.csv, expD.csv -->", ""]
    labs = {(r["sentence_id"], r["order"]): r for r in read_csv(DATA / "labels" / "labels_final.csv")}
    dec = [r for r in read_csv(RESULTS / "filter_decisions.csv") if r["set"] == "test"]
    fp = sorted([r for r in dec if r["F5-all"] == "1" and r["y"] == "0"], key=lambda r: -float(r["F5-all_score"]))[:3]
    fn = sorted([r for r in dec if r["F5-all"] == "0" and r["y"] == "1"], key=lambda r: float(r["F5-all_score"]))[:2]
    for r in fp:
        l = labs[(r["sentence_id"], r["order"])]
        L.append(f"- F5-all 승인·Claude 음성: {r['sentence_id']} {r['order']} (점수 {float(r['F5-all_score']):.3f}, Claude natural {l['nat1']}/{l['nat2']}, edited {l['edit1']}/{l['edit2']}) — 「{l['text']}」")
    for r in fn:
        l = labs[(r["sentence_id"], r["order"])]
        L.append(f"- F5-all 거부·Claude 양성: {r['sentence_id']} {r['order']} (점수 {float(r['F5-all_score']):.3f}) — 「{l['text']}」")
    d = read_csv(RESULTS / "expD.csv")
    cfg = load_config()
    bad = [r for r in d if r["config"] == cfg["main_config"] and r["parser"] == "gold" and r["condition"] == "C" and r["decision"] != "일치"]
    for r in bad[:2]:
        L.append(f"- C1 사본 그대로인데 gold 판독에서 '{r['decision']}': {r['source_recipient']} 복원 `{r['decoded_bits']}` vs 실제 `{r['true_payload']}` (최소 거리 {r['min_dist']}) — 원인: 임베딩 오류 비트")
    L.append("")


def sec_notrun(L):
    L += ["## 13. 실행하지 못한 항목과 이유", ""]
    p = RESULTS / "not_run.md"
    L += (p.read_text(encoding="utf-8").splitlines() if p.exists() else ["- 없음"])
    cfg = load_config()
    miss = [c for c in cfg["configs"] if c not in configs(cfg)]
    if miss:
        L.append(f"- 필터 파일이 없어 만들지 못한 구성: {miss}")
    L.append("")



def sec_post(L):
    p = RESULTS / "post" / "post_summary.md"
    if not p.exists():
        return
    L += ["## 14. 사후 분석 (LLM 없음, 결과 확인 뒤 추가 — 사전 고정 아님)  <!-- 근거: results/v2/post/*, src/post_capacity.py -->", ""]
    L += [("#" + l) if l.startswith("## ") else l for l in md_section(p)[2:]]
    L.append("")


def main():
    L = ["# 보고서용 수치 요약 v2 (report_numbers.md)", "",
         "> 보고서의 모든 수치는 이 파일에서만 가져온다. 각 절 제목 옆 주석이 근거 파일이다. "
         "라벨은 Claude 하위 에이전트의 판단(가상 문장에만 사용)이며, 필터·판독·복원·판별은 모두 이 PC의 로컬 모델로 처리했다. "
         "학습 112개·시험 88개 변형 규모의 탐색 실험이다.", ""]
    for f in (sec_env, sec_labels, sec_filter, sec_capacity, sec_parse, sec_tracking, sec_collusion, sec_stealth,
              sec_v1v2, sec_failures, sec_notrun, sec_post):
        try:
            f(L)
        except FileNotFoundError as e:
            L += [f"({f.__name__}: 근거 파일 없음 — {e.filename})", ""]
    (RESULTS / "report_numbers.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("report_numbers.md 저장")


if __name__ == "__main__":
    main()
