"""§2.5 모델 적합성 확인. 사용: kl.py model_check J14 [EX GM J9 ...]
1) 한국어 질문 3개: 한글 비율·깨진 문자  2) 학습 문장 원문 vs OAS/AOS 10쌍 × 2제시순서: 원문 선호 비율(기준 0.7)
결과는 모델별 results/v2/model_check_<모델>.json, 합쳐서 results/v2/model_check.md."""
import json
import sys
import time

from .common import MODEL_DIRS, RESULTS, load_config, load_train, log, log_timing, original_text, pattern_of, render, unload
from .common import order_of
from .llmq import ask, broken_chars, hangul_ratio, pair_prompt, parse_pair

QUESTIONS = [
    "회사에서 비밀번호를 주기적으로 바꾸라고 하는 이유를 두 문장으로 설명해 주세요.",
    "의심스러운 메일을 받았을 때 직원이 해야 할 일을 세 가지만 짧게 적어 주세요.",
    "'접근 권한 검토'가 무엇인지 처음 입사한 사람에게 한 문단으로 설명해 주세요.",
]


def pairs_for_check(n):
    """P3 학습 문장 앞에서부터 n개, 짝수 번째는 OAS·홀수 번째는 AOS (주어가 맨 끝)."""
    out = []
    p3 = [s for s in load_train()["sentences"] if pattern_of(s["blocks"]) == "P3"]
    for i, s in enumerate(p3[:n]):
        o = "OAS" if i % 2 == 0 else "AOS"
        out.append((s, original_text(s), render(s["blocks"], o), o))
    return out


def check(model):
    cfg = load_config()["model_check"]
    t0 = time.time()
    qa = []
    for i, q in enumerate(QUESTIONS, 1):
        _, text, _, meta = ask(model, q, 300, tag=f"check_q{i}", parse=lambda t: t)
        qa.append({"q": q, "answer": text, "hangul_ratio": round(hangul_ratio(text), 3),
                   "broken": broken_chars(text), "seconds": meta.get("seconds")})
        log(f"{model} 질문{i}: 한글 {qa[-1]['hangul_ratio']:.2f}, 깨짐 {qa[-1]['broken']} | {text[:60]!r}")
    judg = []
    for s, orig, alt, o in pairs_for_check(cfg["judgment_pairs"]):
        for first in ("orig", "alt"):
            a, b = (orig, alt) if first == "orig" else (alt, orig)
            ans, text, retried, _ = ask(model, pair_prompt(a, b), 60, tag=f"pair_{s['id']}_{o}_{first}", parse=parse_pair)
            orig_label = "가" if first == "orig" else "나"
            pick = None if ans is None else ("같음" if ans == "같음" else ("orig" if ans == orig_label else "alt"))
            judg.append({"sentence_id": s["id"], "alt_order": o, "orig_first": first == "orig", "answer": ans,
                         "pick": pick, "retried": retried, "raw": text})
    n_orig = sum(1 for j in judg if j["pick"] == "orig")
    rate = n_orig / len(judg)
    res = {"model": model, "model_dir": MODEL_DIRS[model].name, "questions": qa, "judgment": judg,
           "original_preferred": n_orig, "n": len(judg), "rate": round(rate, 3),
           "passed": rate >= cfg["min_original_preferred"],
           "picks": {k: sum(1 for j in judg if j["pick"] == k) for k in ("orig", "alt", "같음", None)},
           "position_bias_first": sum(1 for j in judg if j["answer"] == "가"),
           "seconds": round(time.time() - t0, 1)}
    (RESULTS / f"model_check_{model}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                                       encoding="utf-8")
    log(f"{model} 판단력: 원문 선호 {n_orig}/{len(judg)} = {rate:.2f} ({'통과' if res['passed'] else '판단력 낮음'})")
    log_timing("model_check", model, time.time() - t0)
    return res


def write_md():
    lines = ["# 모델 적합성 확인 (§2.5)", "",
             "> 판단력 = 학습 문장 원문 vs 주어가 맨 끝으로 간 순서(OAS/AOS) 10쌍 × 제시 순서 2 = 20응답 중 원문을 고른 비율, 기준 0.7.",
             "> '같음'·파싱 실패는 원문 선호로 세지 않는다. 그리디 디코딩, Qwen3는 thinking 끔(/no_think).", "",
             "| 모델(별칭) | 모델 폴더 | 한글 비율(3문항) | 깨진 문자 | 원문 선호 | 후보 선호 | 같음 | 실패 | 첫 제시('가') 선택 | 판정 |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for f in sorted(RESULTS.glob("model_check_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        p = r["picks"]
        hr = " / ".join("%.2f" % q["hangul_ratio"] for q in r["questions"])
        lines.append(f"| {r['model']} | {r['model_dir']} | {hr} | "
                     f"{sum(q['broken'] for q in r['questions'])} | {r['original_preferred']}/{r['n']} = {r['rate']:.2f} | "
                     f"{p.get('alt', 0)} | {p.get('같음', 0)} | {p.get('null', 0)} | {r['position_bias_first']}/{r['n']} | "
                     f"{'통과' if r['passed'] else '**판단력 낮음**'} |")
    lines += ["", "## 한국어 답변 앞부분", ""]
    for f in sorted(RESULTS.glob("model_check_*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        for i, q in enumerate(r["questions"], 1):
            lines.append(f"- {r['model']} Q{i}: {q['answer'][:120].replace(chr(10), ' ')}")
    (RESULTS / "model_check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("model_check.md 저장")


def main():
    for m in sys.argv[1:]:
        check(m)
        unload(m)
    write_md()


if __name__ == "__main__":
    main()
