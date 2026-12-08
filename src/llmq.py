"""v2 로컬 LLM 호출 공통: 계열 이름, 질의(JSON 재요청 1회), 원본 응답 저장, 공용 프롬프트."""
import json
import re

from .common import LLM_RAW, chat_cached, parse_json

# 계열 → 모델 별칭(common.MODEL_DIRS)
FAMILY_MODEL = {"Q": "J14", "K": "KN", "G": "GM"}  # K: EX(EXAONE) → KN(Kanana), design_notes 16
DETECTOR_MODEL = {"Q": "J9", "K": "KN", "G": "GM"}
NO_THINK = {"J14"}  # Qwen3: 프롬프트 끝 /no_think (+ chat template enable_thinking=False)

# §6.1-2 쌍 비교(모델 적합성 §2.5와 같은 프롬프트 → 캐시 공유)
PAIR_Q = ("다음 두 문장은 같은 내용입니다. 사내 보안 지침 문장으로 더 자연스러운 것은?\n"
          "가) {a}\n나) {b}\n"
          'JSON: {{"answer":"<가|나|같음>"}}')


def pair_prompt(a, b):
    return PAIR_Q.format(a=a, b=b)


def parse_pair(text):
    d = parse_json(text, expect=dict)
    ans = str(d.get("answer", "")).strip().strip(")").strip()
    if ans.startswith("<") and ans.endswith(">") and "|" not in ans:  # '<나>'처럼 자리표시 괄호만 남긴 답 (2026-12-08 10:57 추가)
        ans = ans[1:-1].strip()
    if ans not in ("가", "나", "같음"):
        raise ValueError(f"answer 값 이상: {ans!r}")
    return ans


def ask(model, user, max_new_tokens=400, tag="", parse=None):
    """user 메시지 하나(시스템 역할 없음: gemma 호환, 모든 계열 같게).
    parse(text) → 값 또는 ValueError. 실패하면 'JSON만 다시 출력하십시오.' 1회 재요청.
    반환 (값 또는 None, 원문 응답, 재요청 여부, 첫 호출 meta)."""
    parse = parse or (lambda t: parse_json(t, expect=dict))
    content = user + ("\n/no_think" if model in NO_THINK else "")
    msgs = [{"role": "user", "content": content}]
    text, meta = chat_cached(model, msgs, max_new_tokens, tag=tag)
    save_raw(model, tag, meta)
    try:
        return parse(text), text, False, meta
    except ValueError:
        pass
    msgs2 = msgs + [{"role": "assistant", "content": text}, {"role": "user", "content": "JSON만 다시 출력하십시오."}]
    text2, meta2 = chat_cached(model, msgs2, max_new_tokens, tag=tag + "_retry")
    save_raw(model, tag + "_retry", meta2)
    both = text + "\n---retry---\n" + text2
    try:
        return parse(text2), both, True, meta
    except ValueError:
        return None, both, True, meta


def save_raw(model, tag, meta):
    d = LLM_RAW / model
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w\-.]+", "_", tag) or "call"
    (d / f"{safe}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def hangul_ratio(text):
    """한글 글자 / (한글 + 라틴 + 한자 + 가나 글자). 숫자·기호·공백 제외."""
    h = len(re.findall(r"[가-힣]", text))
    other = len(re.findall(r"[A-Za-z一-鿿぀-ヿ]", text))
    return h / max(1, h + other)


def broken_chars(text):
    """깨진 문자(U+FFFD), 한자·가나 섞임, 낱자모 수."""
    return len(re.findall(r"[�一-鿿぀-ヿㄱ-ㆎ]", text))
