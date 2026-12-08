"""공용: 경로, 데이터, 정규화, 시간 기록, 로컬 LLM(캐시 포함).
LocalLLM / parse_json 은 '소설 분석 노트\\app\\analysis\\llm.py' 를 바탕으로 함(프로그램끼리 import 하지 않으려고 복사)."""
import csv
import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOCALAI = ROOT.parent / "설치된 로컬 AI"
MODELS = LOCALAI / "models"
DATA = ROOT / "data"
VERSION = "v2"
RESULTS = ROOT / "results" / VERSION
OUTPUT = ROOT / "output" / VERSION
REGISTRY = ROOT / "registry" / VERSION
HUMAN = ROOT / "human_eval"
LLM_RAW = RESULTS / "llm_raw"
LLM_CACHE = ROOT / "cache" / "llm"  # v1·v2 공유 (키 = 모델 + 메시지 전체 해시)
OFFLINE = os.environ.get("KL_OFFLINE") == "1"  # 캐시·저장 라벨만 사용
for _d in (RESULTS, OUTPUT, REGISTRY, HUMAN, LLM_RAW, LLM_CACHE):
    _d.mkdir(parents=True, exist_ok=True)

MODEL_DIRS = {"J14": MODELS / "Qwen3-14B-int4-ov", "J9": MODELS / "Qwen3.5-9B-int4-ov",
              "EX": MODELS / "EXAONE-3.5-2.4B-Instruct-int4-ov", "GM": MODELS / "gemma-2-9b-it-int4-ov",
              "RR": MODELS / "Qwen3-Reranker-0.6B-int8-ov"}
# K 계열 대체 후보(변환 스크립트 순서)
K_FALLBACKS = ["EXAONE-3.5-2.4B-Instruct-int4-ov", "EXAONE-4.0-1.2B-int4-ov", "HyperCLOVAX-SEED-Text-Instruct-1.5B-int4-ov"]
for _n in K_FALLBACKS:
    if (MODELS / _n / "openvino_model.xml").exists():
        MODEL_DIRS["EX"] = MODELS / _n
        break
# K 계열 교체(2026-12-08 11:1x, 사용자 결정): EXAONE-4.0-1.2B가 적합성 검사에서 형식 실패 19/20 → Kanana-1.5-8B
MODEL_DIRS["KN"] = MODELS / "kanana-1.5-8b-instruct-int4-ov"
if not (MODELS / "gemma-2-9b-it-int4-ov").exists() and (MODELS / "phi-4-int4-ov").exists():
    MODEL_DIRS["GM"] = MODELS / "phi-4-int4-ov"
MOVING = ("S", "A", "O")


def load_config():
    return json.loads((ROOT / "config_v2.json").read_text(encoding="utf-8"))


def load_doc():
    return json.loads((DATA / "sentences.json").read_text(encoding="utf-8"))


def load_train():
    return json.loads((DATA / "train_sentences.json").read_text(encoding="utf-8"))


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def nospace(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


# ---------- 문장 구조 ----------
def moving_roles(blocks):
    return [r for r, _ in blocks if r in MOVING]


def pattern_of(blocks):
    """P3 / P2 / P0, 같은 역할이 두 번 나오면 '?'."""
    roles = moving_roles(blocks)
    if len(roles) != len(set(roles)):
        return "?"
    if len(roles) == 3:
        return "P3"
    if len(roles) == 2:
        return "P2"
    return "P0"


def order_of(blocks):
    return "".join(moving_roles(blocks))


def render(blocks, order):
    """AX·SUB는 원래 순서대로 앞에, 움직이는 성분은 order 순서로, V는 끝에."""
    fixed = [t for r, t in blocks if r in ("AX", "SUB")]
    mv = {r: t for r, t in blocks if r in MOVING}
    v = [t for r, t in blocks if r == "V"]
    return " ".join(fixed + [mv[c] for c in order] + v)


def original_text(sent):
    return " ".join(t for _, t in sent["blocks"])


def p2_canonical(roles):
    """P2 정순 = 두 역할을 문자 순으로 놓은 것."""
    return "".join(sorted(roles))


# ---------- 시간 기록 ----------
def log_timing(stage, item, seconds, note=""):
    path = RESULTS / ("timing_offline.csv" if OFFLINE else "timing.csv")
    new = not path.exists()
    with open(path, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "stage", "item", "seconds", "note"])
        w.writerow([datetime.now().isoformat(timespec="seconds"), stage, item, f"{seconds:.3f}", note])


def log(msg):
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(RESULTS / "run_log.txt", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_csv(path, rows, fields=None):
    rows = list(rows)
    if fields is None:
        fields = list(rows[0].keys()) if rows else []
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------- 로컬 LLM ----------
class LocalLLM:
    def __init__(self, model_dir, device="GPU"):
        import openvino_genai as g
        self.g = g
        d = Path(model_dir)
        self.vlm = any(d.glob("*vision*.xml"))  # Qwen3.5 같은 멀티모달 구조는 VLMPipeline 필요
        cls = g.VLMPipeline if self.vlm else g.LLMPipeline
        try:
            self.pipe = cls(str(d), device)
            self.device = device
        except Exception:
            if device == "CPU":
                raise
            self.pipe = cls(str(d), "CPU")
            self.device = "CPU"
        self.tok = self.pipe.get_tokenizer()

    def ntok(self, text):
        try:
            return int(self.tok.encode(text).input_ids.get_shape()[-1])
        except Exception:
            return -1

    def chat(self, msgs, max_new_tokens=800):
        try:
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                                  extra_context={"enable_thinking": False})
        except TypeError:
            prompt = self.tok.apply_chat_template(msgs, add_generation_prompt=True)
        cfg = self.g.GenerationConfig()
        cfg.max_new_tokens = int(max_new_tokens)
        cfg.do_sample = False
        if self.vlm:
            r = self.pipe.generate(prompt, generation_config=cfg, apply_chat_template=False)
        else:
            r = self.pipe.generate(prompt, cfg)
        text = r.texts[0] if hasattr(r, "texts") else str(r)
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip(), prompt


_LLM = {}


def get_llm(name):
    if name not in _LLM:
        for other in list(_LLM):
            unload(other)
        t0 = time.time()
        log(f"{name} 로딩: {MODEL_DIRS[name].name}")
        llm = LocalLLM(MODEL_DIRS[name])
        dt = time.time() - t0
        log(f"{name} 로딩 완료 {dt:.1f}s (장치 {llm.device})")
        log_timing("model_load", f"{name}:{MODEL_DIRS[name].name}", dt, llm.device)
        _LLM[name] = llm
    return _LLM[name]


def unload(name):
    if name in _LLM:
        del _LLM[name]
        import gc
        gc.collect()
        log(f"{name} 해제")


def chat_cached(model, msgs, max_new_tokens=800, tag=""):
    """같은 입력은 다시 부르지 않는다. 반환: (text, meta)."""
    key = hashlib.sha256(json.dumps([model, msgs, max_new_tokens], ensure_ascii=False).encode()).hexdigest()[:24]
    path = LLM_CACHE / f"{key}.json"
    if path.exists():
        d = json.loads(path.read_text(encoding="utf-8"))
        return d["response"], d
    if OFFLINE:
        raise RuntimeError(f"오프라인 모드: 캐시에 없는 호출 {model} {tag}")
    llm = get_llm(model)
    t0 = time.time()
    text, prompt = llm.chat(msgs, max_new_tokens)
    dt = time.time() - t0
    d = {"model": model, "model_dir": MODEL_DIRS[model].name, "device": llm.device, "tag": tag,
         "messages": msgs, "response": text, "seconds": round(dt, 3),
         "prompt_tokens": llm.ntok(prompt), "output_tokens": llm.ntok(text),
         "time": datetime.now().isoformat(timespec="seconds")}
    path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return text, d


def parse_json(text, expect=dict):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    for candidate in (text, _outer(text, "{", "}"), _outer(text, "[", "]")):
        if not candidate:
            continue
        for c in (candidate, re.sub(r",\s*([}\]])", r"\1", candidate)):
            try:
                data = json.loads(c)
            except json.JSONDecodeError:
                continue
            if expect is dict and isinstance(data, list) and len(data) == 1 and isinstance(data[0], dict):
                return data[0]
            if not expect or isinstance(data, expect):
                return data
    raise ValueError("JSON 파싱 실패: " + text[:200])


def _outer(text, open_c, close_c):
    s, e = text.find(open_c), text.rfind(close_c)
    return text[s:e + 1] if s != -1 and e > s else None


def configs(cfg=None, only_available=True):
    """config_v2.json configs → {이름: {alphabet, filter, carrier_rate}}. 필터 파일이 없는 구성(계열 없음)은 뺀다."""
    cfg = cfg or load_config()
    out = {}
    for name, (alpha, filt, rate) in cfg["configs"].items():
        if only_available and filt.startswith("F5") and not (RESULTS / "filters" / f"{filt}.json").exists():
            continue
        out[name] = {"alphabet": alpha, "filter": filt, "carrier_rate": rate}
    return out
