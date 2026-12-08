"""§13.1 단일 실행. 사용: kl.py run_all --version v2 [--offline] [--from 단계이름]
--offline: LLM·리랭커를 부르지 않고 cache/llm/ 과 저장된 라벨만 쓴다(캐시 미스면 그 단계에서 멈춤).
단계마다 별도 프로세스로 실행(GPU 메모리 정리), 시간·종료 코드를 results/v2/run_manifest.json 에 기록."""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime

from .common import DATA, MODEL_DIRS, RESULTS, ROOT, log

STEPS = [
    ("verify", ["orders"]),
    ("model_check", ["model_check", "J14", "EX", "KN", "GM", "J9"]),
    ("labels", ["labels", "finalize"]),
    ("features_rule", ["features", "rule"]),
    ("features_Q", ["features", "fam", "Q"]),
    ("features_G", ["features", "fam", "G"]),
    ("features_K", ["features", "fam", "K"]),
    ("features_rr", ["features", "rr"]),
    ("features_merge", ["features", "merge"]),
    ("filter", ["filter_ml", "all"]),
    ("embed", ["embed"]),
    ("attacks_build", ["attacks", "build"]),
    ("d7_paraphrase", ["parse_hybrid", "paraphrase"]),
    ("d7_index", ["attacks", "add_d7"]),
    ("hybrid_build", ["parse_hybrid", "build"]),
    ("attacks_decode", ["attacks", "decode", "gold", "rule", "hybrid"]),
    ("sim100", ["attacks", "sim"]),
    ("parse_eval", ["parse_hybrid", "eval"]),
    ("stealth_stats", ["stealth", "stats"]),
    ("stealth_detect", ["stealth", "detect", "Q", "K", "G"]),
    ("stealth_summary", ["stealth", "summary"]),
    ("post_capacity", ["post_capacity", "all"]),  # 사후 분석(design_notes 19)
    ("report_numbers", ["report_numbers"]),
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else ""


def main():
    args = sys.argv[1:]
    offline = "--offline" in args
    start = args[args.index("--from") + 1] if "--from" in args else None
    labels_ok = all((DATA / "labels" / f"claude_run{r}_batch{b:02d}.json").exists() for r in (1, 2) for b in range(1, 8))
    if not labels_ok:
        raise SystemExit("라벨 파일(data/labels/claude_run*_batch*.json)이 없습니다. "
                         "labels prepare로 프롬프트를 만들고 Claude 하위 에이전트 응답을 저장한 뒤 다시 실행하세요.")
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    if offline:
        env["KL_OFFLINE"] = "1"
    try:
        import openvino_genai
        ov = openvino_genai.__version__
    except Exception:
        ov = ""
    man = {"started": datetime.now().isoformat(timespec="seconds"), "offline": offline,
           "config_sha": sha(ROOT / "config_v2.json"), "python": platform.python_version(), "openvino_genai": ov,
           "platform": platform.platform(),
           "models": {k: v.name for k, v in MODEL_DIRS.items()},
           "labels_sha": sha(DATA / "labels" / "labels_final.csv"), "steps": []}
    git = ROOT / ".git"
    if git.exists():
        try:
            man["commit"] = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        except Exception:
            pass
    active = start is None
    for name, argv in STEPS:
        if not active:
            active = name == start
            if not active:
                continue
        t0 = time.time()
        log(f"=== {name}: kl.py {' '.join(argv)}")
        r = subprocess.run([sys.executable, str(ROOT / "kl.py")] + argv, cwd=ROOT, env=env)
        man["steps"].append({"step": name, "argv": argv, "exit": r.returncode, "seconds": round(time.time() - t0, 1)})
        (RESULTS / ("run_manifest_offline.json" if offline else "run_manifest.json")).write_text(
            json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
        if r.returncode != 0:
            log(f"단계 {name} 실패(종료 코드 {r.returncode}) → 멈춤")
            raise SystemExit(r.returncode)
    man["finished"] = datetime.now().isoformat(timespec="seconds")
    man["filter_hashes"] = json.loads((RESULTS / "filters" / "hashes.json").read_text(encoding="utf-8"))
    man["report_numbers_sha"] = sha(RESULTS / "report_numbers.md")
    (RESULTS / ("run_manifest_offline.json" if offline else "run_manifest.json")).write_text(
        json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    log("run_all 완료")


if __name__ == "__main__":
    main()
