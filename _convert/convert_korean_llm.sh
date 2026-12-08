#!/usr/bin/env bash
# K-LinguaTrace: 한국어 특화 LLM(EXAONE 등)을 WSL(Ubuntu)에서 OpenVINO IR(int4)로 변환한다.
# - WSL 안의 리눅스 프로그램은 Windows 스마트 앱 컨트롤 대상이 아니다.
# - 결과물(.xml/.bin)은 데이터 파일이므로 Windows의 OpenVINO GenAI가 그대로 읽는다.
# - 공용 runtime은 건드리지 않는다. 변환 환경은 WSL 홈(~/kl_convert)에만 만든다.
# 실행: wsl -d Ubuntu-24.04 -- bash "<이 파일 경로>"
set -uo pipefail

SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$SELF_DIR/.." && pwd)"
OUT_ROOT="$SELF_DIR"
LOG="$OUT_ROOT/convert.log"
STATUS="$OUT_ROOT/status.txt"
mkdir -p "$OUT_ROOT"
exec > >(tee -a "$LOG") 2>&1

step() { echo; echo "=== [$(date '+%H:%M:%S')] $* ==="; }
setstatus() { echo "$*" > "$STATUS"; }
setstatus "STATUS=RUNNING step=start"

step "환경"
uname -a; echo "nproc=$(nproc)"; free -g; df -h ~ | tail -1
echo "PROJ=$PROJ"

WORK="$HOME/kl_convert"; mkdir -p "$WORK"; cd "$WORK" || exit 1

step "uv 설치 확인"
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh || { setstatus "STATUS=FAIL step=uv"; exit 1; }
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version || { setstatus "STATUS=FAIL step=uv"; exit 1; }

step "가상환경"
setstatus "STATUS=RUNNING step=venv"
[ -d .venv ] || uv venv --python 3.11 .venv || { setstatus "STATUS=FAIL step=venv"; exit 1; }
PY="$WORK/.venv/bin/python"

step "패키지 설치 (Windows runtime과 같은 OpenVINO 2026.4 계열로 고정 시도)"
setstatus "STATUS=RUNNING step=packages"
OVV="${OVV:-2026.4}"
COMMON=(--python "$PY" --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cpu)
if ! uv pip install "${COMMON[@]}" torch "transformers>=4.57,<=4.57.6" accelerate huggingface_hub sentencepiece protobuf \
      "optimum-intel[openvino]" nncf "openvino==${OVV}.*" "openvino-tokenizers==${OVV}.*" "openvino-genai==${OVV}.*"; then
  echo "!!! ${OVV} 고정 설치 실패 → 버전 고정 없이 재시도 (Windows runtime과 호환되는지 나중에 반드시 확인)"
  uv pip install "${COMMON[@]}" torch "transformers>=4.57,<=4.57.6" accelerate huggingface_hub sentencepiece protobuf \
      "optimum-intel[openvino]" nncf openvino openvino-tokenizers openvino-genai \
    || { setstatus "STATUS=FAIL step=packages"; exit 1; }
fi
"$PY" - <<'EOF'
import importlib
for m in ["torch","transformers","optimum.intel","nncf","openvino","openvino_tokenizers","openvino_genai"]:
    try:
        mod=importlib.import_module(m); print(m, getattr(mod,"__version__","?"))
    except Exception as e:
        print(m, "IMPORT FAIL", e)
EOF

# 후보: (HF 저장소, 출력 폴더 이름, trust-remote-code 여부)
CANDIDATES=(
  "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct|EXAONE-3.5-2.4B-Instruct-int4-ov|1"
  "LGAI-EXAONE/EXAONE-4.0-1.2B|EXAONE-4.0-1.2B-int4-ov|0"
  "naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-1.5B|HyperCLOVAX-SEED-Text-Instruct-1.5B-int4-ov|1"
)

SUCCESS=""
for c in "${CANDIDATES[@]}"; do
  IFS='|' read -r REPO NAME TRC <<< "$c"
  OUTDIR="$WORK/out/$NAME"
  step "변환 시도: $REPO"
  setstatus "STATUS=RUNNING step=export model=$REPO"
  TRC_FLAG=(); [ "$TRC" = "1" ] && TRC_FLAG=(--trust-remote-code)
  if [ ! -f "$OUTDIR/openvino_model.xml" ]; then
    rm -rf "$OUTDIR"
    "$WORK/.venv/bin/optimum-cli" export openvino --model "$REPO" --task text-generation-with-past \
        --weight-format int4 --group-size 128 --ratio 1.0 "${TRC_FLAG[@]}" "$OUTDIR"
    rc=$?
    if [ $rc -ne 0 ] || [ ! -f "$OUTDIR/openvino_model.xml" ]; then
      echo "!!! 변환 실패: $REPO (rc=$rc)"; continue
    fi
  else
    echo "이미 변환됨: $OUTDIR"
  fi

  step "WSL CPU에서 한국어 생성 확인: $NAME"
  setstatus "STATUS=RUNNING step=sanity model=$REPO"
  if "$PY" - "$OUTDIR" <<'EOF'
import sys, re, openvino_genai as og
p = og.LLMPipeline(sys.argv[1], "CPU")
cfg = og.GenerationConfig(); cfg.max_new_tokens = 80; cfg.do_sample = False
qs = ["다음 두 문장 중 사내 보안 지침 문장으로 더 자연스러운 것의 번호만 답하세요.\n1) 관리자는 매주 금요일에 접근 권한 목록을 검토한다.\n2) 접근 권한 목록을 매주 금요일에 관리자는 검토한다.",
      "한 문장으로 답하세요: 비밀번호를 주기적으로 바꿔야 하는 이유는?"]
ok = True
for q in qs:
    try:
        out = p.generate(q, cfg)
    except Exception as e:
        print("GENERATE FAIL", e); ok = False; break
    txt = str(out)
    han = len(re.findall(r"[가-힣]", txt)); ratio = han / max(1, len(txt.strip()))
    print("Q:", q.splitlines()[0][:40], "\nA:", txt.strip()[:200], f"\n(한글 비율 {ratio:.2f})")
    if q.startswith("한 문장") and ratio < 0.3: ok = False
sys.exit(0 if ok else 3)
EOF
  then
    SUCCESS="$NAME"; break
  else
    echo "!!! 생성 확인 실패: $NAME"
  fi
done

if [ -z "$SUCCESS" ]; then
  setstatus "STATUS=FAIL step=all_candidates"
  echo "모든 후보 실패 → Windows에서 OpenVINO 공식 IR(gemma-2-9b-it-int4-ov 등)로 대체"
  exit 1
fi

step "Windows 쪽으로 복사"
DEST_BASE="$PROJ/../설치된 로컬 AI/models"
if [ ! -d "$DEST_BASE" ]; then DEST_BASE="$OUT_ROOT/models"; mkdir -p "$DEST_BASE"; fi
setstatus "STATUS=RUNNING step=copy"
rm -rf "$DEST_BASE/$SUCCESS"
cp -r "$WORK/out/$SUCCESS" "$DEST_BASE/" || { setstatus "STATUS=FAIL step=copy"; exit 1; }
du -sh "$DEST_BASE/$SUCCESS"
"$PY" -c "import openvino, openvino_genai; print('export openvino', openvino.__version__, 'genai', openvino_genai.__version__)"
setstatus "STATUS=SUCCESS model=$SUCCESS dest=$DEST_BASE/$SUCCESS"
step "완료: $SUCCESS → $DEST_BASE"
