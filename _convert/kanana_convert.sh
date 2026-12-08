#!/usr/bin/env bash
# Kanana-1.5-8B-instruct → OpenVINO int4 (convert_korean_llm.sh와 같은 설정: group 128, ratio 1.0).
# 기존 ~/kl_convert/.venv 사용, 결과만 공용 models로 복사. GPU 작업이 끝난 뒤 실행(메모리).
set -uo pipefail
SELF_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJ="$(cd "$SELF_DIR/.." && pwd)"
MODELS="$(cd "$PROJ/../설치된 로컬 AI/models" && pwd)"
LOG="$SELF_DIR/kanana_convert.log"; STATUS="$SELF_DIR/kanana_status.txt"
exec > >(tee -a "$LOG") 2>&1
echo "STATUS=RUNNING" > "$STATUS"
echo "=== $(date '+%H:%M:%S') start"; free -g
WORK="$HOME/kl_convert"; NAME="kanana-1.5-8b-instruct-int4-ov"; OUTDIR="$WORK/out/$NAME"
rm -rf "$OUTDIR"
"$WORK/.venv/bin/optimum-cli" export openvino --model kakaocorp/kanana-1.5-8b-instruct-2505 --task text-generation-with-past \
    --weight-format int4 --group-size 128 --ratio 1.0 "$OUTDIR"
rc=$?
if [ $rc -ne 0 ] || [ ! -f "$OUTDIR/openvino_model.xml" ]; then echo "STATUS=FAIL rc=$rc" > "$STATUS"; echo "!!! fail rc=$rc"; exit 1; fi
echo "=== $(date '+%H:%M:%S') 확인"
"$WORK/.venv/bin/python" - "$OUTDIR" <<'PY'
import sys, openvino_genai as g
p = g.LLMPipeline(sys.argv[1], "CPU")
t = p.get_tokenizer()
prompt = t.apply_chat_template([{"role": "user", "content": "한국의 수도는 어디인가요? 한 문장으로 답하세요."}], add_generation_prompt=True)
c = g.GenerationConfig(); c.max_new_tokens = 40; c.do_sample = False
print("SANITY:", p.generate(prompt, c))
PY
rm -rf "$MODELS/$NAME"; cp -r "$OUTDIR" "$MODELS/$NAME" && du -sh "$MODELS/$NAME"
echo "STATUS=SUCCESS $NAME" > "$STATUS"; echo "=== $(date '+%H:%M:%S') done"
