#!/usr/bin/env bash
# The engine accepts any model ID and only listens on loopback.
set -euo pipefail
invalid() { echo "Invalid setting: $1" >&2; exit 2; }
bounded_integer() {
    local val="${!1}"
    if [[ ! "$val" =~ ^(0|[1-9][0-9]{0,7})$ ]] || (( val < $2 || val > $3 )); then invalid "$1"; fi
}
bounded_integer PORT 1 65535
bounded_integer CONTEXT 256 131072
bounded_integer PARALLEL 1 4
bounded_integer PREFILL_CHUNK 8 4096
case "$N2_PREFILL" in exact|tensor) ;; *) invalid N2_PREFILL ;; esac
bounded_integer N2_TC_MIN 0 131072
bounded_integer N2_PACK_DRAFT 0 1
case "$N2_MMA" in 0|16|32) ;; *) invalid N2_MMA ;; esac
case "$N2_GROUP" in 0|2|4|8) ;; *) invalid N2_GROUP ;; esac
bounded_integer N2_BATCH 0 1
bounded_integer N2_WAIT_US 0 50000
bounded_integer DRAFT_MAX 1 7
bounded_integer DRAFT_CONF 0 100
bounded_integer TOP_K 0 200704
[[ "$TEMP" =~ ^[0-9]+([.][0-9]+)?$ ]] || invalid TEMP
[[ "$TOP_P" =~ ^(1([.]0+)?|0[.][0-9]*[1-9][0-9]*)$ ]] || invalid TOP_P
case "$ENABLE_THINKING" in
    off|false|0) effort=none ;;
    on|true|1)
        case "$REASONING_EFFORT" in
            minimal|low|medium|high|xhigh|max) effort="$REASONING_EFFORT" ;;
            *) invalid REASONING_EFFORT ;;
        esac ;;
    *) invalid ENABLE_THINKING ;;
esac
files=(neutrino-2-mac.weights tokenizer.json)
spec_args=()
case "$SPEC" in
    none) ;;
    draft)
        files+=(neutrino-2-draft-mac-v4.weights)
        spec_args=(--draft /models/neutrino-2-draft-mac-v4.weights --draft-max "$DRAFT_MAX" --draft-conf "$DRAFT_CONF")
        ;;
    *) invalid SPEC ;;
esac
for f in "${files[@]}"; do
    [[ -s "/models/$f" ]] || { echo "Missing model file: $f" >&2; exit 3; }
done
echo "Neutrino-2 GB10 127.0.0.1:$PORT FP16 KV context=$CONTEXT slots=$PARALLEL chunk=$PREFILL_CHUNK prefill=$N2_PREFILL min=$N2_TC_MIN effort=$effort spec=$SPEC mma=$N2_MMA group=$N2_GROUP batch=$N2_BATCH pack_draft=$N2_PACK_DRAFT wait_us=$N2_WAIT_US"
exec neutrino2 --serve --no-browser --weights /models/neutrino-2-mac.weights --tokenizer /models/tokenizer.json \
    --kv fp16 --ctx "$CONTEXT" --port "$PORT" --parallel "$PARALLEL" --prefill-chunk "$PREFILL_CHUNK" \
    --effort "$effort" --temp "$TEMP" --top-p "$TOP_P" --top-k "$TOP_K" "${spec_args[@]}"
