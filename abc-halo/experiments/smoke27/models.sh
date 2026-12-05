# One table of the model-specific settings for image SFT, serving and eval (sourced by run.sh).
# model_spec KEY sets: HUB REV (pinned hub revision), TEMPLATE (checkout path, trained and served), MARKER, EOS, PAD,
# ATTN, TARGETS (LoRA), PARSER (vLLM reasoning parser, empty = none), MEM (vLLM memory share), SERVE (extra vLLM
# flags the model needs on one H100).
# model_config KEY BASE OUT [key=value ...] writes BASE (abc-halo/configs/sft-image-lora.yaml) with that model's keys.
model_spec() {
    MARKER=$'<|im_start|>assistant\n' EOS='<|im_end|>' PAD='<|endoftext|>' ATTN=flash_attention_2 PARSER=qwen3
    TARGETS=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj MEM=0.85 SERVE=''
    TEMPLATE=jinja-templates/qwen3/qwen3.5-native.jinja
    case "$1" in
    qwen35-9b)  HUB=Qwen/Qwen3.5-9B;  REV=c202236235762e1c871ad0ccb60c8ee5ba337b9a ;;
    qwen38-27b) HUB=Qwen/Qwen3.8-27B; REV=37561816e66b5b9153b1b64c10968c18c1e6f4a0; MEM=0.92
        # Its linear-attention layers take one Mamba cache block per sequence: 357 fit on one H100 at 0.92.
        SERVE='--max-num-seqs 256' ;;
    gemma4-26b) HUB=google/gemma-4-26B-A4B-it; REV=4d7ae4984b7db7de8f8457170b3f1a419ee76d52
        # Hub template + the empty thought block on every model turn (thinking off): train = serve render.
        TEMPLATE=abc-halo/templates/gemma4-image-nothink.jinja
        MARKER=$'<|turn>model\n' EOS='<turn|>' PAD='<pad>' ATTN=sdpa PARSER='' MEM=0.90
        # Plain PEFT cannot adapt the fused experts (EP grouped adapters only): attention + each layer's dense MLP.
        TARGETS=q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj ;;
    *) echo "unknown model key $1" >&2; return 2 ;;
    esac
}

model_config() {  # model_config KEY BASE OUT [key=value ...]: BASE with the model's keys (and any extra) set, written to OUT
    model_spec "$1" || return 2
    local base="$2" out="$3"
    shift 3
    python3 - "$base" "$out" "model_name_or_path=$HUB" "model_revision=$REV" "chat_template=$TEMPLATE" \
        "attn_implementation=$ATTN" "assistant_message_template=$MARKER" "eos_token=$EOS" "pad_token=$PAD" \
        "lora_target_modules=[${TARGETS//,/, }]" "$@" <<'PY'
import json, re, sys
src, dst, *pairs = sys.argv[1:]
text = open(src).read()
for pair in pairs:
    key, value = pair.split("=", 1)
    if "\n" in value or value.startswith("<"):
        value = json.dumps(value)  # a YAML double-quoted string; JSON escapes are YAML escapes
    if key == "dataset":
        text, n = re.subn(r"^dataset:\n(- .*\n)+", f"dataset:\n- {value}\n", text, flags=re.M)
    else:
        text, n = re.subn(rf"^{key}:.*$", f"{key}: {value}".replace("\\", "\\\\"), text, flags=re.M)
    assert n == 1, f"{key} not in {src}"
open(dst, "w").write(text)
PY
}
