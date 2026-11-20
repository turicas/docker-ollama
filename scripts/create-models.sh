#!/usr/bin/env bash
# The model variants used on this machine (Ryzen 8745HS / Radeon 780M, 32 GB unified RAM, ~24 GB visible to Vulkan).
# Naming: <family>:<size>-q<level>-<ctx>k; short aliases point at the default variant.
# Idempotent; re-run after edits.
#
# Speculative decoding:
#   - external DRAFT (Gemma 4 12B): passed explicitly below
#   - embedded MTP (Qwen3.8 quants >= UD-Q2_K_XL): ollama enables draft-mtp by itself when the GGUF has
#     nextn_predict_layers > 0
#   - everything else: ngram-mod from LLAMA_ARG_SPEC_TYPE in compose.yml

set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
CREATE_MODEL_SH="/root/scripts/create-model.sh"
DRAFTS_PATH="/models/drafts"
OLLAMA="/usr/bin/ollama"

create_model() { $CREATE_MODEL_SH "$@"; }

# MODEL: Gemma 4 12B (vision + audio) QAT Q4_0 (6.9 GB) and Q8_0 (~12.7 GB)
# Q4_0 (measured with MTP drafter n=3): 30 tok/s code, 22 prose (10.6 without).
# num_batch 1120 = LLAMA_SERVER_GEMMA4_IMAGE_TOKENS (encoder is non-causal, ubatch must hold the whole image).
# Do not raise num_batch to 2048: it hit the amdgpu job timeout at ~47k tokens of prefill.
# 128k: ~25 min to fill at ~85 tok/s prefill, decode ~14 tok/s when full.
gemma4_12b="hf.co/unsloth/gemma-4-12B-it-qat-GGUF:UD-Q4_K_XL"
gemma4_12b_draft="mtp-gemma-4-12B-it.gguf"
if [[ ! -f ${DRAFTS_PATH}/$gemma4_12b_draft ]]; then
    echo "== downloading ${DRAFTS_PATH}/$gemma4_12b_draft"
    mkdir -p "$DRAFTS_PATH"
    downloadFilename="${DRAFTS_PATH}/$gemma4_12b_draft"
    draftUrl="https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF/resolve/main/$gemma4_12b_draft"
    wget --timeout=30 --tries=3 -O "$downloadFilename" "$draftUrl" || { rm -f "$downloadFilename"; exit 1; }
fi
create_model \
  gemma4:12b-q4-32k \
  "$gemma4_12b" \
  --ctx 32768 \
  --batch 1120 \
  --draft "$gemma4_12b_draft" \
  --draft-tokens 3
create_model \
  gemma4:12b-q4-128k \
  "$gemma4_12b" \
  --ctx 131072 \
  --batch 1120 \
  --draft "$gemma4_12b_draft" \
  --draft-tokens 3
$OLLAMA rm "$gemma4_12b" # Remove the remote tag
create_model \
  gemma4:12b-q8-32k \
  hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0 \
  --ctx 32768 \
  --batch 1120 \
  --draft "$gemma4_12b_draft" \
  --draft-tokens 3
$OLLAMA rm "hf.co/unsloth/gemma-4-12b-it-GGUF:Q8_0" # Remove the remote tag


# MODEL: Qwen3.8 27B (dense, vision, 256k, Apache-2.0), UD-Q3_K_XL (13.1 GB) and UD-Q4_K_XL (17.6 GB).
# KV cache is small, long context is cheap.
# MTP is embedded in these quants (removed only below UD-Q2_K_XL) - ollama enables draft-mtp automatically.
# Qwen3.8 defaults to very long thinking: set think=false or a low reasoning effort in the client for interactive use.
create_model \
  qwen3.8:27b-q3-32k \
  hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL \
  --ctx 32768 \
  --draft-tokens 3
create_model \
  qwen3.8:27b-q4-32k \
  hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL \
  --ctx 32768 \
  --draft-tokens 3
$OLLAMA rm "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL" # Remove the remote tag
$OLLAMA rm "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL" # Remove the remote tag


# MODEL: LFM2.5-8B-A1B: arch lfm2moe (32 experts, 1B active), no MTP -> ngram-mod
create_model \
  lfm2.5:8b-a1b-q5-32k \
  hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q5_K_M \
  --ctx 32768
$OLLAMA rm "hf.co/LiquidAI/LFM2.5-8B-A1B-GGUF:Q5_K_M" # Remove the remote tag

# MODEL: Ornith 1.5 9B: arch qwen35 (Qwen3.5-9B fine-tune), embedded MTP (nextn_predict_layers=1)
create_model \
  ornith1.5:9b-q8-32k \
  hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q8_0 \
  --ctx 32768 \
  --draft-tokens 3
$OLLAMA rm "hf.co/ornith-ai/Ornith-1.5-9B-GGUF:Q8_0" # Remove the remote tag

# MODEL: Maritaca S5-nano: arch qwen35 (4.3B, hybrid SSM/attention, vision, 256k, Apache-2.0), Q8_0 (4.6 GB) + mmproj
# (0.7 GB, pulled automatically). Embedded MTP (nextn_predict_layers=1) - ollama enables draft-mtp automatically.
# RENDERER/PARSER qwen3.5: ollama only auto-detects them for gemma4/laguna/nemotron GGUFs; without them the thinking
# leaks into the response (with a literal </think>). The GGUF template is the stock Qwen3.5 one.
# presence_penalty 1.5 is recommended by the model card and absent from generation_config.
# Only 8/32 layers are full attention: KV q8_0 ~20 KB/token (~2.5 GB at 128k), long context is cheap in memory.
quants="Q8_0 Q4_K_M"
for quant in $quants; do
  s5nanoUrl="hf.co/maritaca-ai/S5-nano-GGUF:${quant}"
  for ctx in 32 64 128 256; do
    quantSlug=$(echo ${quant%%_*} | tr A-Z a-z)
    create_model \
      "s5-nano:4b-${quantSlug}-${ctx}k" \
      "$s5nanoUrl" \
      --ctx $(( ctx * 1024 )) \
      --draft-tokens 3 \
      --renderer qwen3.5 \
      --parser qwen3.5 \
      --param presence_penalty=1.5
  done
done
for quant in $quants; do
  s5nanoUrl="hf.co/maritaca-ai/S5-nano-GGUF:${quant}"
  $OLLAMA rm "$s5nanoUrl" # Remove the remote tag
done

$OLLAMA list
