#!/usr/bin/env bash
# Load a model at increasing num_ctx values and record what ollama actually allocated (context_length from /api/ps),
# memory and timings. Stops at the first failure or mismatch. Requires curl and jq on the host.
#
# Usage: ./scripts/test-contexts.sh MODEL [--ctx 4096,8192,32768,131072]
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."

model=""
ctx_arg=""
while (( $# )); do
    case "$1" in
        --ctx) ctx_arg=$2; shift 2 ;;
        -*) echo "unknown option: $1" >&2; exit 2 ;;
        *) model=$1; shift ;;
    esac
done
if [[ -z $model ]]; then
    echo "Usage: $0 MODEL [--ctx 4096,8192,32768,131072]"
    exit 1
fi

api_url="${OLLAMA_API_URL:-http://127.0.0.1:11434}"
results_file="results/contexts-$(echo "$model" | tr '/:' '_').jsonl"
mkdir -p results

echo "Pulling ${model}"
docker compose exec -T ollama ollama pull "$model"

if [[ -n $ctx_arg ]]; then
    IFS=',' read -r -a contexts <<< "$ctx_arg"
else
    contexts=(4096 8192 16384 32768 65536 131072)
fi

for num_ctx in "${contexts[@]}"; do
    printf '\nTesting %s with context %s\n' "$model" "$num_ctx"

    # Unload the previous allocation.
    curl -sS --connect-timeout 10 --max-time 60 "$api_url/api/generate" \
        -H 'Content-Type: application/json' \
        -d "$(jq -n --arg model "$model" '{model: $model, keep_alive: 0}')" >/dev/null || true
    sleep 3

    response_file="$(mktemp)"
    if ! http_code="$(
        curl -sS --connect-timeout 10 --max-time 1800 --speed-limit 1 --speed-time 120 \
            -o "$response_file" -w '%{http_code}' "$api_url/api/generate" \
            -H 'Content-Type: application/json' \
            -d "$(jq -n --arg model "$model" --argjson num_ctx "$num_ctx" '{
                model: $model,
                prompt: "Answer only OK.",
                stream: false,
                keep_alive: "10m",
                options: {num_ctx: $num_ctx, num_predict: 8, temperature: 0.1}
            }')"
    )"; then
        echo "curl failed at num_ctx=$num_ctx" >&2
        rm -f "$response_file"
        break
    fi

    if [[ $http_code -lt 200 || $http_code -ge 300 ]]; then
        echo "HTTP $http_code at num_ctx=$num_ctx" >&2
        cat "$response_file" >&2
        rm -f "$response_file"
        break
    fi

    state="$(curl -fsS --connect-timeout 10 --max-time 30 "$api_url/api/ps" |
        jq --arg model "$model" '.models[] | select(.name == $model)')"
    if [[ -z $state ]]; then
        echo "model not listed in /api/ps" >&2
        rm -f "$response_file"
        break
    fi

    actual_ctx="$(jq -r '.context_length' <<< "$state")"

    record="$(jq -n \
        --arg timestamp "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" \
        --arg model "$model" \
        --argjson requested_ctx "$num_ctx" \
        --argjson actual_ctx "$actual_ctx" \
        --slurpfile response "$response_file" \
        --argjson state "$state" \
        '{
            timestamp: $timestamp,
            model: $model,
            requested_ctx: $requested_ctx,
            actual_ctx: $actual_ctx,
            ctx_matches: ($actual_ctx == $requested_ctx),
            quantization: $state.details.quantization_level,
            total_bytes: $state.size,
            vram_bytes: $state.size_vram,
            load_duration_ns: $response[0].load_duration,
            prompt_eval_count: $response[0].prompt_eval_count,
            eval_count: $response[0].eval_count,
            response: $response[0].response
        }')"
    printf '%s\n' "$record" | tee -a "$results_file" | jq
    rm -f "$response_file"

    docker compose exec -T ollama ollama ps
    docker inspect --format 'status={{.State.Status}} oom_killed={{.State.OOMKilled}} restarts={{.RestartCount}}' ollama

    if [[ $actual_ctx -ne $num_ctx ]]; then
        echo "requested $num_ctx but ollama loaded $actual_ctx" >&2
        break
    fi

    if docker compose logs --since=5m ollama |
        grep -Eqi 'out of memory|oom|failed to allocate|cannot allocate|panic|fatal'; then
        echo "possible memory error in logs" >&2
        docker compose logs --since=5m ollama |
            grep -Ei 'out of memory|oom|failed to allocate|cannot allocate|panic|fatal'
        break
    fi
done
