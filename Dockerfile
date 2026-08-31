# Official ollama image + a wrapper in place of llama-server so global flags can be injected through environment
# variables (see compose.yaml).
ARG OLLAMA_VERSION=0.33.2
FROM ollama/ollama:${OLLAMA_VERSION}

RUN mv /usr/lib/ollama/llama-server /usr/lib/ollama/llama-server.real
COPY --chmod=755 llama-server /usr/lib/ollama/llama-server
