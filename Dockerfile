# Official ollama image + a wrapper in place of llama-server so global flags can be injected through environment
# variables (see compose.yml).
ARG OLLAMA_VERSION=0.40.16
FROM ollama/ollama:${OLLAMA_VERSION}

ENV DEBIAN_FRONTEND=noninteractive
RUN apt update \
  && apt upgrade -y \
  && apt install --no-install-recommends -y mesa-vulkan-drivers wget \
  && apt purge -y --auto-remove -o APT::AutoRemove::RecommendsImportant=false \
  && apt clean \
  && rm -rf /var/lib/apt/lists/*

RUN mv /usr/lib/ollama/llama-server /usr/lib/ollama/llama-server.real
COPY --chmod=755 llama-server /usr/lib/ollama/llama-server
