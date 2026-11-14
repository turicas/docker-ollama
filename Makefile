.DEFAULT_GOAL := help
COMPOSE ?= docker compose

ifeq ($(CI),true)
	COMPOSE_EXEC_FLAGS := -T
else
	COMPOSE_EXEC_FLAGS := -it
endif
COMPOSE_EXEC := $(COMPOSE) exec $(COMPOSE_EXEC_FLAGS)

.PHONY: bash build build-no-cache help logs restart start status stop

bash:                   # Open a Bash shell inside the ollama container
	$(COMPOSE_EXEC) ollama bash

build:                  # Build the ollama image with the latest base image
	$(COMPOSE) build --pull ollama

build-no-cache:          # Build the ollama image without cache, pulling the base image
	$(COMPOSE) build --pull --no-cache ollama

help:                   # List all make commands
	@awk -F ':.*#' '/^[a-zA-Z_-]+:.*?#/ { printf "\033[36m%-20s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST) | sort

logs:                   # Follow container logs with timestamps
	$(COMPOSE) logs -tf

restart:                # Recreate containers to apply image and Compose changes
	$(COMPOSE) up -d --force-recreate

start:                  # Start containers in the background (COMPOSE_PROFILES=ui enables Open WebUI)
	$(COMPOSE) up -d

status:                 # Show container status
	$(COMPOSE) ps

stop:                   # Stop and remove containers, including optional Open WebUI, keeping data
	$(COMPOSE) --profile ui down
