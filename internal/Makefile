ROOT_DIR := $(abspath $(dir $(lastword $(MAKEFILE_LIST)))/..)
compose_override_path = $(if $(filter /%,$(1)),$(1),$(ROOT_DIR)/$(1))
COMPOSE_OVERRIDE_ARG := $(if $(strip $(MATE_COMPOSE_OVERRIDE)),-f $(call compose_override_path,$(strip $(MATE_COMPOSE_OVERRIDE))))
PUBLIC_COMPOSE := docker compose --project-directory $(ROOT_DIR) -f $(ROOT_DIR)/compose.yaml
COMPOSE := $(PUBLIC_COMPOSE) -f $(ROOT_DIR)/internal/compose.override.yaml $(COMPOSE_OVERRIDE_ARG)
SERVICE := dev

export MATE_SOURCE_DIR ?= $(ROOT_DIR)
export MATE_USER_UID ?= $(shell id -u)
export MATE_USER_GID ?= $(shell id -g)
export MATE_INTERNAL_ARTIFACTS
export MATE_INTERNAL_MTCC_ARCHIVE ?= mtcc-x86_64-linux-gnu-ubuntu.tar.gz
export MATE_INTERNAL_MUSA_ASM_ARCHIVE ?= musa_asm.tar.gz
export MATE_DEV_BASE_IMAGE ?= mate-dev-base:local
export MATE_DEV_BASE_CONTEXT ?= docker-image://$(MATE_DEV_BASE_IMAGE)
export MATE_INTERNAL_BASE_IMAGE ?= mate-internal-base:local
export MATE_INTERNAL_BASE_CONTEXT ?= docker-image://$(MATE_INTERNAL_BASE_IMAGE)
export MATE_INTERNAL_DEV_IMAGE ?= mate-internal:uid-$(MATE_USER_UID)-gid-$(MATE_USER_GID)
export COMPOSE_PROJECT_NAME ?= mate-internal-$(MATE_USER_UID)

.PHONY: public-base-build ensure-public-base validate-internal-artifacts internal-base-build ensure-internal-base base-pull internal-base-pull user-build build up shell setup test lint config down

public-base-build:
	$(PUBLIC_COMPOSE) build dev-base

ensure-public-base:
	@if ! docker image inspect "$(MATE_DEV_BASE_IMAGE)" >/dev/null 2>&1; then \
		$(MAKE) public-base-build; \
	fi

validate-internal-artifacts:
	@set -eu; \
	artifacts="$${MATE_INTERNAL_ARTIFACTS:-}"; \
	if [ -z "$${artifacts}" ]; then \
		echo "MATE_INTERNAL_ARTIFACTS must point to the private artifact directory" >&2; \
		exit 2; \
	fi; \
	if [ ! -d "$${artifacts}" ]; then \
		echo "Internal artifact directory does not exist: $${artifacts}" >&2; \
		exit 2; \
	fi; \
	for archive_name in "$${MATE_INTERNAL_MTCC_ARCHIVE}" "$${MATE_INTERNAL_MUSA_ASM_ARCHIVE}"; do \
		case "$${archive_name}" in \
			""|.|..|*/*|*\\*) \
				echo "Internal archive names must be safe basenames" >&2; \
				exit 2; \
				;; \
		esac; \
		if [ ! -f "$${artifacts}/$${archive_name}" ]; then \
			echo "Missing internal artifact: $${artifacts}/$${archive_name}" >&2; \
			exit 2; \
		fi; \
	done

internal-base-build: validate-internal-artifacts ensure-public-base
	$(COMPOSE) build internal-base

base-pull:
	docker pull "$(MATE_DEV_BASE_IMAGE)"

internal-base-pull:
	docker pull "$(MATE_INTERNAL_BASE_IMAGE)"

ensure-internal-base:
	@if ! docker image inspect "$(MATE_INTERNAL_BASE_IMAGE)" >/dev/null 2>&1; then \
		$(MAKE) internal-base-build; \
	fi

user-build: ensure-internal-base
	$(COMPOSE) build $(SERVICE)

build: internal-base-build
	$(MAKE) user-build

up:
	@if ! docker image inspect "$(MATE_INTERNAL_DEV_IMAGE)" >/dev/null 2>&1; then \
		$(MAKE) user-build; \
	fi
	$(COMPOSE) up --detach --no-build $(SERVICE)

shell: up
	$(COMPOSE) exec $(SERVICE) zsh

setup: up
	$(COMPOSE) exec $(SERVICE) bash -lc \
		'git submodule update --init --recursive && \
		python -m pip install --no-build-isolation --no-deps -e . -v'

test: up
	$(COMPOSE) exec $(SERVICE) pytest tests/

lint: up
	$(COMPOSE) exec $(SERVICE) pre-commit run -a

config:
	$(COMPOSE) config

down:
	$(COMPOSE) down
