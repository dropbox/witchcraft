SHELL := /bin/bash
PATH := $(HOME)/.cargo/bin:$(HOME)/.local/bin:/usr/local/cuda/bin:$(PATH)
export PATH
.DEFAULT_GOAL := build

# Auto-detect platform and architecture
UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Linux)
  NVCC := $(or $(shell which nvcc 2>/dev/null),$(wildcard /usr/local/cuda/bin/nvcc),$(wildcard /opt/cuda/bin/nvcc))
endif

# cudarc (pulled in by candle's `cuda` feature) panics when the installed CUDA
# toolkit is newer than the versions it knows about, e.g. `Unsupported cuda
# toolkit version: 13.5`. Newer minor releases keep the same API surface, so pin
# cudarc to the newest toolkit version it supports in the same major series.
# The logic lives in scripts/pin_cuda_version.sh: GNU Make 3.81 chokes on nested
# $(...) refs inside a long $(shell ...) (bogus "unterminated call to function
# 'shell'" from its expansion-buffer bug), so the call must stay short.
CUDARC_MAX_MAJOR ?= 13
CUDARC_MAX_MINOR ?= 4
CUDA_TOOLKIT_VERSION := $(shell $(or $(NVCC),nvcc) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n 1)
CUDARC_CUDA_VERSION ?= $(shell ./scripts/pin_cuda_version.sh '$(CUDA_TOOLKIT_VERSION)' '$(CUDARC_MAX_MAJOR)' '$(CUDARC_MAX_MINOR)')
ifneq ($(strip $(CUDARC_CUDA_VERSION)),)
  export CUDARC_CUDA_VERSION
endif

ENCODER ?= mobileclip2-modernbert-quantized
NESO_DIR ?= ../neso
NESO_PYTHON ?= $(NESO_DIR)/env/bin/python
#ENCODER ?= modernbert
#ENCODER ?= t5-quantized

# Determine features and flags based on platform
ifeq ($(UNAME_S),Darwin)
  ifeq ($(UNAME_M),arm64)
    # Apple Silicon: Metal GPU + Accelerate BLAS
    CLI_FEATURES := $(ENCODER),neso-metal,progress,sqlite
    MOBILECLIP2_CLI_FEATURES := mobileclip2,neso-metal,progress,sqlite
    CAPI_FEATURES := $(ENCODER),neso-metal,capi-embed-cache
    NAPI_FEATURES := $(ENCODER),neso-metal,napi
    PYTHON_FEATURES := $(ENCODER),neso-metal,python
    RUSTFLAGS_EXTRA :=
    TARGET := aarch64-apple-darwin
  else
    # Intel Mac: Neso-generated Metal kernels (scalar Metal 2.4 fallback)
    CLI_FEATURES := $(ENCODER),neso-metal,fbgemm,hybrid-dequant,progress,sqlite
    MOBILECLIP2_CLI_FEATURES := mobileclip2,neso-metal,progress,sqlite
    CAPI_FEATURES := $(ENCODER),neso-metal,capi-embed-cache
    NAPI_FEATURES := $(ENCODER),neso-metal,napi
    PYTHON_FEATURES := $(ENCODER),neso-metal,python
    RUSTFLAGS_EXTRA := -C target-feature=+avx2,+fma
    TARGET := x86_64-apple-darwin
  endif
else ifeq ($(UNAME_S),Linux)
  ifneq ($(NVCC),)
    CLI_FEATURES := $(ENCODER),cuda,hybrid-dequant,progress,sqlite
    MOBILECLIP2_CLI_FEATURES := mobileclip2,cuda,progress,sqlite
    CAPI_FEATURES := $(ENCODER),cuda,hybrid-dequant,capi-embed-cache
    NAPI_FEATURES := $(ENCODER),cuda,hybrid-dequant,napi
    PYTHON_FEATURES := $(ENCODER),cuda,hybrid-dequant,python
  else ifeq ($(UNAME_M),aarch64)
    # Linux ARM (Graviton, Pi, Ampere): fbgemm/hybrid-dequant are x86-only
    CLI_FEATURES := $(ENCODER),progress,sqlite
    MOBILECLIP2_CLI_FEATURES := mobileclip2,progress
    CAPI_FEATURES := $(ENCODER),capi-embed-cache
    NAPI_FEATURES := $(ENCODER),napi
    PYTHON_FEATURES := $(ENCODER),python
  else
    # Linux x86_64 CPU-only
    CLI_FEATURES := $(ENCODER),fbgemm,hybrid-dequant,progress,sqlite
    MOBILECLIP2_CLI_FEATURES := mobileclip2,progress
    CAPI_FEATURES := $(ENCODER),fbgemm,hybrid-dequant,capi-embed-cache
    NAPI_FEATURES := $(ENCODER),fbgemm,hybrid-dequant,napi
    PYTHON_FEATURES := $(ENCODER),fbgemm,hybrid-dequant,python
  endif
  RUSTFLAGS_EXTRA :=
  TARGET :=
endif

# Pickbrain always uses the SQLite-backed document store.
PICKBRAIN_FEATURES := $(CLI_FEATURES),sqlite,embed-assets

# Binary path
ifdef TARGET
  CLI_BIN := target/$(TARGET)/release/warp-cli
  PICKBRAIN_BIN := target/$(TARGET)/release/examples/pickbrain
  BUILD_TARGET := --target $(TARGET)
else
  CLI_BIN := target/release/warp-cli
  PICKBRAIN_BIN := target/release/examples/pickbrain
  BUILD_TARGET :=
endif

EXTRA_FEATURES :=
comma := ,
export RUSTFLAGS += $(RUSTFLAGS_EXTRA)
BEIR_CACHE ?= .cache/beir
RUSTFMT_RS_FILES := $(shell git ls-files '*.rs' \
	':!build.rs' \
	':!src/main.rs' \
	':!src/db.rs' \
	':!src/histogram.rs' \
	':!src/napi.rs' \
	':!src/python.rs' \
	':!src/sql*.rs' \
	':!examples/**' \
	':!tools/**' \
	':!crates/**') tools/quantize/src/main.rs

VENV_DIR := $(abspath env)
PYTHON_BIN := $(VENV_DIR)/bin/python
MATURIN := $(VENV_DIR)/bin/maturin
PYTEST := $(VENV_DIR)/bin/pytest
PYTHON_TEST_ARGS ?= python/test_witchcraft.py

ifeq ($(UNAME_S),Darwin)
  CAPI_LIB := target/release/libwitchcraft.dylib
else ifeq ($(UNAME_S),Linux)
  CAPI_LIB := target/release/libwitchcraft.so
else
  CAPI_LIB := target/release/witchcraft.dll
endif

# === Prerequisites ===

prereqs:
	@missing=0; \
	for tool in uv cargo rustc; do \
		if ! command -v $$tool >/dev/null 2>&1; then \
			echo "missing required tool: $$tool" >&2; \
			missing=1; \
		fi; \
	done; \
	if [ $$missing -ne 0 ]; then \
		echo "Install uv and the Rust toolchain, then rerun make." >&2; \
		exit 1; \
	fi

# === Python environment ===

env/pyvenv.cfg: | prereqs
	uv venv env

env/bin/transformers: env/pyvenv.cfg requirements.txt | prereqs
	uv pip install --python $(PYTHON_BIN) -r requirements.txt

python-build-deps: env/pyvenv.cfg | prereqs
	uv pip install --python $(PYTHON_BIN) maturin

# === Assets / weights ===

assets:
	mkdir -p assets

assets/xtr-config.json assets/xtr-tokenizer.json xtr.safetensors: env/bin/transformers | assets
	$(PYTHON_BIN) downloadweights.py

assets/xtr.gguf: xtr.safetensors | assets prereqs
	cargo run -p quantize xtr.safetensors assets/xtr.gguf

MODERNBERT_RELEASE := https://github.com/dropbox/witchcraft/releases/download/modernbert-96d-gated-v1

assets/modernbert-assets.tar.gz: | assets
	curl --fail --location --output $@.tmp $(MODERNBERT_RELEASE)/$(notdir $@)
	mv $@.tmp $@

assets/modernbert-config.json assets/modernbert-tokenizer.json assets/modernbert.safetensors assets/LICENSE assets/LICENSE.granite assets/NOTICE assets/SHA256SUMS: | assets/modernbert-assets.tar.gz
	tar -xzf assets/modernbert-assets.tar.gz -C assets $(notdir $@)

assets/modernbert.gguf: assets/modernbert.safetensors | assets prereqs
	cargo run -p quantize --release -- assets/modernbert.safetensors assets/modernbert.gguf

modernbert-assets: assets/modernbert-config.json assets/modernbert-tokenizer.json assets/modernbert.safetensors assets/LICENSE assets/LICENSE.granite assets/NOTICE assets/SHA256SUMS

modernbert-quantized-assets: assets/modernbert-config.json assets/modernbert-tokenizer.json assets/modernbert.gguf assets/LICENSE assets/LICENSE.granite assets/NOTICE assets/SHA256SUMS

mobileclip2-stock-assets: env/bin/transformers | assets
	@if [ ! -f assets/mobileclip2-config.json ] || [ ! -f assets/mobileclip2-tokenizer.json ] || [ ! -f assets/mobileclip2-stock.safetensors ]; then \
		$(PYTHON_BIN) scripts/download_mobileclip2.py; \
	fi

mobileclip2-assets: mobileclip2-stock-assets
	@test -f assets/mobileclip2.safetensors || cp assets/mobileclip2-stock.safetensors assets/mobileclip2.safetensors

mobileclip2-xtr-assets: mobileclip2-stock-assets
	@test -f assets/mobileclip2.safetensors || (echo "missing fine-tuned assets/mobileclip2.safetensors" >&2; exit 1)
	@test -f assets/mobileclip2-xtr.safetensors || (echo "missing assets/mobileclip2-xtr.safetensors; run scripts/export_mobileclip2_xtr.py <checkpoint> assets/mobileclip2-xtr.safetensors" >&2; exit 1)

assets/mobileclip2.gguf: assets/mobileclip2.safetensors | assets prereqs
	cargo run -p quantize --release -- --prefix visual.trunk. assets/mobileclip2.safetensors assets/mobileclip2.gguf

assets/mobileclip2-xtr.gguf: assets/mobileclip2-xtr.safetensors | assets prereqs
	cargo run -p quantize --release -- assets/mobileclip2-xtr.safetensors assets/mobileclip2-xtr.gguf

mobileclip2-xtr-quantized-assets: \
	modernbert-quantized-assets \
	mobileclip2-xtr-assets \
	assets/mobileclip2.gguf \
	assets/mobileclip2-xtr.gguf

geotag-assets: env/pyvenv.cfg | assets
	$(PYTHON_BIN) scripts/download_geotag_assets.py

ifeq ($(ENCODER),modernbert)
DOWNLOAD_TARGETS := modernbert-assets
else ifeq ($(ENCODER),modernbert-quantized)
DOWNLOAD_TARGETS := modernbert-quantized-assets
else ifeq ($(ENCODER),mobileclip2)
DOWNLOAD_TARGETS := mobileclip2-assets
else ifeq ($(ENCODER),mobileclip2-modernbert)
DOWNLOAD_TARGETS := modernbert-assets mobileclip2-xtr-assets
else ifeq ($(ENCODER),mobileclip2-modernbert-quantized)
DOWNLOAD_TARGETS := mobileclip2-xtr-quantized-assets
else
DOWNLOAD_TARGETS := assets assets/xtr-config.json assets/xtr-tokenizer.json assets/xtr.gguf
endif

download: prereqs $(DOWNLOAD_TARGETS)

# === Build targets ===

neso-kernels-metal: neso-kernels-metal-nosimd

neso-kernels-metal-nosimd:
	@if test -x "$(NESO_PYTHON)"; then \
		NESO_DIR="$(abspath $(NESO_DIR))" "$(NESO_PYTHON)" kernels/build.py metal_nosimd; \
	else \
		test -s kernels/out/kernels_metal_nosimd.tar.zst && echo "Using cached Neso Metal kernels"; \
	fi

neso-kernels-hlsl:
	@if test -x "$(NESO_PYTHON)"; then \
		NESO_DIR="$(abspath $(NESO_DIR))" "$(NESO_PYTHON)" kernels/build.py hlsl; \
	else \
		test -s kernels/out/kernels_dxil.tar.zst && echo "Using cached Neso DXIL kernels"; \
	fi

fmt:
	rustup run nightly rustfmt --color=never --unstable-features --skip-children --edition=2021 -- $(RUSTFMT_RS_FILES)

build: warp-cli dylib

buildemb: EXTRA_FEATURES += embed-assets
buildemb: warp-cli

warp-cli: prereqs download
	cargo build --release $(BUILD_TARGET) --features $(CLI_FEATURES)$(if $(EXTRA_FEATURES),$(comma)$(EXTRA_FEATURES)) --bin warp-cli
	ln -sf $(CLI_BIN) ./warp-cli

dylib: prereqs download
	cargo build --release --features $(CAPI_FEATURES)$(if $(EXTRA_FEATURES),$(comma)$(EXTRA_FEATURES)) --lib
	ln -sf $(CAPI_LIB) ./$(notdir $(CAPI_LIB))

pickbrain: prereqs download
	cargo build --release $(BUILD_TARGET) --features $(PICKBRAIN_FEATURES) --example pickbrain
	ln -sf $(PICKBRAIN_BIN) ./pickbrain

pickbrain-test: pickbrain
	cargo test --release $(BUILD_TARGET) --features $(PICKBRAIN_FEATURES) --example pickbrain
	python3 examples/pickbrain/mcp_test.py ./pickbrain

# Delegate to the binary; `pickbrain install` also works outside the Makefile
# (Homebrew builds run it in post_install or users run it directly).
pickbrain-install: pickbrain
	$(PICKBRAIN_BIN) install

macintel: prereqs neso-kernels-metal-nosimd download
	RUSTFLAGS='-C target-cpu=haswell' cargo build --release --target x86_64-apple-darwin --features $(ENCODER),neso-metal,fbgemm,hybrid-dequant,progress,sqlite

winintel: prereqs neso-kernels-hlsl download
	RUSTFLAGS='-C target-feature=+avx2' cargo xwin build --release --target x86_64-pc-windows-msvc --features $(ENCODER),neso-d3d12,progress,sqlite

win: winintel

ifdef TARGET
  LIB_BIN := target/$(TARGET)/release/libwitchcraft.dylib
else
  LIB_BIN := target/release/libwitchcraft.dylib
endif

module: prereqs neso-kernels-metal neso-kernels-metal-nosimd download
	cargo build --release --target aarch64-apple-darwin --features $(ENCODER),neso-metal,napi
	cargo build --release --target x86_64-apple-darwin --features $(ENCODER),neso-metal,napi
	lipo -create target/aarch64-apple-darwin/release/libwitchcraft.dylib target/x86_64-apple-darwin/release/libwitchcraft.dylib -output target/release/warp-macos-universal.node
	ln -sf target/release/warp-macos-universal.node warp.node

test: prereqs download pickbrain-test
	RUST_LOG=debug cargo llvm-cov nextest --release --features napi,$(CLI_FEATURES) --lcov --output-path lcov.info

#genhtml lcov.info

bench: prereqs
	cargo run -p modernbert-bench --release --features hybrid-dequant,cuda

mobileclip2-bench: prereqs mobileclip2-assets
	@test -n "$(IMAGE)" || (echo "usage: make mobileclip2-bench IMAGE=path/to/image [ITERS=25] [WARMUP=5] [PROFILE=1]" >&2; exit 1)
	@if [ -n "$(ITERS)" ]; then export WARP_BENCH_ITERS="$(ITERS)"; fi; \
	if [ -n "$(WARMUP)" ]; then export WARP_BENCH_WARMUP="$(WARMUP)"; fi; \
	profile_arg=""; \
	if [ "$(PROFILE)" = "1" ] || [ "$(PROFILE)" = "true" ] || [ "$(PROFILE)" = "yes" ] || [ "$(PROFILE)" = "on" ]; then profile_arg="profile"; fi; \
	cargo run --release $(BUILD_TARGET) --no-default-features --features $(MOBILECLIP2_CLI_FEATURES) --bin warp-cli -- benchimage "$(IMAGE)" $$profile_arg

mobileclip2-xtr: prereqs download
	cargo build --release $(BUILD_TARGET) --features $(CLI_FEATURES),mobileclip2 --bin warp-cli
	ln -sf $(CLI_BIN) ./warp-cli

%: %.zst
	zstd -dk $<

TRECCOVID_FILES := \
	datasets/treccovid.tsv \
	testset/treccovid/collection_map.json \
	testset/treccovid/qrels.test.json \
	testset/treccovid/questions.test.tsv
TRECCOVID_STAMP := .make-stamps/treccovid-data

$(TRECCOVID_STAMP): scripts/prepare_beir_dataset.py env/pyvenv.cfg | prereqs
	mkdir -p $(dir $@)
	env/bin/python scripts/prepare_beir_dataset.py trec-covid --output-name treccovid --cache-dir $(BEIR_CACHE)
	touch $@

$(TRECCOVID_FILES): $(TRECCOVID_STAMP)
	@if [ ! -f "$@" ]; then \
		rm -f "$(TRECCOVID_STAMP)"; \
		$(MAKE) "$(TRECCOVID_STAMP)"; \
	fi

treccovid-files: $(TRECCOVID_FILES)

treccovid-testset: \
	testset/treccovid/collection_map.json \
	testset/treccovid/qrels.test.json \
	testset/treccovid/questions.test.tsv

FINANCEBENCH_FILES := \
	datasets/financebench.tsv \
	testset/financebench/collection_map.json \
	testset/financebench/qrels.test.json \
	testset/financebench/questions.test.tsv
FINANCEBENCH_STAMP := .make-stamps/financebench-data

.make-stamps/financebench-python: requirements.txt env/pyvenv.cfg | prereqs
	mkdir -p $(dir $@)
	uv pip install --python $(PYTHON_BIN) -r requirements.txt
	touch $@

$(FINANCEBENCH_STAMP): scripts/prepare_financebench_dataset.py scripts/prepare_beir_dataset.py .make-stamps/financebench-python | prereqs
	mkdir -p $(dir $@)
	$(PYTHON_BIN) scripts/prepare_financebench_dataset.py
	touch $@

$(FINANCEBENCH_FILES): $(FINANCEBENCH_STAMP)
	@if [ ! -f "$@" ]; then \
		rm -f "$(FINANCEBENCH_STAMP)"; \
		$(MAKE) "$(FINANCEBENCH_STAMP)"; \
	fi

financebench-files: $(FINANCEBENCH_FILES)

financebench-testset: \
	testset/financebench/collection_map.json \
	testset/financebench/qrels.test.json \
	testset/financebench/questions.test.tsv

financebench: prereqs datasets/financebench.tsv
	$(MAKE) warp-cli EXTRA_FEATURES=deterministic
	rm -rf mydb.sqlite*
	$(CLI_BIN) readcsv datasets/financebench.tsv
	$(CLI_BIN) embed
	$(CLI_BIN) index

nfcorpus: prereqs datasets/nfcorpus.tsv
	make warp-cli EXTRA_FEATURES=deterministic
	rm -rf mydb.sqlite*
	$(CLI_BIN) readcsv datasets/nfcorpus.tsv
	$(CLI_BIN) embed
	$(CLI_BIN) index

treccovid: prereqs datasets/treccovid.tsv
	make warp-cli EXTRA_FEATURES=deterministic
	rm -rf mydb.sqlite*
	$(CLI_BIN) readcsv datasets/treccovid.tsv
	$(CLI_BIN) embed
	$(CLI_BIN) index

trec-score:
	cargo build --release -p trec-score

nfcorpus-score: prereqs trec-score testset/nfcorpus/questions.test.tsv testset/nfcorpus/collection_map.json testset/nfcorpus/qrels.test.json
	make warp-cli EXTRA_FEATURES=deterministic
	echo running queries...
	rm -rf output.txt
	$(CLI_BIN) querycsv testset/nfcorpus/questions.test.tsv output.txt
	echo scoring...
	target/release/trec-score output.txt testset/nfcorpus/collection_map.json testset/nfcorpus/qrels.test.json

treccovid-score: treccovid-testset
	./treccovid-score.sh querycsv output-treccovid.txt

treccovid-hybrid-score: treccovid-testset
	./treccovid-score.sh hybridcsv output-treccovid.txt

treccovid-fulltext-score: treccovid-testset
	./treccovid-score.sh fulltextcsv output-treccovid-fulltext.txt

financebench-score financebench-hybrid-score financebench-fulltext-score: prereqs trec-score financebench-testset
	$(MAKE) warp-cli EXTRA_FEATURES=deterministic
	$(CLI_BIN) $(if $(filter financebench-hybrid-score,$@),hybridcsv,$(if $(filter financebench-fulltext-score,$@),fulltextcsv,querycsv)) testset/financebench/questions.test.tsv output-$@.txt
	target/release/trec-score output-$@.txt testset/financebench/collection_map.json testset/financebench/qrels.test.json

reindex:
	make warp-cli EXTRA_FEATURES=deterministic
	$(CLI_BIN) reindex

run: module
	ln -sf target/release/warp-macos-universal.node warp.node
	node index.cjs

python-wheel: python-build-deps download
	VIRTUAL_ENV=$(VENV_DIR) $(MATURIN) build --release $(BUILD_TARGET) --features $(PYTHON_FEATURES)

python-dev: python-build-deps download
	VIRTUAL_ENV=$(VENV_DIR) $(MATURIN) develop --features $(PYTHON_FEATURES)

python-test: python-dev
	uv pip install --python $(PYTHON_BIN) pytest
	$(PYTEST) $(PYTHON_TEST_ARGS)

distclean:
	rm -rf target env html xtr-base-en
	rm -f warp-cli warp.node pickbrain Cargo.lock lcov.info output.txt
	rm -f *.sqlite *.sqlite-shm *.sqlite-wal
	rm -f xtr.safetensors
	rm -f datasets/nfcorpus.tsv
	rm -f testset/nfcorpus/collection_map.json testset/nfcorpus/qrels.test.json testset/nfcorpus/questions.test.tsv
	rm -f datasets/treccovid.tsv
	rm -f testset/treccovid/collection_map.json testset/treccovid/qrels.test.json testset/treccovid/questions.test.tsv
	rm -f $(FINANCEBENCH_FILES)
	rm -f output-financebench*-score.txt
	rm -rf .cache/financebench
	rm -rf .cache/beir
	@if [ -d assets ]; then \
		for path in assets/* assets/.[!.]* assets/..?*; do \
			[ -e "$$path" ] || continue; \
			[ "$$path" = "assets/LICENSE.txt" ] && continue; \
			rm -rf "$$path"; \
		done; \
	fi
	rm -rf .make-stamps .stamp* stamp-* *.stamp */.stamp* */*.stamp */stamp-*

.PHONY: \
	bench \
	build \
	buildemb \
	distclean \
	download \
	dylib \
	financebench \
	financebench-files \
	financebench-testset \
	financebench-score \
	financebench-hybrid-score \
	financebench-fulltext-score \
	macintel \
	mobileclip2-assets \
	mobileclip2-bench \
	mobileclip2-xtr-assets \
	mobileclip2-xtr-quantized-assets \
	geotag-assets \
	modernbert-assets \
	modernbert-quantized-assets \
	module \
	neso-kernels-hlsl \
	neso-kernels-metal \
	neso-kernels-metal-nosimd \
	nfcorpus \
	nfcorpus-score \
	trec-score \
	pickbrain \
	pickbrain-install \
	pickbrain-test \
	prereqs \
	python-build-deps \
	python-dev \
	python-test \
	python-wheel \
	reindex \
	run \
	test \
	treccovid \
	treccovid-files \
	treccovid-score \
	treccovid-testset \
	warp-cli \
	win \
	winintel
