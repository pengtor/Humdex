# Shared Windows cache if it exists, otherwise the normal user HF cache.
export HF_HOME := env_var_or_default("HF_HOME", `if [ -d /mnt/windows/hf_cache ]; then echo /mnt/windows/hf_cache; else echo "$HOME/.cache/huggingface"; fi`)

FIXED_MODEL := "openmirlab/larger_clap_music"
ALT_MODEL := "laion/clap-htsat-unfused"
FIXED_DIR := "data/processed/chunks_larger_fixed"
FIXED_CHUNKS := "data/processed/chunks_larger_fixed/chunk_embeddings.npy"
ALT_VAL_DIR := "data/processed/clap_htsat_unfused_val"
BEST_POOL := "max"
PROMPT_MODE := "ensemble"
BEST_MODEL := "openmirlab/larger_clap_music"
BEST_EMBEDDINGS := "data/processed/chunks_larger_fixed/embeddings_max.npy"

# Run the Gradio demo locally.
app *args:
    uv run --extra app python app/app.py {{args}}

# Build compact demo assets for Hugging Face Spaces.
demo-assets *args:
    uv run python scripts/build_demo_assets.py {{args}}

# Existing Phase 2-3 commands.
embed *args:
    uv run python scripts/embed_audio.py {{args}}

index *args:
    uv run python scripts/build_index.py {{args}}

search query *args:
    uv run python scripts/search.py "{{query}}" {{args}}

eval *args:
    uv run python scripts/evaluate.py {{args}}

compare *args:
    uv run python scripts/compare_runs.py {{args}}

# Phase 4 setup: embed the corrected checkpoint as start/middle/end chunks once.
fixed-chunks:
    uv run python scripts/embed_audio.py \
        --model {{FIXED_MODEL}} \
        --output-dir {{FIXED_DIR}} \
        --clip-mode chunks \
        --batch-size 8 \
        --save-every 100

# Build the three pooled indexes from the saved chunk embeddings.
fixed-indexes:
    uv run python scripts/build_index.py \
        --chunks {{FIXED_CHUNKS}} \
        --pool middle \
        --output {{FIXED_DIR}}/faiss_middle.index \
        --save-embeddings {{FIXED_DIR}}/embeddings_middle.npy
    uv run python scripts/build_index.py \
        --chunks {{FIXED_CHUNKS}} \
        --pool mean \
        --output {{FIXED_DIR}}/faiss_mean.index \
        --save-embeddings {{FIXED_DIR}}/embeddings_mean.npy
    uv run python scripts/build_index.py \
        --chunks {{FIXED_CHUNKS}} \
        --pool max \
        --output {{FIXED_DIR}}/faiss_max.index \
        --save-embeddings {{FIXED_DIR}}/embeddings_max.npy

# Experiment 1: query prompt templates on validation (no re-embedding).
exp1-prompts:
    for mode in raw music sounds this-track ensemble; do \
        uv run python scripts/evaluate.py \
            --split validation \
            --model {{FIXED_MODEL}} \
            --index {{FIXED_DIR}}/faiss_middle.index \
            --prompt-mode $mode \
            --run-name prompt_$mode; \
    done

# Experiment 2: chunk pooling on validation (run after fixed-chunks and fixed-indexes).
exp2-pooling:
    for pool in middle mean max; do \
        uv run python scripts/evaluate.py \
            --split validation \
            --model {{FIXED_MODEL}} \
            --index {{FIXED_DIR}}/faiss_$pool.index \
            --prompt-mode {{PROMPT_MODE}} \
            --run-name chunk_$pool; \
    done

# Experiment 3: embed the second CLAP model. Use --clip-mode middle only if the
# best chunk setting is middle; otherwise keep chunks.
exp3-embed clip="chunks":
    uv run python scripts/embed_audio.py \
        --model {{ALT_MODEL}} \
        --output-dir data/processed/clap_htsat_unfused \
        --clip-mode {{clip}} \
        --batch-size 8 \
        --save-every 100

# Recovery path used when only validation audio is available.
exp3-embed-validation:
    uv run python scripts/embed_audio.py \
        --model {{ALT_MODEL}} \
        --output-dir {{ALT_VAL_DIR}} \
        --clip-mode chunks \
        --split validation \
        --batch-size 8 \
        --save-every 100

exp3-evaluate-validation pool=BEST_POOL prompt=PROMPT_MODE:
    uv run python scripts/build_index.py \
        --chunks {{ALT_VAL_DIR}}/chunk_embeddings.npy \
        --track-ids {{ALT_VAL_DIR}}/track_ids.npy \
        --pool {{pool}} \
        --output {{ALT_VAL_DIR}}/faiss_{{pool}}.index \
        --save-embeddings {{ALT_VAL_DIR}}/embeddings_{{pool}}.npy
    uv run python scripts/evaluate.py \
        --split validation \
        --model {{ALT_MODEL}} \
        --index {{ALT_VAL_DIR}}/faiss_{{pool}}.index \
        --track-ids {{ALT_VAL_DIR}}/track_ids.npy \
        --prompt-mode {{prompt}} \
        --run-name alt_model_validation_{{pool}}_{{prompt}}

exp3-evaluate pool=BEST_POOL prompt=PROMPT_MODE:
    uv run python scripts/build_index.py \
        --chunks data/processed/clap_htsat_unfused/chunk_embeddings.npy \
        --pool {{pool}} \
        --output data/processed/clap_htsat_unfused/faiss_{{pool}}.index \
        --save-embeddings data/processed/clap_htsat_unfused/embeddings_{{pool}}.npy
    uv run python scripts/evaluate.py \
        --split validation \
        --model {{ALT_MODEL}} \
        --index data/processed/clap_htsat_unfused/faiss_{{pool}}.index \
        --prompt-mode {{prompt}} \
        --run-name alt_model_{{pool}}_{{prompt}}

# Experiment 4: train the linear adapter on the best base setup.
exp4-adapter embeddings=BEST_EMBEDDINGS model=BEST_MODEL prompt=PROMPT_MODE:
    uv run python scripts/train_adapter.py \
        --embeddings {{embeddings}} \
        --model {{model}} \
        --prompt-mode {{prompt}} \
        --output-dir data/processed/adapter
    uv run python scripts/evaluate.py \
        --split validation \
        --model {{model}} \
        --index data/processed/adapter/faiss.index \
        --prompt-mode {{prompt}} \
        --run-name adapter_linear

# Run the test split once for the original baseline and the final best setup.
final-report *args:
    uv run python scripts/final_report.py {{args}}

# Phase 5: ROCm GPU dev shell (RX 7900 XTX). Run `just gpu-shell` for a shell.
gpu-shell:
    nix develop .#gpu

# Verify PyTorch sees the 7900 XTX (device name, HIP version, memory).
gpu-check:
    nix develop .#gpu -c python scripts/check_gpu.py

# Benchmark inference configs; CPU defaults, bench-gpu runs in the ROCm shell.
bench *args:
    uv run python scripts/benchmark.py {{args}}

bench-gpu *args:
    nix develop .#gpu -c python scripts/benchmark.py {{args}}

# Scaling demo: embed fma_medium (25k tracks) on the GPU.
embed-medium-gpu *args:
    nix develop .#gpu -c python scripts/embed_audio.py \
        --subset medium \
        --model {{BEST_MODEL}} \
        --clip-mode middle \
        --batch-size 32 \
        --output-dir data/processed/fma_medium_gpu \
        {{args}}

# Docker images: CPU for search/eval, ROCm for GPU benchmarks.
docker-build:
    docker build -t humdex:cpu .
    docker build -f Dockerfile.rocm -t humdex:rocm .

# Run text search in the CPU container. Mount data/processed and the resolved
# data/raw symlink target separately (never mount data/ itself, because the
# data/raw symlink would be dangling inside the container).
docker-search query *args:
    docker run --rm \
        -v "{{justfile_directory()}}/data/processed:/app/data/processed:ro" \
        -v "$(readlink -f data/raw):/app/data/raw:ro" \
        -v "{{HF_HOME}}:/cache/huggingface" \
        -v "{{justfile_directory()}}/eval:/app/eval" \
        humdex:cpu \
        python scripts/search.py "{{query}}" {{args}}

# Run evaluation in the CPU container.
docker-eval *args:
    docker run --rm \
        -v "{{justfile_directory()}}/data/processed:/app/data/processed:ro" \
        -v "$(readlink -f data/raw):/app/data/raw:ro" \
        -v "{{HF_HOME}}:/cache/huggingface" \
        -v "{{justfile_directory()}}/eval:/app/eval" \
        humdex:cpu \
        python scripts/evaluate.py {{args}}

# Run benchmarks in the ROCm container with the AMD GPU passed through.
docker-bench *args:
    docker run --rm \
        --device=/dev/kfd --device=/dev/dri \
        --security-opt seccomp=unconfined \
        -e HIP_VISIBLE_DEVICES=0 \
        -e TORCH_BLAS_PREFER_HIPBLASLT=0 \
        -v "{{justfile_directory()}}/data/processed:/app/data/processed:ro" \
        -v "$(readlink -f data/raw):/app/data/raw:ro" \
        -v "{{HF_HOME}}:/cache/huggingface" \
        -v "{{justfile_directory()}}/eval:/app/eval" \
        humdex:rocm \
        python scripts/benchmark.py {{args}}

static-model:
    uv run --extra export python scripts/export_text_encoder.py

static-demo: static-model
    uv run python scripts/build_static_demo.py

static-serve:
    cd space_static && python -m http.server 8000

static-parity:
    cd scripts && npm install --no-audit --no-fund --silent && node check_browser_parity.mjs
