# Keep the CLAP model download on the data drive.
export HF_HOME := env_var_or_default("HF_HOME", "/mnt/windows/hf_cache")

# Embed all FMA small tracks. Example: just embed --limit 50
embed *args:
    uv run python scripts/embed_audio.py {{args}}

# Build data/processed/faiss.index from the saved embeddings.
index:
    uv run python scripts/build_index.py

# Example: just search "chill piano lo-fi" --k 10
search query *args:
    uv run python scripts/search.py "{{query}}" {{args}}

eval *args:
    uv run python scripts/evaluate.py {{args}}

compare *args:
    uv run python scripts/compare_runs.py {{args}}
