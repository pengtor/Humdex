export HF_HOME := env_var_or_default("HF_HOME", "/mnt/windows/hf_cache")

embed *args:
    uv run python scripts/embed_audio.py {{args}}

index:
    uv run python scripts/build_index.py

search query *args:
    uv run python scripts/search.py "{{query}}" {{args}}

eval *args:
    uv run python scripts/evaluate.py {{args}}

compare *args:
    uv run python scripts/compare_runs.py {{args}}
