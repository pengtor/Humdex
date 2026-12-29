# Humdex

Text-to-music search: describe a sound and get playable matching tracks from FMA small.

![Humdex demo placeholder](docs/demo.gif)

*Demo GIF placeholder — record `just app` and save it as `docs/demo.gif`.*

## How it works

```text
text query
    │
    ▼
CLAP text encoder ──► 512-d query vector
                           │
                           ▼
                 FAISS cosine similarity
                           │
                           ▼
              nearest FMA track vectors
                           │
                           ▼
                  ranked, playable songs
```

CLAP maps text and audio into the same vector space. Audio embeddings for the
FMA small tracks are computed once and stored in a FAISS inner-product index.
A query is encoded by the same CLAP text tower, normalized, and compared
against the index; the closest tracks are shown with audio players, artist
credit and license.

## Results

### Validation: checkpoint fix vs experiments

Validation split, 30 queries. Random baseline is P@10 0.1055 / mAP 0.1125.

| Stage | Val P@10 | Val mAP | Delta |
|---|---:|---:|---|
| Original baseline (`laion/larger_clap_music`, raw prompt, middle clip) | 0.1067 | 0.1171 | — |
| **Checkpoint fix**: `openmirlab/larger_clap_music` text tower | **0.3767** | **0.3079** | **+0.2700 / +0.1908** |
| Ensemble prompt averaging 4 templates | 0.4600 | 0.3475 | +0.0833 / +0.0396 |
| Max-pooled 10s chunks | 0.4700 | 0.3581 | +0.0100 / +0.0106 |
| Linear adapter on corrected + max + ensemble | **0.6700** | **0.5357** | +0.2000 / +0.1776 |

The checkpoint fix is the big win: the published `laion/larger_clap_music` text
tower is collapsed, so every query returned almost the same ranking. The
Phase 4 experiments add a further gain on top of the working checkpoint.

### Test split: before / after

Test split, 33 queries, run once with the original baseline and the best
validation setup.

| Query type | Queries | Before P@10 | After P@10 | Before mAP | After mAP |
|---|---:|---:|---:|---:|---:|
| Genre | 24 | 0.1250 | 0.7000 | 0.1367 | 0.5461 |
| Tag | 5 | 0.0000 | 0.0400 | 0.0413 | 0.1029 |
| Mood | 4 | 0.0250 | 0.1000 | 0.0488 | 0.0689 |
| **All** | **33** | **0.0939** | **0.5273** | **0.1116** | **0.4211** |

Random test values are P@10 0.1012 / mAP 0.1083. Raw results are in
[`eval/results/final_baseline.json`](eval/results/final_baseline.json) and
[`eval/results/final_best.json`](eval/results/final_best.json).

### Honest limits

- **The adapter mostly memorizes genre labels.** Validation P@10 is 0.67, but
  the honest test score is 0.53. Folk drops from **0.80 validation to 0.10
  test**; held-out tags and moods get worse.
- Validation is optimistic: it was used for early stopping and setup selection.
- The adapter hurts tag mAP (0.27 → 0.14) and does not generalize to held-out
  tags. It wins on the aggregate score, not on general unseen-query relevance.
- Relevance is approximated by genre/tag/mood labels, not human judgments.
- Tags are sparse (~17% of tracks) and Echonest moods cover ~16%.
- Query sets are small (30 validation / 33 test), so differences are noisy.

## Performance

Measured on a Ryzen 9 9950X + Radeon RX 7900 XTX (gfx1100, ROCm 6.4, PyTorch
2.9.1), validation split, ensemble prompt. Full benchmark JSON files are in
[`eval/benchmarks/`](eval/benchmarks/).

| Config | Model-only tracks/s | End-to-end pipeline tracks/s | Query latency p50 | mAP change | Mean cosine vs fp32 |
|---|---:|---:|---:|---:|---:|
| CPU fp32 | 15.31 | 9.23 | 19.6 ms | reference | 1.0000 |
| GPU fp32 | 113.46 | 33.17 | 5.0 ms | 0.0000 | 1.0000 |
| GPU fp16 | **847.95** | **40.46** | **3.4 ms** | ≈0.0000 | 0.999998 |
| ONNX Runtime | unavailable | — | — | — | no ROCm/MIGraphX EP |

**Headline:** ROCm fp16 is about **55× faster** than CPU for model inference
(848 vs 15 tracks/s), and GPU fp32 is about **7×** faster. End-to-end speedup
is about **4×** because MP3 decoding and CPU mel preprocessing become the
bottleneck. FAISS search itself is sub-millisecond.

## Tech stack

- **Python 3.12 + uv** — reproducible environment and a locked CPU-only
  PyTorch build; ROCm uses its own Nix/Docker environments.
- **CLAP (`openmirlab/larger_clap_music`) via Transformers** — one model maps
  text and music into a shared embedding space without training from scratch.
- **FAISS (`IndexFlatIP`)** — exact inner-product search over 8k 512-d vectors
  is fast enough and simple; no approximate index needed at this scale.
- **PyTorch** — runs the model on CPU or AMD ROCm (`fp32`/`fp16`).
- **NumPy / pandas / librosa** — audio chunking, embedding arrays and FMA
  metadata/license handling.
- **Gradio** — interactive web demo with audio players and example queries.
- **Nix flake** — reproducible CPU dev shell and ROCm GPU shell.
- **Docker + just** — CPU/ROCm images, benchmarks and demo deployment tasks.

## Reproduce it

Requires the FMA small dataset under `data/raw` (see [DATA.md](DATA.md)).

```bash
nix develop
uv sync --extra app
just app
just search "dreamy synths"
just eval --split validation \
  --model openmirlab/larger_clap_music \
  --index data/processed/adapter/faiss.index \
  --prompt-mode ensemble --run-name adapter_linear
just docker-build
just docker-search "dreamy synths"
just docker-bench --limit 64 --timing-limit 64
```

Without Nix, install Python 3.12 and `uv`, then run `uv sync --extra app` and
`uv run python app/app.py`.

The hosted demo uses test-split-only assets; see
[docs/deploy.md](docs/deploy.md) for building `scripts/build_demo_assets.py`
assets and pushing a Docker Space to Hugging Face.

## Limitations and future work

- **Text only today.** Next steps are voice search (spoken descriptions) and
  hum-to-search (query by humming or a short clip).
- The adapter overfits the eight genre labels; replace it with a better
  generalizing projection or a stronger music-text model.
- Scale beyond FMA small and evaluate on a larger, human-labeled query set.
- Improve coverage for tags and moods with better labels or audio tagging.
- Add fuzzy metadata filters, duration controls and playlists.

## Dataset credit and licensing

Uses the [Free Music Archive (FMA) small dataset](https://github.com/mdeff/fma)
by Michaël Defferrard et al. FMA tracks are distributed under Creative Commons
licenses; each result in the demo shows the track's license and artist credit
from `tracks.csv`. Follow each track's license when reusing audio. Data
exploration notes are in [DATA.md](DATA.md); the dataset itself is not
committed to this repository.
