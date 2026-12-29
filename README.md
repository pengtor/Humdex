<div align="center">

# Humdex

**Describe a sound. Dig up the closest tracks.**

Text-to-music search with CLAP embeddings, built and evaluated on the Free Music Archive.

[**Live demo**](https://huggingface.co/spaces/<hf-username>/humdex) · [How it works](#how-it-works) · [Results](#results) · [Performance](#performance) · [Run it](#run-it-yourself)

<img src="docs/images/hero.png" alt="Humdex search page with example queries" width="820">

</div>

---

## What it does

Type something like *"dreamy synths"* or *"slow blues guitar"* and Humdex returns the songs that sound closest, with playable previews.

- **Live demo runs entirely in your browser.** A quantized CLAP text encoder (ONNX, 212 MB) runs on WebAssembly via transformers.js. There is no server, so it's hosted free as a static page.
- **Measured, not just demoed.** A fixed set of 33 test queries scores every change, so each improvement shows up as a number.
- **Optimized on GPU.** Embedding throughput went from 15 to 848 tracks/s on an AMD Radeon RX 7900 XTX with ROCm fp16.

<div align="center">
<img src="docs/images/results.png" alt="Search results with genre tags, score bars and audio players" width="760">
</div>

---

## How it works

<div align="center">
<img src="docs/images/how-it-works.png" alt="Text to CLAP to vector to nearest songs" width="760">
</div>

1. **Embed every song.** CLAP turns each track into a 512-number vector describing how it sounds. Each 30 s clip is split into 10 s chunks, and the chunk vectors are max-pooled.
2. **Embed the query.** CLAP was trained so text and audio share the same vector space. A query is embedded with four prompt templates (`{q}`, `{q} music`, `a song that sounds {q}`, `This is a {q} track.`), and the four vectors are averaged.
3. **Adapter.** A small linear layer, trained on the training split only, nudges audio vectors toward their genre and tag descriptions. CLAP itself stays frozen.
4. **Search.** Cosine similarity (a dot product on normalized vectors) finds the nearest songs. FAISS does this in Python, and plain JavaScript does it in the browser.

---

## Results

Scored on the **held-out test split** (33 queries: genres, user tags and moods). All tuning happened on the validation split, and the test split was run once at the end.

| Setup | P@10 | mAP |
|---|---:|---:|
| Random baseline | 0.101 | 0.108 |
| Original checkpoint (`laion/larger_clap_music`), raw prompt | 0.094 | 0.112 |
| Corrected checkpoint (`openmirlab/larger_clap_music`), raw prompt | x.xxx | x.xxx |
| **Best:** corrected checkpoint + prompt ensemble + max-pooling + adapter | **0.527** | **0.421** |

<!-- Fill the "Corrected checkpoint" row from eval/results before publishing. -->

**What we learned**
- **The biggest jump was a bug fix.** The original Hugging Face checkpoint's text tower is broken, and it scores at random level. Switching to a corrected copy of the same model accounts for much of the gain. The experiments (prompt ensemble, max-pooling, adapter) add the rest, as shown in the table.
- **Prompt ensembling helps cheaply.** Averaging several phrasings of the query beats any single phrasing.
- **The music-trained model wins.** `laion/clap-htsat-unfused` scored 0.242 validation mAP, against 0.358 for the music-trained model.
- **The adapter partly memorizes labels.** Folk scores 0.80 P@10 on validation but 0.10 on test. Held-out tags were tracked separately to measure this.

Full per-experiment numbers: [`eval/results/`](eval/results) · Dataset notes: [`DATA.md`](DATA.md)

---

## Performance

<div align="center">
<img src="docs/images/benchmarks.png" alt="Benchmark tables for Phase 4 and Phase 5" width="760">
</div>

Ryzen 9 9950X vs Radeon RX 7900 XTX (ROCm), validation split.

| Config | Model tracks/s | Query p50 | End-to-end tracks/s |
|---|---:|---:|---:|
| CPU fp32 | 15.3 | 19.6 ms | 9.2 |
| **ROCm GPU fp16** | **848.0 (≈55×)** | **3.4 ms** | **40.5 (≈4.4×)** |

- **The GPU makes the model about 55× faster**, with no measurable loss in search quality from fp16.
- **End-to-end speed-up is only about 4.4×, because MP3 decoding becomes the bottleneck.** Once the GPU is fast, most of the time goes into reading audio on the CPU.
- **Browser model:** pure int8 quantization dropped query-embedding similarity to about 0.95, so it was rejected. A hybrid fp16 model with an int8 embedding table matches Python at **0.99996 cosine**, with **9.96/10** top-10 overlap across 25 queries.

---

## Tech stack

| Piece | Why |
|---|---|
| **CLAP** (Hugging Face `transformers`) | Text and audio share one embedding space, so no training from scratch |
| **FAISS** | Exact nearest-neighbour search. 8k vectors don't need approximate indexing |
| **PyTorch + ROCm** | GPU inference on AMD hardware |
| **ONNX + transformers.js** | Runs the text encoder in the browser, so hosting is free |
| **Docker** | CPU and ROCm images for reproducible evaluation and benchmarks |
| **Nix flake + uv** | Pinned system tools and pinned Python packages |
| **Gradio** | Local full-corpus app (all 8,000 tracks, best vs baseline toggle) |

---

## Run it yourself

**Nix + uv**
```bash
git clone https://github.com/pengtor/Humdex.git && cd Humdex
nix develop              # CPU shell (use .#gpu for ROCm)
uv sync
just search "dreamy synths"
just app                 # Gradio app on http://localhost:7860
```

**Docker**
```bash
just docker-build
just docker-search "dreamy synths"
just docker-eval --split validation
```

You need FMA small and its metadata in `data/raw/` (see [`DATA.md`](DATA.md)). Then rebuild the index with `just embed && just index`.

**Static demo**
```bash
just static-demo && just static-serve   # http://localhost:8000
```

---

## Limitations and next steps

- Relevance is measured with genre, tag and mood labels, which are only a proxy for what a listener would call a good match.
- The browser demo searches the 800 test-split tracks. The local app searches all 8,000.
- **Next:** voice search (speech to text to query), and **hum-to-search** (query by humming), which needs melody matching rather than CLAP's sound-and-vibe matching.

---

## Credits

Audio and metadata from the [Free Music Archive (FMA) dataset](https://github.com/mdeff/fma) by Defferrard et al. Tracks are under Creative Commons licenses, and each result shows its artist and license. Follow each track's license when reusing audio. CLAP by LAION. Font: Manrope (OFL).

Code: MIT, see [`LICENSE`](LICENSE).
