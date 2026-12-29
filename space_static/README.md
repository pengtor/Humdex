---
title: Humdex
sdk: static
app_file: index.html
---

# Humdex — live text-to-music search in your browser

Describe a sound and get playable matching tracks from FMA small. This is a
**static** Hugging Face Space: no server, no paid compute. The example chips
show precomputed results instantly, and once the text-encoder model downloads
(≈212 MB, cached by the browser) you can type any query and search the 800
held-out test tracks live — all inference runs in your browser with
[transformers.js](https://huggingface.co/docs/transformers.js).

The full app (all 8,000 tracks, local FAISS index) runs locally via Docker.

## What's here

- `index.html`, `styles.css`, `app.js` — plain HTML/CSS/JS, no build step.
  Dark, warm "record crate" design with a locally bundled font (Manrope, OFL).
- `search-core.js` — ES module shared by the browser app and the Node parity
  check: prompt templates, ensemble embedding, float16 decoding, dot-product
  top-K.
- `model/` — `openmirlab/larger_clap_music` text encoder (text model +
  projection) exported to ONNX with a hybrid precision scheme: fp16 weights
  with the word-embedding table quantized to int8 (`onnx/text_model_fp16.onnx`,
  211.9 MB), plus `tokenizer.json`, `tokenizer_config.json`, `config.json` for
  transformers.js and a `manifest.json` with sizes/metadata.
- `embeddings.bin` — 800 × 512 float16 little-endian search vectors for the
  800 test-split tracks (best setup: max-pooled chunks + trained linear audio
  adapter, L2-normalized).
- `tracks.json` — metadata for those 800 tracks (`track_id`, `title`,
  `artist`, `genre`, `license`, `audio`).
- `audio/` — 28-second, 64 kbps MP3 previews of all 800 test tracks.
- `results.json` / `results.js` — top 10 for 25 example queries, computed in
  Python with the same 800 vectors and the same prompt ensemble, so the chips
  work immediately (and offline).

Total folder size: ≈395 MB decimal (378 MiB).

## How live search works

1. The query is expanded into the same 4-template prompt ensemble the Python
   best setup uses: `{q}`, `{q} music`, `a song that sounds {q}`,
   `This is a {q} track.`
2. Each prompt is tokenized and run through the CLAP text encoder ONNX model
   in the browser (transformers.js `ClapTextModelWithProjection`, pinned to
   `@huggingface/transformers@4.4.0` from jsDelivr).
3. The four L2-normalized embeddings are averaged and re-normalized to a
   single 512-d query vector.
4. Dot product against the 800 vectors in `embeddings.bin`; top 10 shown.

The linear adapter is applied on the audio side (audio embeddings → adapted,
normalized vectors in the index), so the query side is pure CLAP text — no
query-side transform is needed.

### Model precision choice

Pure int8 dynamic quantization (126 MB) dropped query-embedding cosine to
~0.95, below the 0.99 target. Static QDQ quantization was worse. Pure fp16
was 251 MB with cosine 1.0. The chosen hybrid — fp16 weights with an int8
embedding table — is 211.9 MB and keeps parity at 0.99996 mean cosine.

## Parity check

```bash
just static-parity
# or
cd scripts && npm install && node check_browser_parity.mjs
```

Runs 25 queries through the JS path (`space_static/search-core.js` + the same
local ONNX model via Node's `@huggingface/transformers`) and the Python path
(`SearchEngine("best")`, ensemble prompts), then reports:

| Metric | Result |
|---|---:|
| Mean query-embedding cosine (JS vs Python) | 0.99996 |
| Min cosine | 0.99989 |
| Mean top-10 overlap | 9.96 / 10 |
| Min top-10 overlap | 9 / 10 |
| Exact top-10 ordering matches | 16 / 25 |

Target was cosine ≥ 0.99 — PASS.

## Build

From the repository root (requires the FMA small dataset under `data/raw`,
processed embeddings/adapter, `ffmpeg`, and the `export` extra):

```bash
just static-model   # scripts/export_text_encoder.py -> space_static/model/
just static-demo    # depends on static-model; runs scripts/build_static_demo.py
```

`scripts/export_text_encoder.py` exports the fp32 ONNX model, builds the
hybrid fp16+int8 runtime model (keeping the fp32 and pure-int8 variants in
`data/processed/onnx_export/` for reference, not uploaded), copies tokenizer
files, and prints sizes.

`scripts/build_static_demo.py` writes `embeddings.bin`, `tracks.json`,
`results.json`/`results.js` and re-encodes all 800 test-split tracks to
64 kbps / 28 s MP3s in `audio/` (stale files removed), and prints the total
size (kept under ~400 MB).

## Preview locally

```bash
just static-serve
# or
cd space_static && python -m http.server 8000
```

Then open <http://localhost:8000>. (A local HTTP server is needed: ES modules
and model fetching don't work from `file://`.)

## Deploy to a Hugging Face Static Space

1. Create a Space with SDK **Static** (e.g. `pengtor/humdex-static`).
2. Upload the contents of this folder:

   ```bash
   hf upload <owner>/<space-name> space_static --repo-type space
   ```

The `sdk: static` block at the top of this README configures the Space.

## How it works

```text
text query -> prompt ensemble -> CLAP text encoder (in browser, ONNX)
           -> 512-d vector -> dot product over 800 test-track vectors
           -> nearest songs
```

The text encoder is `openmirlab/larger_clap_music`; audio embeddings are
computed once in Python (max-pooled chunk embeddings + linear adapter) and
shipped as `embeddings.bin`.

## Results

Test split, 33 queries (Phase 4 best vs baseline):

| Setup | P@10 | mAP |
|---|---:|---:|
| Baseline | 0.0939 | 0.1116 |
| **Best** | **0.5273** | **0.4211** |

Phase 5 speed-up on Ryzen 9 9950X + Radeon RX 7900 XTX (ROCm): model-only
inference goes from 15.3 tracks/s (CPU fp32) to 848.0 tracks/s (GPU fp16,
≈55×); end-to-end pipeline goes from 9.2 to 40.5 tracks/s (≈4.4×).

## Credits and licensing

Uses the [Free Music Archive (FMA) small dataset](https://github.com/mdeff/fma)
by Michaël Defferrard et al. Tracks are distributed under Creative Commons
licenses; each result lists its artist and license. Follow each track's
license when reusing audio. Font: Manrope (SIL Open Font License, see
`fonts/OFL.txt`).

Source: <https://github.com/pengtor/Humdex>
