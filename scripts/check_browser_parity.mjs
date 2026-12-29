#!/usr/bin/env node
// Compare the JS search path (same transformers.js model + search-core.js used
// by the static site) against the Python best setup over the 25 example queries.

import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { AutoTokenizer, ClapTextModelWithProjection, env } from "@huggingface/transformers";

import {
  decodeFloat16,
  embedQuery,
  topK,
} from "../space_static/search-core.js";

const SCRIPT_DIR = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(SCRIPT_DIR, "..");
const SITE = path.join(ROOT, "space_static");
const TOP_K = 10;
const MIN_MEAN_COSINE = 0.99;

function cosine(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i += 1) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1e-12);
}

function pickPython() {
  if (process.env.PYTHON) return process.env.PYTHON;
  const venv = path.join(ROOT, ".venv", "bin", "python");
  if (fs.existsSync(venv)) return venv;
  return "python3";
}

async function runJsPath(queries) {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(SITE, "model", "manifest.json"), "utf8")
  );
  const tracks = JSON.parse(fs.readFileSync(path.join(SITE, "tracks.json"), "utf8"));
  const embBuffer = fs.readFileSync(path.join(SITE, "embeddings.bin"));
  const arrayBuffer = embBuffer.buffer.slice(
    embBuffer.byteOffset,
    embBuffer.byteOffset + embBuffer.byteLength
  );
  const vectors = decodeFloat16(arrayBuffer);
  const dim = Number(manifest.embedding_dim) || 512;

  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.localModelPath = `${SITE}/`;
  env.logLevel = "error";

  const tokenizer = await AutoTokenizer.from_pretrained("model");
  const model = await ClapTextModelWithProjection.from_pretrained("model", {
    dtype: "fp16",
  });

  const embeddings = [];
  const top10 = [];
  for (const query of queries) {
    const vector = await embedQuery(query, tokenizer, model);
    embeddings.push(vector);
    const hits = topK(vector, vectors, tracks.length, dim, TOP_K);
    top10.push(hits.map((hit) => tracks[hit.index].track_id));
  }
  return { embeddings, top10 };
}

function runPythonPath() {
  const tempOutput = path.join(
    os.tmpdir(),
    `humdex-parity-${process.pid}-${Date.now()}.json`
  );
  try {
    const python = pickPython();
    const completed = spawnSync(
      python,
      ["scripts/parity_reference.py", "--output", tempOutput],
      { cwd: ROOT, encoding: "utf8" }
    );
    if (completed.status !== 0) {
      throw new Error(
        `Python parity reference failed (${completed.status}):\n${completed.stderr || completed.stdout}`
      );
    }
    return JSON.parse(fs.readFileSync(tempOutput, "utf8"));
  } finally {
    fs.rmSync(tempOutput, { force: true });
  }
}

async function main() {
  const payload = JSON.parse(
    fs.readFileSync(path.join(SITE, "results.json"), "utf8")
  );
  const queries = payload.queries.map((entry) => entry.query);
  if (queries.length !== 25) {
    console.warn(`Expected 25 example queries, found ${queries.length}.`);
  }

  console.log(`Running ${queries.length} queries through JS (transformers.js 4.4.0)...`);
  const js = await runJsPath(queries);
  console.log("Running the same queries through the Python best setup...");
  const py = runPythonPath();

  const cosines = [];
  const overlaps = [];
  const exactOrders = [];
  for (let i = 0; i < queries.length; i += 1) {
    cosines.push(cosine(js.embeddings[i], py.embeddings[i]));
    const jsSet = new Set(js.top10[i]);
    const overlap = py.top10[i].filter((id) => jsSet.has(id)).length;
    overlaps.push(overlap);
    exactOrders.push(
      js.top10[i].every((id, rank) => id === py.top10[i][rank])
    );
  }

  const mean = (values) => values.reduce((a, b) => a + b, 0) / (values.length || 1);
  const meanCosine = mean(cosines);
  const minCosine = Math.min(...cosines);
  const meanOverlap = mean(overlaps);
  const minOverlap = Math.min(...overlaps);
  const exactCount = exactOrders.filter(Boolean).length;

  console.log("");
  console.log(`Queries: ${queries.length}`);
  console.log(
    `Mean query-embedding cosine: ${meanCosine.toFixed(5)} ` +
      `(min ${minCosine.toFixed(5)}, target >= ${MIN_MEAN_COSINE})`
  );
  console.log(
    `Top-10 overlap: ${meanOverlap.toFixed(2)} / 10 average ` +
      `(min ${minOverlap} / 10)`
  );
  console.log(`Exact top-10 ordering matches: ${exactCount} / ${queries.length}`);

  if (meanCosine < MIN_MEAN_COSINE) {
    console.error(
      `FAIL: mean cosine ${meanCosine.toFixed(5)} is below ${MIN_MEAN_COSINE}.`
    );
    process.exit(1);
  }
  console.log("PASS: JS and Python query embeddings are within parity target.");
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
