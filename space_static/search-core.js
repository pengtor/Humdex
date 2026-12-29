// Shared search logic for the browser and the Node parity check.
//
// The Python "best" setup applies its linear adapter to the audio vectors
// before indexing (see scripts/train_adapter.py), not to query text. So query
// embedding here is only the CLAP text ensemble: embed each template, average
// the normalized embeddings, then L2-normalize.

export const PROMPT_TEMPLATES = [
  "{q}",
  "{q} music",
  "a song that sounds {q}",
  "This is a {q} track.",
];

export function promptTexts(query) {
  return PROMPT_TEMPLATES.map((template) => template.replace("{q}", query));
}

export function normalizeVector(vector) {
  let sumSq = 0;
  for (let i = 0; i < vector.length; i += 1) {
    sumSq += vector[i] * vector[i];
  }
  const norm = Math.sqrt(sumSq) || 1e-12;
  for (let i = 0; i < vector.length; i += 1) {
    vector[i] /= norm;
  }
  return vector;
}

export async function embedQuery(query, tokenizer, model) {
  const prompts = promptTexts(query);
  const inputs = tokenizer(prompts, { padding: true, truncation: true });
  const output = await model(inputs);
  const embeddings = output.text_embeds ?? output.pooler_output;
  const [batch, dim] = embeddings.dims;
  const data = embeddings.data;
  const average = new Float32Array(dim);

  for (let row = 0; row < batch; row += 1) {
    const offset = row * dim;
    let sumSq = 0;
    for (let j = 0; j < dim; j += 1) {
      const value = data[offset + j];
      sumSq += value * value;
    }
    const norm = Math.sqrt(sumSq) || 1e-12;
    for (let j = 0; j < dim; j += 1) {
      average[j] += data[offset + j] / norm / batch;
    }
  }
  return normalizeVector(average);
}

// Convert a little-endian float16 ArrayBuffer (row-major vectors) to Float32Array.
export function decodeFloat16(buffer) {
  const view = new DataView(buffer);
  const count = view.byteLength >> 1;
  const out = new Float32Array(count);
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);

  for (let i = 0; i < count; i += 1) {
    const h = view.getUint16(i * 2, true);
    const sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1f;
    let mant = h & 0x3ff;

    if (exp === 0) {
      if (mant === 0) {
        u32[0] = sign;
        out[i] = f32[0];
        continue;
      }
      while ((mant & 0x400) === 0) {
        mant <<= 1;
        exp -= 1;
      }
      exp += 1;
      mant &= 0x3ff;
    } else if (exp === 0x1f) {
      u32[0] = sign | 0x7f800000 | (mant << 13);
      out[i] = f32[0];
      continue;
    }
    u32[0] = sign | ((exp + 112) << 23) | (mant << 13);
    out[i] = f32[0];
  }
  return out;
}

export function topK(queryVector, vectors, count, dim, k = 10) {
  const scored = new Array(count);
  for (let i = 0; i < count; i += 1) {
    const offset = i * dim;
    let dot = 0;
    for (let j = 0; j < dim; j += 1) {
      dot += queryVector[j] * vectors[offset + j];
    }
    scored[i] = { index: i, score: dot };
  }
  scored.sort((a, b) => b.score - a.score || a.index - b.index);
  return scored.slice(0, k);
}
