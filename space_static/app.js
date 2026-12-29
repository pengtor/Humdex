import { embedQuery, decodeFloat16, topK } from "./search-core.js";

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0/+esm";
const RESULT_K = 10;

const els = {
  form: document.getElementById("search-form"),
  input: document.getElementById("query-input"),
  chips: document.getElementById("query-chips"),
  loader: document.getElementById("model-loader"),
  status: document.getElementById("model-status"),
  bytes: document.getElementById("model-bytes"),
  progressBar: document.getElementById("progressbar"),
  progressFill: document.getElementById("model-progress"),
  resultsTitle: document.getElementById("results-title"),
  resultsMode: document.getElementById("results-mode"),
  resultsSub: document.getElementById("results-sub"),
  results: document.getElementById("results"),
  empty: document.getElementById("results-empty"),
};

const examplesData = window.HUMDEX_RESULTS;

const state = {
  activeChip: null,
  activeAudio: null,
  requestId: 0,
  pendingQuery: null,
  modelBytes: 0,
  live: {
    loading: false,
    ready: false,
    failed: false,
    tokenizer: null,
    model: null,
    tracks: null,
    embeddings: null,
    dim: 512,
  },
};

const PLAY_SVG =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8 5.5v13l11-6.5-11-6.5z"/></svg>';
const PAUSE_SVG =
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 5h3.5v14H7V5zm6.5 0H17v14h-3.5V5z"/></svg>';

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function formatMB(bytes) {
  return `${(bytes / 1e6).toFixed(1)} MB`;
}

function formatScore(score) {
  const value = Number(score);
  return Number.isFinite(value) ? value.toFixed(4) : "0.0000";
}

function formatTime(seconds) {
  if (!Number.isFinite(seconds) || seconds < 0) return "--:--";
  const whole = Math.floor(seconds);
  const minutes = Math.floor(whole / 60);
  const secs = String(whole % 60).padStart(2, "0");
  return `${minutes}:${secs}`;
}

function genreClass(genre) {
  const slug = String(genre || "unknown")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return `genre-${slug || "unknown"}`;
}

function showEmpty(message) {
  els.results.textContent = "";
  els.empty.textContent = message;
  els.empty.hidden = false;
}

function stopActiveAudio() {
  if (state.activeAudio) {
    try {
      state.activeAudio.pause();
    } catch (_) {
      /* ignore */
    }
    state.activeAudio = null;
  }
}

function createPlayer(track, title) {
  const wrap = el("div", "player");
  const audio = document.createElement("audio");
  audio.preload = "metadata";
  audio.src = track.audio;
  audio.hidden = true;

  const button = el("button", "play-button");
  button.type = "button";
  button.innerHTML = PLAY_SVG;
  button.setAttribute("aria-label", `Play ${title}`);

  const seek = document.createElement("input");
  seek.type = "range";
  seek.className = "seek";
  seek.min = "0";
  seek.max = "1";
  seek.step = "0.01";
  seek.value = "0";
  seek.setAttribute("aria-label", `Seek within ${title}`);

  const time = el("span", "time", "0:00 / --:--");

  function paintSeek() {
    const max = Number(seek.max) || 1;
    const pct = Math.max(0, Math.min(100, (Number(seek.value) / max) * 100));
    seek.style.setProperty("--seek", `${pct}%`);
    const current = Number.isFinite(audio.duration)
      ? audio.currentTime
      : Number(seek.value);
    time.textContent = `${formatTime(current)} / ${formatTime(audio.duration)}`;
  }

  function setPlayingUi(playing) {
    button.classList.toggle("is-playing", playing);
    button.innerHTML = playing ? PAUSE_SVG : PLAY_SVG;
    button.setAttribute("aria-label", `${playing ? "Pause" : "Play"} ${title}`);
  }

  button.addEventListener("click", () => {
    if (audio.paused) {
      if (state.activeAudio && state.activeAudio !== audio) {
        state.activeAudio.pause();
      }
      audio.play().catch(() => {
        showAudioError();
      });
    } else {
      audio.pause();
    }
  });

  audio.addEventListener("play", () => {
    if (state.activeAudio && state.activeAudio !== audio) {
      state.activeAudio.pause();
    }
    state.activeAudio = audio;
    setPlayingUi(true);
  });
  audio.addEventListener("pause", () => setPlayingUi(false));
  audio.addEventListener("ended", () => {
    setPlayingUi(false);
    seek.value = "0";
    paintSeek();
  });
  audio.addEventListener("loadedmetadata", () => {
    if (Number.isFinite(audio.duration) && audio.duration > 0) {
      seek.max = String(audio.duration);
    }
    paintSeek();
  });
  audio.addEventListener("timeupdate", () => {
    if (document.activeElement !== seek) {
      seek.value = String(audio.currentTime);
    }
    paintSeek();
  });
  seek.addEventListener("input", () => {
    if (Number.isFinite(audio.duration)) {
      audio.currentTime = Number(seek.value);
    }
    paintSeek();
  });
  audio.addEventListener("error", showAudioError);

  function showAudioError() {
    wrap.textContent = "";
    wrap.appendChild(el("span", "audio-error", "Audio unavailable"));
  }

  wrap.appendChild(audio);
  wrap.appendChild(button);
  wrap.appendChild(seek);
  wrap.appendChild(time);
  return wrap;
}

function renderCard(result) {
  const title = result.title || "Untitled";
  const artist = result.artist || "Unknown artist";
  const genre = result.genre || "Unknown";
  const license = result.license || "Unknown license";

  const item = el("li", "result-card");

  const rank = el("div", "rank", String(result.rank).padStart(2, "0"));
  rank.setAttribute("aria-label", `Rank ${result.rank}`);

  const body = el("div", "card-body");
  const head = el("div", "card-head");

  const titleWrap = el("div", "title-wrap");
  titleWrap.appendChild(el("h3", "track-title", title));
  titleWrap.appendChild(el("p", "track-artist", artist));

  const tag = el("span", `genre-tag ${genreClass(genre)}`, genre);

  head.appendChild(titleWrap);
  head.appendChild(tag);

  const score = Number(result.score);
  const scoreText = formatScore(score);
  const scoreWrap = el("div", "score-wrap");
  const scoreBar = el("div", "score-bar");
  scoreBar.setAttribute("role", "img");
  scoreBar.setAttribute("aria-label", `Score ${scoreText}`);
  scoreBar.tabIndex = 0;
  scoreBar.title = `Score: ${scoreText}`;
  const fill = el("span", "score-fill");
  const pct = Math.max(3, Math.min(100, (Number.isFinite(score) ? score : 0) * 100));
  fill.style.width = `${pct}%`;
  scoreBar.appendChild(fill);
  scoreBar.appendChild(el("span", "score-tip", scoreText));
  scoreWrap.appendChild(scoreBar);

  const credit = el(
    "p",
    "credit",
    `Credit: ${artist} · License: ${license}`
  );

  body.appendChild(head);
  body.appendChild(scoreWrap);
  body.appendChild(credit);
  if (result.audio) {
    body.appendChild(createPlayer(result, title));
  } else {
    body.appendChild(el("span", "audio-error", "Audio unavailable"));
  }

  item.appendChild(rank);
  item.appendChild(body);
  return item;
}

function renderResults(results, { query, mode, sub }) {
  stopActiveAudio();
  els.resultsTitle.textContent = `Results for “${query}”`;
  els.resultsMode.textContent = mode;
  els.resultsMode.className = `results-mode ${mode.startsWith("Live") ? "is-live" : ""}`;
  els.resultsSub.textContent = sub;
  els.results.textContent = "";
  els.empty.hidden = true;

  if (!results || !results.length) {
    showEmpty("No matching tracks found.");
    return;
  }

  const fragment = document.createDocumentFragment();
  results.forEach((result) => fragment.appendChild(renderCard(result)));
  els.results.appendChild(fragment);
}

function setActiveChip(index) {
  state.activeChip = index;
  Array.from(els.chips.children).forEach((chip, chipIndex) => {
    chip.setAttribute("aria-pressed", chipIndex === index ? "true" : "false");
  });
}

function findExampleIndex(query) {
  if (!examplesData || !Array.isArray(examplesData.queries)) return -1;
  const lower = query.trim().toLowerCase();
  return examplesData.queries.findIndex(
    (entry) => entry.query.toLowerCase() === lower
  );
}

function showPrecomputed(index) {
  if (!examplesData || !examplesData.queries[index]) return;
  const entry = examplesData.queries[index];
  renderResults(entry.results, {
    query: entry.query,
    mode: "Precomputed · instant",
    sub: `Top ${RESULT_K} precomputed matches from 800 held-out tracks.`,
  });
}

async function runLiveSearch(query) {
  if (!state.live.ready) return;
  const requestId = ++state.requestId;
  els.resultsMode.textContent = "Live · searching…";
  els.resultsMode.className = "results-mode is-live";
  els.resultsSub.textContent = `Encoding “${query}” in your browser…`;

  const started = performance.now();
  try {
    const queryVector = await embedQuery(
      query,
      state.live.tokenizer,
      state.live.model
    );
    if (requestId !== state.requestId) return;

    const count = state.live.tracks.length;
    const hits = topK(
      queryVector,
      state.live.embeddings,
      count,
      state.live.dim,
      RESULT_K
    );
    const elapsed = (performance.now() - started) / 1000;
    const results = hits.map((hit, i) => {
      const track = state.live.tracks[hit.index];
      return {
        rank: i + 1,
        track_id: track.track_id,
        title: track.title,
        artist: track.artist,
        genre: track.genre,
        license: track.license,
        audio: track.audio,
        score: hit.score,
      };
    });

    renderResults(results, {
      query,
      mode: "Live · in-browser",
      sub: `Searched 800 held-out tracks in ${elapsed.toFixed(2)} s with the model running in your browser.`,
    });
  } catch (err) {
    if (requestId !== state.requestId) return;
    console.error("Live search failed", err);
    showEmpty("Live search failed. Example chips still work.");
  }
}

function updateLoader(percent, loadedBytes, totalBytes) {
  const safePercent = Math.max(0, Math.min(100, Number(percent) || 0));
  els.progressFill.style.width = `${safePercent}%`;
  els.progressBar.setAttribute("aria-valuenow", String(Math.round(safePercent)));
  if (Number.isFinite(totalBytes) && totalBytes > 0) {
    state.modelBytes = totalBytes;
    els.bytes.textContent = `${formatMB(loadedBytes || 0)} / ${formatMB(totalBytes)}`;
  } else if (state.modelBytes > 0) {
    els.bytes.textContent = `${formatMB(0)} / ${formatMB(state.modelBytes)}`;
  }
}

function setLoaderReady(message) {
  els.loader.classList.add("ready");
  els.status.textContent = message;
  els.bytes.textContent =
    state.modelBytes > 0 ? formatMB(state.modelBytes) : "";
  els.progressBar.setAttribute("aria-valuenow", "100");
  els.progressFill.style.width = "100%";
}

async function loadLiveEngine() {
  if (state.live.loading || state.live.ready) return;
  state.live.loading = true;

  try {
    let manifest = {};
    try {
      const response = await fetch("model/manifest.json");
      if (response.ok) manifest = await response.json();
    } catch (_) {
      /* optional */
    }
    if (manifest.model_bytes) {
      state.modelBytes = manifest.model_bytes;
      els.status.textContent = "Loading CLAP text encoder…";
      els.bytes.textContent = `${formatMB(0)} / ${formatMB(state.modelBytes)}`;
    }
    const dim = manifest.embedding_dim || 512;

    els.status.textContent = "Loading search index…";
    const [tracksResponse, embeddingsResponse, transformers] =
      await Promise.all([
        fetch("tracks.json"),
        fetch("embeddings.bin"),
        import(TRANSFORMERS_URL),
      ]);
    if (!tracksResponse.ok) throw new Error("tracks.json not found");
    if (!embeddingsResponse.ok) throw new Error("embeddings.bin not found");

    const tracks = await tracksResponse.json();
    const embeddingsBuffer = await embeddingsResponse.arrayBuffer();
    const embeddings = decodeFloat16(embeddingsBuffer);
    if (embeddings.length !== tracks.length * dim) {
      throw new Error("embeddings.bin does not match tracks.json");
    }
    state.live.tracks = tracks;
    state.live.embeddings = embeddings;
    state.live.dim = dim;

    const { env, AutoTokenizer, ClapTextModelWithProjection } = transformers;
    env.allowRemoteModels = false;
    env.allowLocalModels = true;
    env.localModelPath = "./";
    env.logLevel = "error";

    els.status.textContent = "Loading CLAP text encoder…";
    const tokenizer = await AutoTokenizer.from_pretrained("model");
    const model = await ClapTextModelWithProjection.from_pretrained("model", {
      dtype: "fp16",
      progress_callback: (event) => {
        if (event.status === "progress_total") {
          const total = event.total || state.modelBytes;
          const loaded = event.loaded || 0;
          const percent =
            event.progress !== undefined
              ? event.progress
              : total > 0
                ? (loaded / total) * 100
                : 0;
          updateLoader(percent, loaded, total);
        }
      },
    });

    state.live.tokenizer = tokenizer;
    state.live.model = model;
    state.live.ready = true;
    state.live.loading = false;
    setLoaderReady(
      "Live search ready · CLAP text encoder runs in your browser"
    );

    const pending = state.pendingQuery;
    state.pendingQuery = null;
    if (pending) {
      runLiveSearch(pending);
    }
  } catch (err) {
    state.live.loading = false;
    state.live.failed = true;
    console.error("Model load failed", err);
    els.loader.classList.add("error");
    els.status.textContent =
      "Live search unavailable — model failed to load. Example chips still work.";
    els.bytes.textContent = "";
    els.progressBar.setAttribute("aria-valuenow", "0");
    els.progressFill.style.width = "0%";
  }
}

function buildChips() {
  els.chips.textContent = "";
  examplesData.queries.forEach((entry, index) => {
    const chip = el("button", "chip", entry.query);
    chip.type = "button";
    chip.setAttribute("aria-pressed", "false");
    chip.addEventListener("click", () => {
      els.input.value = entry.query;
      setActiveChip(index);
      showPrecomputed(index);
      if (state.live.ready) {
        runLiveSearch(entry.query);
      } else if (state.live.failed) {
        return;
      }
    });
    els.chips.appendChild(chip);
  });
}

function handleSubmit(event) {
  event.preventDefault();
  const query = els.input.value.trim();
  if (!query) {
    els.input.focus();
    return;
  }

  const exampleIndex = findExampleIndex(query);
  setActiveChip(exampleIndex);

  if (state.live.ready) {
    runLiveSearch(query);
    return;
  }
  if (exampleIndex >= 0) {
    showPrecomputed(exampleIndex);
    return;
  }
  if (state.live.failed) {
    showEmpty(
      "Live search is unavailable (model failed to load). Try an example chip."
    );
    return;
  }
  state.pendingQuery = query;
  els.resultsTitle.textContent = `Results for “${query}”`;
  els.resultsMode.textContent = "Waiting for model…";
  els.resultsMode.className = "results-mode";
  els.resultsSub.textContent =
    "The text encoder is still downloading. Your search will run automatically when it is ready — example chips work now.";
}

function init() {
  if (!examplesData || !Array.isArray(examplesData.queries) || !examplesData.queries.length) {
    showEmpty("Could not load precomputed results. Rebuild with `just static-demo`.");
    els.form.addEventListener("submit", handleSubmit);
    return;
  }

  buildChips();
  setActiveChip(0);
  showPrecomputed(0);
  els.form.addEventListener("submit", handleSubmit);
  loadLiveEngine();
}

init();
