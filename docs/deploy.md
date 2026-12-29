# Deploying the Humdex demo to Hugging Face Spaces

The hosted demo is a Docker SDK Space on CPU. It uses only the 800 test-split
tracks, re-encoded as clean 128 kbps MP3 previews, so the upload stays around
380 MB instead of 7 GB.

## 1. Build the demo assets

From the repository root:

```bash
nix develop
uv run python scripts/build_demo_assets.py --output-dir /tmp/humdex-space
du -sh /tmp/humdex-space/data
```

The script writes:

- `data/processed/` with test-split baseline and adapter embeddings, FAISS indexes, track IDs and `adapter.pt`
- `data/raw/fma_metadata/tracks.csv` filtered to the test split, including artist and license columns
- `data/raw/fma_small/` with the 800 test-split MP3s re-encoded to clean 128 kbps previews

## 2. Assemble the Space directory

```bash
cp Dockerfile.space /tmp/humdex-space/Dockerfile
cp -r app src /tmp/humdex-space/
cp pyproject.toml uv.lock .python-version README.md /tmp/humdex-space/
printf '.git\n__pycache__/\n*.pyc\n.venv/\n' > /tmp/humdex-space/.dockerignore
```

Do not copy the repo's `.dockerignore`: it excludes `data/`, which the Space
image needs.

## 3. Create the Space

1. Open <https://huggingface.co/new-space>.
2. Owner: `pengtor`.
3. Name: `humdex-demo`.
4. Space SDK: **Docker**.
5. Hardware: **CPU basic** (free tier is enough).
6. Visibility: **Private** until you are ready to share it.
7. Create the Space.

## 4. Push the files

Log in with a Hugging Face token that has write access:

```bash
hf auth login
```

Upload the prepared directory:

```bash
hf upload pengtor/humdex-demo /tmp/humdex-space --repo-type space
```

Or use git:

```bash
cd /tmp/humdex-space
git init
git branch -M main
git remote add origin https://huggingface.co/spaces/pengtor/humdex-demo
git add .
git commit -m "Deploy Humdex demo"
git push -u origin main
```

For a private Space, authenticate git with your Hugging Face username and token.

## 5. Verify

Watch the Space build logs at
<https://huggingface.co/spaces/pengtor/humdex-demo>. The first startup downloads
`openmirlab/larger_clap_music` (~741 MB) from the Hugging Face Hub and takes
longer than later restarts. The app listens on port 7860.

The Space uses the same `src/music_search_engine` code and setup validation as
local search. To refresh the assets after data changes, rerun
`scripts/build_demo_assets.py` and upload `/tmp/humdex-space` again.
