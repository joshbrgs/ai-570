# ai-570: CNN vs ViT on Galaxy Zoo 2

Compares a CNN and a Vision Transformer on two Galaxy Zoo 2 tasks: detecting **bars** (`t03`) and
estimating **spiral-arm tightness** (`t10`). Results are in `output/presentation/summary.md`.

## Requirements

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (or Docker Engine + Compose on Linux)
- [uv](https://docs.astral.sh/uv/), used to download the data
- About 8 GB of free disk space

## 1. Clone the repo

```bash
git clone https://github.com/joshbrgs/ai-570.git
cd ai-570
```

## 2. Download the data

The data isn't in git. [DVC](https://dvc.org) downloads it from its public sources.

```bash
uv sync --all-groups
uv run dvc update data/raw/*.dvc   # downloads the raw files into data/raw/ (~3.6 GB)
uv run dvc repro                   # unpacks them into data/*.csv and data/images/
```

Use `dvc update`, not `dvc pull`. This project has no DVC remote, so `pull` has nothing to
download from. Don't run `dvc init` either; the repo is already set up.

After the first download, `data/raw/images_gz2.zip.dvc` will show as modified. That's expected
and doesn't need to be committed.

**Only need the labels?** The notebooks can read the `.csv.gz` files in `data/raw/` directly. Skip
the 3.4 GB image zip with:

```bash
uv run dvc update $(ls data/raw/*.dvc | grep -v images_gz2)
```

**`SSL: CERTIFICATE_VERIFY_FAILED` on macOS?** Run
`/Applications/Python 3.12/Install Certificates.command` once, then try again.

## 3. Start JupyterLab

```bash
docker compose up -d --build
```

Open http://localhost:8888/lab?token=gz2.

The repo is mounted at `/workspace` in the container, so notebook edits and anything written to
`output/` or `models/` show up in your local copy.

```bash
docker compose logs -f jupyter   # view server logs
docker compose down              # stop the server
```

## 4. Run the notebooks

Run them in order. Later notebooks depend on files the earlier ones write.

| Notebook | What it does | Writes |
|---|---|---|
| `01_gz2_eda.ipynb` | Explores the labels and decides how to set up the comparison | `output/*.png` |
| `02_cnn_baseline.ipynb` | Builds the train/val/test split and trains the Keras CNN | `data/processed/gz2_bar_winding_v1.csv`, predictions |
| `03_jax_cnn.ipynb` | Trains the JAX/Flax CNN (3 seeds) | `models/`, `output/history/`, `output/predictions/` |
| `04_vit.ipynb` | Trains the ViT (3 seeds) | `models/`, `output/history/`, `output/predictions/` |
| `05_model_comparison.ipynb` | Compares the models and makes the figures and tables | `output/presentation/` |
| `06_demo.ipynb` | Runs a trained model on sample galaxies | `output/presentation/demo_predictions.png` |

Notebooks 03 and 04 train for 30 epochs per seed. That's slow on CPU, so use a GPU (or Colab) if
you can. Shared code (data loading, input pipeline, training loop, metrics) is in `gz2/`.

To run a script inside the container:

```bash
docker compose exec jupyter python scripts/extract_data.py
```

## Running on Google Colab

Colab's disk is wiped between sessions, so the data downloads again each time. Run this in the
first cell:

```python
!git clone https://github.com/joshbrgs/ai-570.git
%cd ai-570
!pip install -q dvc
!dvc update data/raw/*.dvc
!python scripts/extract_data.py
import sys; sys.path.append("/content/ai-570")   # so `import gz2` works
```

## Configuration

Copy `.env.example` to `.env` to change the defaults:

- `JUPYTER_TOKEN`: login token (default `gz2`). The server only listens on localhost.
- `JUPYTER_PORT`: host port (default `8888`). Change it if 8888 is in use.
- `UID` / `GID` (Linux only): set to the output of `id -u` / `id -g` so files the container
  creates are owned by you.

## Adding dependencies

Dependencies are pinned in `uv.lock`, and the Docker build fails if the lockfile is out of date.

```bash
uv add <package>                    # runtime dependency
uv add --group notebook <package>   # notebook-only dependency
docker compose up -d --build        # rebuild the image
```

Without uv installed locally, run `docker compose exec jupyter uv add <package>` instead. Commit
both `pyproject.toml` and `uv.lock`.

Clear notebook outputs before committing (*Edit → Clear Outputs of All Cells*).

## Data reference

| Path | Contents |
|------|----------|
| `data/gz2_hart16.csv` | Hart et al. (2016) debiased morphology, the main label table |
| `data/gz2sample.csv`, `data/zoo2*.csv` | Other GZ2 tables from [data.galaxyzoo.org](https://data.galaxyzoo.org) |
| `data/gz2_filename_mapping.csv` | Maps `objid` to `asset_id`; images are at `data/images/<asset_id>.jpg` |
| `data/images/` | 243,434 GZ2 images ([Zenodo 3565489](https://doi.org/10.5281/zenodo.3565489)) |

**Citation:** Willett et al. (2013, MNRAS 435, 2835), Hart et al. (2016, MNRAS 461, 3663), and the
Zenodo dataset DOI `10.5281/zenodo.3565489`.
