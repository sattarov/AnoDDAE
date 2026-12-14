# AnoDDAE

**Official implementation of the method presented in our KDD 2025 paper:**

> **Diffusion-Scheduled Denoising Autoencoders for Anomaly Detection in Tabular Data** [[Link](https://arxiv.org/abs/2508.00758)]

This repository provides a reproducible implementation of an anomaly detection method based on a denoising autoencoder architecture with a diffusion noise scheduling mechanism, inspired by diffusion models.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sattarov/AnoDDAE/blob/main/notebook/demo.ipynb)

> Note: this repository focuses on the methodology. No pretrained models are released.

---

## Project Overview

The method improves anomaly detection in tabular data by:

1. **Methodology:** Introduction of the diffusion-scheduled denoising autoencoder (DDAE), integrating diffusion noise scheduling into the denoising autoencoder framework.
2. **Representation:** Extension of DDAE with a contrastive learning objective (DDAE-C), improving tabular data representations and anomaly detection performance.
3. **Evaluation:** Comprehensive evaluation of DDAE and DDAE-C, demonstrating their effectiveness in semi-supervised and unsupervised anomaly detection settings.
4. **Analysis:** In-depth analysis of the scheduled noise addition process, examining its impact on anomaly detection performance across multiple noise protocols.

<p align="center">
  <img src="notebook/architecture_overview.png" width="700" alt="Method Overview"/>
</p>

---

## Features

- Scikit-learn-like interface with `fit()` / `predict()`
- Runs on ADBench benchmark tabular datasets
- Configurable via YAML
- Includes notebook demo for explanation and visualization
- Easy to extend or integrate into larger benchmarking pipelines

---

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/) for environment management

## Quick Start

Install dependencies:

```bash
git clone https://github.com/sattarov/AnoDDAE.git
cd AnoDDAE
uv sync --extra dev
```

This creates `.venv` and installs the dependencies declared in `pyproject.toml`. `uv.lock` is committed, so the environment is fully reproducible.

Run an experiment:

```bash
uv run python run.py --config src/config.yaml
```

The default config (`src/config.yaml`) uses the bundled notebook dataset (`notebook/17_InternetAds.npz`), so no ADBench download is required. To run against other datasets, change `data.name` to any `.npz` file in `ad_bench/` (you'll need to download ADBench datasets separately).

Try the interactive demo:

```bash
uv run jupyter notebook notebook/demo.ipynb
```

### Configuration

Key fields in `src/config.yaml`:

| Field | Meaning |
| --- | --- |
| `data.path` | Directory containing `.npz` files with `X` and `y` arrays |
| `data.name` | Filename to load |
| `data.normalize` | Standardise features (default `true`) |
| `train.setting` | `unsupervised` or `semi-supervised` |
| `train.epochs` | Training epochs |
| `train.batch_size` | Requested batch size; snapped to the nearest power of two |
| `diffusion.num_timesteps` | Length of the noise schedule |
| `diffusion.scheduler` | `linear`, `quadratic`, `cosine`, `sigmoid`, or `exponential` |
| `seed` | Global seed |

---

## Notebook

`notebook/demo.ipynb` runs against the real `src/` package rather than a copy of the model code, so the demo cannot drift away from the library. It:

1. clones the repository automatically when run in Colab,
2. loads `notebook/17_InternetAds.npz` (bundled, so no dataset download is needed),
3. trains and evaluates, plotting the PR curve and score distributions,
4. compares noise schedules and timestep counts.

Regenerate it with:

```bash
uv run python scripts/make_notebook.py
```

---

## Repository Structure

```markdown
AnoDDAE
├── run.py                     # Main script to run an experiment
├── src/
│   ├── model.py               # Core method implementation (DDAE, scheduler)
│   ├── data.py                # Dataset loader and splitting
│   ├── utils.py               # Utilities, normalisation, metrics
│   └── config.yaml            # Experiment configuration
├── tests/                     # Unit tests for schedules, model, and utilities
├── scripts/
│   └── make_notebook.py       # Regenerates the demo notebook
├── notebook/
│   ├── demo.ipynb             # Interactive demo (Colab-ready)
│   ├── 17_InternetAds.npz     # Bundled sample dataset
│   └── *.png                  # Figures used in the README
├── ad_bench/                  # Benchmark datasets (not tracked in git)
├── .github/workflows/ci.yml   # CI: lint, tests, end-to-end smoke run
├── pyproject.toml             # Dependencies and tool configuration
└── README.md
```

---

## Tests and CI

```bash
uv run pytest
uv run ruff check src run.py tests
```

Continuous integration runs both on Python 3.11 and 3.12, plus an end-to-end smoke run of `run.py` (`.github/workflows/ci.yml`).

---

## Limitations

- The full ADBench evaluation (57 datasets, multiple seeds, mean +/- std) is not part of the repository; `run.py` evaluates one dataset per run.
- Other baselines (`DDAE-R`, `DDAE-F`, and comparison methods) are not included.
- No pretrained models are released.

---

## Citation

```bibtex
@inproceedings{sattarov2025ddae,
  title={Diffusion-Scheduled Denoising Autoencoders for Anomaly Detection in Tabular Data},
  author={Sattarov, Timur and Schreyer, Marco and Borth, Damian},
  booktitle={Proceedings of the 31 ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)},
  year={2025}
}
```

## Contact

For questions, feel free to reach out via [GitHub Issues](https://github.com/sattarov/AnoDDAE/issues).

---
