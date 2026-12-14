# Live Long and Contract

Code and models for the paper *"Live Long and Contract: Training-Free Optical Flow and Penrose-Noether Circuits for Abnormal Cardiac Motion"* (under review).

- **Global score.** Classical optical flow (OpenCV Farnebäck) carries the end-diastolic (ED) outline to end-systole (ES); the area change ranks the hearts. No training, 0.06 s per 25-frame window on one CPU core.
- **Regional score.** Penrose-Noether circuits: one small network (0.024 M parameters), trained on normal hearts only and shared over all wall wedges, scores each wedge.
- **Deviation score.** Distance of a heart's motion features to the distribution of normal training hearts, high in both tails (for hearts that contract normally or more, such as hypertrophic hearts).

Nothing is trained on EF, end-systole or disease labels. EF is used only to select the normal training hearts and to evaluate.

## Two ways to use this repository

| You want to | Use | Needs |
|---|---|---|
| **Score your own videos** | the browser demo ([on Hugging Face Spaces](https://huggingface.co/spaces/JPM-LAS-2024/live-long-and-contract), code in `demo/web/`), or `inference/` (Python, command line) | the weights from the model hub (below); a CPU is enough |
| **Reproduce the paper** | `scripts/`, `configs/` (see "Reproducing the paper") | the public datasets, a GPU with about 16 GB, about a day of compute for everything |

## Repository layout

| Path | Content |
|---|---|
| `inference/` | Ready-to-use scoring: optical-flow deficit score (no weights), circuit wedge scores, deviation score, command line `predict.py` |
| `demo/web/` | In-browser demo (OpenCV.js + onnxruntime-web; no server): `index.html`, `app.js`, `llc.js` (port of `inference/`) |
| `demo/app.py` | The same demo as a Gradio app, for running locally (`python demo/app.py`) |
| `model_cards/` | Model cards of the released weights |
| `src/` | Data loaders (`datasets/`), registration U-Net and warping (`models/`), circuit losses (`losses/`), motion features (`metrics/`) |
| `scripts/` | Training, evaluation, baselines and paper figures (run as modules from the repository root) |
| `configs/` | Training configurations of the learned tracker |
| `tests/` | Unit tests (`pytest tests`) |
| `paper/tables/` | Result files and tables the paper's figures are drawn from |

`scripts/` also contains exploratory experiments from development that are not in the paper. The scripts used for the paper are listed below.

## Scoring your own videos

The optical-flow deficit score needs no weights:

```python
from inference.core import deficit_score      # window: (25,112,112) ED->ES, z-scored; ed_mask: (112,112) bool
score = deficit_score(window, ed_mask)         # -(1 - A_ES / A_ED); higher = less contraction
```

The circuits, the deviation score and the automatic ED outline need trained weights. We release models trained on the normal hearts of **CAMUS** (apical four-chamber echo, [huggingface.co/JPM-LAS-2024/live-long-and-contract-camus](https://huggingface.co/JPM-LAS-2024/live-long-and-contract-camus)) and **ACDC** (short-axis cine MRI, [huggingface.co/JPM-LAS-2024/live-long-and-contract-acdc](https://huggingface.co/JPM-LAS-2024/live-long-and-contract-acdc)) on the Hugging Face model hub, under CC BY-NC-SA 4.0 for non-commercial research (see `LICENSE-WEIGHTS.md`):

```bash
PYTHONPATH=. python -m inference.predict video.avi --model llc_camus.pt --ed 0 --es 14 --outline ed_outline.png --out result.png
```

The ED and ES frames and the ED outline are optional; without them the U-Net finds them, which is less accurate (on the CAMUS test set the optical-flow AUROC drops from 0.91 with expert outlines and known frames to 0.84 fully automatic).

`scripts/export_release_models.py` rebuilds these files from the trained models, and `scripts/export_onnx.py` exports them to ONNX for the browser demo (checked against PyTorch to within 5e-4). Models trained on EchoNet-Dynamic and EchoNet-Pediatric are not released (their research use agreement does not cover sharing derived models), so the paper's HMC-QU localisation numbers, which use the adult EchoNet models, can only be reproduced by training them (`scripts/seed_run.py`).

## Installation

```bash
git clone https://github.com/ividja/live-long-and-contract && cd live-long-and-contract
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests
```

Some baselines run in separate environments, expected under `external/`:

| Environment | Used for | Extra packages |
|---|---|---|
| `external/ev` | EchoNet R(2+1)D-18, 3D ResNet, ResNet-Transformer, U-Net baselines; EchoCLIP and EchoFM features | `torch`, `torchvision`, `open_clip_torch`, `huggingface_hub`, the EchoFM repository (Kim et al., 2025) in `external/echofm_repo`, the released EchoNet-Dynamic weights in `external/echonet_weights/` |
| `external/bp` | BiomedParse v2 (zero-shot ED outlines, BiomedParse area baseline) | the [BiomedParse](https://github.com/microsoft/BiomedParse) repository in `external/BiomedParse` and its checkpoint `external/biomedparse_v2.ckpt` |

## Data

All datasets are public; download them from their providers and place them under `data/`:

| Dataset | Role | Expected location |
|---|---|---|
| [EchoNet-Dynamic](https://echonet.github.io/dynamic/) | source and target (adult A4C) | `data/EchoNet/raw/EchoNet-Dynamic` |
| [EchoNet-Pediatric](https://echonet.github.io/pediatric/) | source and target (pediatric A4C and PSAX) | `data/EchoNetPediatric/echonetpediatric` |
| [CAMUS](https://www.creatis.insa-lyon.fr/Challenge/camus/) | source and target (adult A4C) | `data/camus/CAMUS_public` |
| [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/) | source and target (cine MRI) | `data/acdc/ACDC` |
| [HMC-QU](https://www.kaggle.com/datasets/aysendegerli/hmcqu-dataset) | zero-shot infarct localisation | `data/hmcqu_raw/extracted` |
| [EchoNet-LVH](https://echonet.github.io/lvh/) | zero-shot septal hypertrophy | via `scripts/lvh_download.py` (needs your own download URL, see the script) |

`scripts/build_caches.py` writes the 112 × 112, 25-frame ED→ES windows of the five benchmark datasets to `data/cache/`; `scripts/build_hmcqu.py`, `scripts/build_hmcqu_raw112.py` and `scripts/lvh_cache.py` do the same for HMC-QU and EchoNet-LVH. Trained models go to `runs/`, results to `reports/`.

Create the output folders once with `mkdir -p data/cache runs reports logs`. Two environment variables guard the protocol: test splits are only read with `TPN_ALLOW_TEST=1`, and the learned parts see normal hearts only with `TPN_NORMALS_ONLY=1`. Run everything from the repository root with `PYTHONPATH=.`, for example

```bash
TPN_ALLOW_TEST=1 TPN_NORMALS_ONLY=1 PYTHONPATH=. .venv/bin/python -m scripts.rev_optflow
```

## Compute

Times measured on one NVIDIA RTX 4090 (24 GB); training the learned parts used about 13 GB of GPU memory.

| Step | Time |
|---|---|
| Data caches (`build_caches.py`), all five datasets | about 1 h, CPU |
| Optical-flow score, all five test sets | no training; 0.06 s per window on one CPU core (about 6 min in total) |
| Learned tracker, one source (4,000 steps) | 7-8 min |
| U-Net on normal ED outlines, one source (40 epochs) | 20 s (CAMUS) to 5 min (adult) |
| One seed of the whole learned pipeline, one source, scored on all targets (`seed_run.py`) | 11 min (CAMUS) to 25 min (adult) |
| All 25 source-seed runs | about 6 h |
| Supervised EchoNet baseline, one source | about 10 min |
| EchoCLIP / EchoFM features, one dataset | about 25 min |
| BiomedParse on all frames, one dataset | about 1 h |

The optical-flow scores are deterministic and reproduce exactly. The learned parts use non-deterministic GPU kernels, so a rerun of a seed differs slightly from ours (AUROC within 0.04 per cell, mostly within 0.02, in our check); means over five seeds are stable.

## Reproducing the paper

| Paper item | Scripts |
|---|---|
| Optical-flow deficit score (Eq. 1), all targets | `rev_optflow.py` |
| Learned tracker, U-Net trained on normal ED outlines, circuits, per seed and source | `seed_run.py` (uses `train_baseline.py`, `seg_ed.py`) |
| Supervised baselines | `matrix_supervised.py`, `baseline_train.py` (EchoNet, 3D ResNet, ResNet-Transformer, U-Net); `fm_features.py` + `fm_head.py` (EchoCLIP, EchoFM) |
| Label-free baselines | `rev_bp_allframes.py` + `rev_bp_runner_vol.py` (BiomedParse area), `rev_ae.py` (autoencoder); queue: `run_review.sh` |
| Tab. 1, Fig. 2 (comparison, critical difference, outline source) | `seed_analysis.py`, `rev_inject.py`, `cell_stats.py`, `paper_seed_tables.py`, `paper_cd.py`, `rev_flow.py` (`bp` variant), `paper_figures.py` |
| Tab. 2 (ablation) | `rev_inject.py` (flow combinations), `rev_noinc.py` (tracker without incompressibility), `paper_seed_tables.py` |
| Fig. 1 (method scheme) | `make_method_scheme.py` |
| Fig. 3 (qualitative HMC-QU maps) | `paper_qualitative5.py`, `paper_qualitative_plot.py` |
| Fig. 4a (ACDC, deficit and deviation score) | `acdc_flag_seeds.py`, `rev_flow_acdc_dev.py` |
| Fig. 4b (EchoNet-LVH) | `lvh_download.py`, `lvh_cache.py`, `lvh_wall.py`, `echoclip_lvh.py`, `lvh_fig_numbers.py` |
| Fig. 4c and localisation results (HMC-QU) | `build_hmcqu.py`, `build_hmcqu_raw112.py`, `hmcqu_seeds.py` (circuits), `hmcqu_ouyang.py` (EchoNet zero-shot and fine-tuned), `rev_optflow_hmcqu.py` and `rev_flow_hmcqu_fixed.py` (flow per wedge), `rev_hmcqu_learned.py` (U-Net and autoencoder per wedge), `rev_hmcqu_json.py`, `rev_cheap.py` (bootstrap intervals) |
| Fig. 5 (sensitivity) | `rev_flow.py` (window, algorithm, outline errors, noise, frame rate), `ring_sweep.py` + `ring_sweep_agg.py` (ring width), `acdc_flag_wasserstein_test.py`, `echo_flag_wasserstein_test.py` (distances) |
| Appendix (outline source, heart rate) | `outline_table.py`, `outline_table_agg.py`, `paper_outline_app.py`; heart rate: `hr_estimate.py`, `hr_hmcqu.py`, `hr_tracker.py`, `hr_robust.py`, `hr_heads_robust.py` (figure drawn by `paper_figures.py`) |

All figure scripts read the result files in `paper/tables/` and `reports/`, and write to `paper/figures/`. The paper's LaTeX source is not part of this repository.

## Citation

If you use the code, models or demo, please cite:

```bibtex
@misc{mueller2026livelong,
  title  = {Live Long and Contract: Training-Free Optical Flow and Penrose-Noether Circuits for Abnormal Cardiac Motion},
  author = {M{\"u}ller, Johanna P. and Baugh, Matthew and Wright, Robert and Bonnici, John and Myles, James and Day, Thomas G. and Razavi, Reza and Kainz, Bernhard},
  year   = {2026},
  note   = {Under review},
  url    = {https://github.com/ividja/live-long-and-contract}
}
```

## Licence

Code: MIT (`LICENSE`). Released weights: CC BY-NC-SA 4.0, non-commercial research only, inherited from the training data (`LICENSE-WEIGHTS.md`). The datasets are not redistributed; obtain them from their providers under their own terms.
