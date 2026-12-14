---
license: cc-by-nc-sa-4.0
tags:
- echocardiography
- cardiac-motion
- optical-flow
- anomaly-detection
- medical-imaging
library_name: pytorch
extra_gated_prompt: "These weights were trained on the CAMUS dataset (CC BY-NC-SA 4.0, strictly non-commercial scientific research). By downloading them you agree to use them only for non-commercial research, not for clinical decisions, and to cite the CAMUS dataset and our paper."
extra_gated_fields:
  I will use the weights only for non-commercial research: checkbox
  I will not use the outputs for clinical decisions: checkbox
---

# Live Long and Contract, CAMUS models

Models for the paper *"Live Long and Contract: Training-Free Optical Flow and Penrose-Noether Circuits for Abnormal Cardiac Motion"* (under review). Code: [github.com/ividja/live-long-and-contract](https://github.com/ividja/live-long-and-contract). In-browser demo: [huggingface.co/spaces/JPM-LAS-2024/live-long-and-contract](https://huggingface.co/spaces/JPM-LAS-2024/live-long-and-contract).

## What is in the file

`llc_camus.pt` (one PyTorch file, about 100 MB) holds models trained **on normal hearts only** (EF ≥ 50 %) of the CAMUS apical four-chamber training split:

| Part | Parameters | Use |
|---|---|---|
| Learned tracker (registration U-Net) | 7.8 M | motion fields for the circuits and the deviation score |
| U-Net trained on normal ED outlines | 17.5 M | proposes the end-diastolic (ED) outline of the left-ventricular cavity |
| Penrose-Noether circuit, shared over 6 wall wedges | 0.024 M | per-wedge score of abnormal wall motion |
| Statistics of the normal training hearts | – | reference for z-scores and percentiles |

The global deficit score uses classical optical flow and needs no weights. No image or outline of any heart is stored in the file.

## Use

```bash
PYTHONPATH=. python -m inference.predict video.avi --model llc_camus.pt --ed 0 --es 14 --outline ed_outline.png --out result.png
```

The ED and ES frames and the ED outline are optional; without them the U-Net finds them, which is less accurate (on the CAMUS test set the optical-flow AUROC drops from 0.91 with expert outlines and known frames to 0.84 fully automatic).

Input: an apical four-chamber video. Output: the area change under optical flow and its percentile among normal training hearts, six wedge scores (higher = less motion than normal) and the deviation score.

## Results of this file

Optical flow uses the human ED outline, as in the paper; the circuit and deviation scores use this file. AUROC on the official CAMUS test split (EF < 40 % vs ≥ 50 %, 34 patients):

| Score | AUROC |
|---|---|
| Optical-flow deficit score (no weights; same as the paper) | 0.909 |
| Same, fully automatic (ED/ES frames and outline from this file's U-Net) | 0.842 |
| Circuit, mean over wedges | 0.723 |
| Deviation score | 0.614 |
| Circuit, regional localisation on HMC-QU (zero-shot, infarcted vs other segments) | 0.627 |

The paper's HMC-QU localisation result (regional AUROC 0.69) uses models trained on EchoNet-Dynamic, which are not released (see below). The CAMUS circuits here are trained on 141 normal windows only.

## Training data and licence

Trained on CAMUS (S. Leclerc et al., IEEE TMI 38(9):2198-2210, 2019, doi:10.1109/TMI.2019.2900516), distributed under CC BY-NC-SA 4.0 for strictly non-commercial scientific research. The weights carry the same licence and terms. Please cite the CAMUS paper and ours.

## Limitations

- Research use only; not a medical device and not for clinical decisions.
- Trained on 141 normal adult A4C windows from one centre; other views, children, or other scanners can shift the scores.
- The scores are relative to the normal training hearts; they are not ejection-fraction estimates.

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
