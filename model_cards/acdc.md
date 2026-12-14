---
license: cc-by-nc-sa-4.0
tags:
- cardiac-mri
- cardiac-motion
- optical-flow
- anomaly-detection
- medical-imaging
library_name: pytorch
extra_gated_prompt: "These weights were trained on the ACDC dataset (CC BY-NC-SA 4.0, strictly non-commercial scientific research). By downloading them you agree to use them only for non-commercial research, not for clinical decisions, and to cite the ACDC dataset and our paper."
extra_gated_fields:
  I will use the weights only for non-commercial research: checkbox
  I will not use the outputs for clinical decisions: checkbox
---

# Live Long and Contract, ACDC models

Models for the paper *"Live Long and Contract: Training-Free Optical Flow and Penrose-Noether Circuits for Abnormal Cardiac Motion"* (under review). Code: [github.com/ividja/live-long-and-contract](https://github.com/ividja/live-long-and-contract). In-browser demo: [huggingface.co/spaces/JPM-LAS-2024/live-long-and-contract](https://huggingface.co/spaces/JPM-LAS-2024/live-long-and-contract).

## What is in the file

`llc_acdc.pt` (one PyTorch file, about 100 MB) holds models trained **on normal hearts only** (the NOR group) of the ACDC training split (mid-ventricular short-axis cine MRI slices):

| Part | Parameters | Use |
|---|---|---|
| Learned tracker (registration U-Net) | 7.8 M | motion fields for the circuits and the deviation score |
| U-Net trained on normal ED outlines | 17.5 M | proposes the end-diastolic (ED) outline of the left-ventricular cavity |
| Penrose-Noether circuit, shared over 6 wall wedges | 0.024 M | per-wedge score of abnormal wall motion |
| Statistics of the normal training hearts | – | reference for z-scores and percentiles |

The global deficit score uses classical optical flow and needs no weights. No image or outline of any heart is stored in the file.

## Use

```bash
PYTHONPATH=. python -m inference.predict slice.npy --model llc_acdc.pt --ed 0 --es 10 --outline ed_outline.png --out result.png
```

Input: one mid-ventricular short-axis cine MRI slice as a (frames, height, width) array, with the ED and ES frames and the ED outline of the left-ventricular cavity (the U-Net can propose the outline). `Bundle.score_patient` averages the deviation features over the slices of a patient, as in the paper. Output: the area change under optical flow and its percentile among normal training hearts, six wedge scores (higher = less motion than normal) and the deviation score.

## Results of this file

AUROC on the official ACDC test split (50 patients, human ED outlines, slices averaged per patient):

| Score | AUROC |
|---|---|
| Optical-flow deficit score, EF < 40 % vs ≥ 50 % (no weights; same as the paper) | 0.996 |
| Circuit, mean over wedges, EF < 40 % vs ≥ 50 % | 0.972 |
| Deviation score, hypertrophic cardiomyopathy vs normal | 0.92 |
| Deviation score, dilated cardiomyopathy / infarction / abnormal right ventricle vs normal | 0.99 / 1.00 / 0.94 |

These match seed 0 of the paper (the paper reports the mean over five seeds, HCM 0.94).

The circuits here are trained on the slices of 16 normal training patients only.

## Training data and licence

Trained on ACDC (O. Bernard et al., IEEE TMI 37(11):2514-2525, 2018, doi:10.1109/TMI.2018.2837502), distributed under CC BY-NC-SA 4.0 for strictly non-commercial scientific research. The weights carry the same licence and terms. Please cite the ACDC paper and ours.

## Limitations

- Research use only; not a medical device and not for clinical decisions.
- Trained on short-axis cine MRI of 16 normal patients from one centre; other sequences, scanners or slice positions can shift the scores.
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
