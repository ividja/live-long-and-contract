# Licence of the released model weights

The code in this repository is MIT-licensed (see `LICENSE`). The trained weights are **not** part of the repository; they are released on the Hugging Face model hub under different terms, because they were trained on datasets with their own licences.

| Weights | Trained on | Licence of the weights |
|---|---|---|
| `llc_camus.pt` | normal hearts of the CAMUS training split | CC BY-NC-SA 4.0, non-commercial scientific research only |
| `llc_acdc.pt` | normal (NOR) patients of the ACDC training split | CC BY-NC-SA 4.0, non-commercial scientific research only |

Both datasets are distributed under CC BY-NC-SA 4.0 with the additional term that they may be used strictly for non-commercial scientific research. The weights are released under the same licence and terms. If you use them, cite the dataset as well as our paper:

- CAMUS: S. Leclerc et al., "Deep Learning for Segmentation using an Open Large-Scale Dataset in 2D Echocardiography", IEEE Transactions on Medical Imaging 38(9):2198-2210, 2019. doi:10.1109/TMI.2019.2900516
- ACDC: O. Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?", IEEE Transactions on Medical Imaging 37(11):2514-2525, 2018. doi:10.1109/TMI.2018.2837502

Models trained on EchoNet-Dynamic and EchoNet-Pediatric (including the adult models behind the HMC-QU localisation results of the paper) are not released: the Stanford research use agreement of these datasets does not cover sharing derived models.

The weights are for research only and must not be used for clinical decisions.
