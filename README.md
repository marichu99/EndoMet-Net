# EndoMet-Net

**Detecting endometriosis in laparoscopic video frames, evaluated on new patients.**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/marichu99/EndoMet-Net/blob/main/notebooks/EndoMet-Net_training_and_evaluation.ipynb)
[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-EndoMet--Net-yellow)](https://huggingface.co/MABERAMABERA/EndoMet-Net)

> **Research use only.** EndoMet-Net is not a medical device and must not be used for clinical decisions.

EndoMet-Net looks at a single frame from a laparoscopic (keyhole) surgery video and estimates whether visible
endometriosis is present. It is an ensemble of three ConvNeXt-Tiny models fine-tuned on the public
[GLENDA v1.0](https://ftp.itec.aau.at/datasets/GLENDA/) dataset, and it was evaluated with a strict protocol:
every test patient is unseen during training.

## Results

3-fold cross-validation, **grouped by surgery** (no patient appears in both training and test data within a fold).
Frame-level unless stated.

| Metric (%) | Mean ± SD | Fold 0 | Fold 1 | Fold 2 |
|---|---|---|---|---|
| AUC | 96.1 ± 4.1 | 91.3 | 98.5 | 98.4 |
| Sensitivity | 93.5 ± 4.2 | 88.8 | 97.0 | 94.8 |
| Specificity | 89.0 ± 8.6 | 79.4 | 96.1 | 91.6 |
| Macro-F1 | 89.6 ± 6.3 | 82.4 | 94.2 | 92.3 |
| Balanced accuracy | 91.3 ± 6.4 | 84.1 | 96.5 | 93.2 |
| Accuracy | 92.5 ± 5.3 | 86.6 | 96.9 | 94.0 |
| Sequence-level macro-F1 | 84.8 ± 7.5 | 78.9 | 93.3 | 82.2 |

In plain terms: of every 100 frames showing endometriosis, the model flags about 94; of every 100 healthy frames,
it correctly clears about 89.

### Backbone comparison (binary task)

| Backbone | Pretraining | Macro-F1 | AUC | Folds run |
|---|---|---|---|---|
| **ConvNeXt-T** (released) | ImageNet-22k | **89.7 ± 6.3** | **96.1** | 3 |
| SurgeNet ConvNeXtV2-T | Surgical video, self-supervised* | 85.9 ± 6.9 | 93.5 | 3 |
| EfficientNet-B0 | ImageNet-1k | 77.9 | 89.2 | 1 |
| MobileNetV3-L | ImageNet-1k | 72.0 | 85.7 | 1 |

\* SurgeNet's pretraining collection lists GLENDA among its public sources. It was pretrained without labels, so it
never saw GLENDA's lesion classes or masks, but it may have seen GLENDA images, including frames from our test folds.

### Additional experiment: lesion type (4 classes)

Classifying *which* type of endometriosis is visible (peritoneum, ovary, uterus, deep infiltrating endometriosis) is
much harder. ConvNeXt-T, same strict protocol:

| Setting | Macro-F1 (%) |
|---|---|
| Whole frames | 51.1 ± 11.9 |
| Whole frames, averaged per sequence | 48.7 ± 6.6 |
| Lesion crops, **given the expert's lesion location** (upper bound, not usable on new video) | 62.8 ± 6.9 |

Ovarian lesions are recognised well; deep infiltrating endometriosis is often confused with peritoneal lesions,
and the uterus class has only about 6 patients.

## Use the model

The weights (three files of about 111 MB) are hosted on
[Hugging Face](https://huggingface.co/MABERAMABERA/EndoMet-Net) because they exceed GitHub's file-size limit.

```bash
pip install -r requirements.txt
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('MABERAMABERA/EndoMet-Net'))"
# prints the download folder, e.g. ~/.cache/huggingface/hub/.../snapshots/<hash>
python <download-folder>/inference.py path/to/frame.jpg
```

Output example: `frame.jpg: endometriosis  (P(endometriosis) = 0.913)`

The same `inference.py` and `config.json` are in [`model/`](model/) for reference. Each prediction averages the three
fold models, each applied to the frame and its mirror image.

## Reproduce the training

1. Download **GLENDA v1.0** from the [official page](https://ftp.itec.aau.at/datasets/GLENDA/) (CC BY-NC 4.0). The
   dataset is not redistributed here.
2. Open the notebook in Colab (badge above) with a GPU runtime (a T4 is enough).
3. In the download cell set `TASK = "binary"`; in the benchmark cell set `RUN_MODELS = ["ConvNeXt-T"]` and
   `FOLDS_TO_RUN = range(3)`.
4. Run all cells. About 25 minutes per fold on a T4. Results and checkpoints are saved to Google Drive, and the
   benchmark resumes after a disconnect.

The notebook also contains the lesion-type tasks, a binary warm-up option (progressive training), lesion-crop
fine-tuning, a leakage check, a shortcut probe and the publishing cell used for the Hugging Face release.

## Data and evaluation protocol

- **Data:** 5,049 frames from GLENDA v1.0: 302 lesion sequences (labelled from expert keyframe masks) and 27
  no-pathology sequences, at most 40 evenly spaced frames per sequence, from an estimated 156 surgeries.
- **Split:** 3-fold cross-validation, stratified by class and grouped by surgery.
- **Patient grouping:** GLENDA does not provide patient identifiers. Surgeries were approximated as groups of videos
  with consecutive IDs, merged further when they shared an identical frame (perceptual hash) or a near-identical frame
  (cosine similarity of ImageNet-pretrained ConvNeXt-T embeddings > 0.95).
- **Training:** ConvNeXt-Tiny (timm `convnext_tiny.fb_in22k_ft_in1k`), 384x384 input, head-only phase then full
  fine-tuning with a lower backbone learning rate, AdamW, cosine schedule, label smoothing, class-balanced sampling,
  augmentation without hue changes, mixed precision.

Why grouping matters: frames of the same surgery look almost identical. If they are split randomly across training
and test sets, a model can score well by recognising the patient rather than the disease.

## Disclosures and limitations

- **Near-duplicate analysis.** After grouping, we measured each held-out frame's highest similarity to any training
  frame (fold 0): 0.0% of held-out frames had a training match above 0.95, 0.4% above 0.93 and 9.2% above 0.90
  (median 0.862). Visual inspection of the most similar pairs (about 0.94) suggested that a small number of held-out
  frames may still show the same surgical scene as training frames under different video IDs. A sensitivity analysis
  with a stricter threshold (0.92) has not yet been run, so the reported performance may be slightly optimistic.
- **Model selection.** The training epoch was chosen by early stopping on each fold's held-out data, which can also
  make the scores slightly optimistic.
- **Shortcut checks.** All frames share one resolution (640x360), and no-pathology video IDs fall within the range of
  lesion video IDs. A shortcut probe and Grad-CAM saliency analysis have not yet been performed.
- **Small healthy class.** No-pathology frames come from about 18 surgeries, so specificity rests on few patients.
- **Single source.** All data come from one dataset; performance on other hospitals, cameras or populations is unknown.
- **Frame labels.** Frames inherit the label of their sequence's expert-annotated keyframe; a lesion may be partly
  hidden or out of view in some frames.

## License

- **Code** in this repository: [MIT](LICENSE).
- **Model weights** (Hugging Face): CC BY-NC 4.0, following the GLENDA dataset license. Non-commercial use only.
- **GLENDA dataset:** not included; see its [official page](https://ftp.itec.aau.at/datasets/GLENDA/) for terms.

## Citations

- A. Leibetseder, S. Kletz, K. Schoeffmann, S. Keckstein, J. Keckstein. *GLENDA: Gynecologic Laparoscopy Endometriosis
  Dataset.* MultiMedia Modeling (MMM) 2020.
- Z. Liu et al. *A ConvNet for the 2020s.* CVPR 2022.
- R. Wightman. *PyTorch Image Models (timm).* https://github.com/huggingface/pytorch-image-models
- T. Jaspers et al. *SurgeNet* (backbone comparison only). https://github.com/TimJaspers0801/SurgeNet

## Repository layout

```
EndoMet-Net/
├── README.md
├── LICENSE                     # MIT (code); weights are CC BY-NC 4.0 on Hugging Face
├── requirements.txt
├── model/
│   ├── inference.py            # predict on frames (weights downloaded from Hugging Face)
│   └── config.json
└── notebooks/
    └── EndoMet-Net_training_and_evaluation.ipynb
```

Maintained by [@marichu99](https://github.com/marichu99).
