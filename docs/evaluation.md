# Detection evaluation (v1)

## Setup

I fine-tuned YOLOv8n for one class (license plate) on the Roboflow dataset
described in `dataset.md`. I trained for up to 30 epochs with early stopping
(patience 10), on a Google Colab T4 GPU. The numbers below come from the
validation split: 836 images containing 878 plates.

## Results

| Metric | Value |
|---|---|
| Precision | 0.975 |
| Recall | 0.945 |
| mAP50 | 0.971 |
| mAP50-95 | 0.673 |
| Inference time | about 2.5 ms per image (T4 GPU) |

- **Precision**: about 97.5% of the detections are real plates.
- **Recall**: the model finds about 94.5% of the plates.
- **mAP50**: overall score, a box counts as correct if it overlaps the real
  plate by at least 50%.
- **mAP50-95**: stricter score, averaged over overlap thresholds from 50% to
  95%. It is lower because it requires very precise boxes.

## Progress during training

After a single test epoch I had mAP50 = 0.856. After the full training it went
up to 0.971, and the box loss decreased from about 1.35 to about 1.02.

## Figures

All figures are in `evaluation/figures/`:

| File | What it shows |
|---|---|
| `results.png` | losses and metrics for each epoch |
| `results.csv` | the same values as a table |
| `confusion_matrix.png` | correct and wrong detections |
| `BoxPR_curve.png` | precision against recall |

## Limits of these results

- The dataset contains many near-duplicate images (augmented variants of the
  same photo) spread across train, valid and test. The model has probably seen
  very similar images during training, so these scores are optimistic.
- Most plates in the dataset are not Moroccan.
- These numbers measure detection only. The text of the plate is read later by
  the OCR step, which still has to be evaluated.

## Next steps

1. Test the model on my own photos and videos of Moroccan plates.
2. Report recall on these videos as the real-world result.
3. Evaluate the OCR (full-plate accuracy and character error rate).
4. Measure the processing time per frame on my own computer.
