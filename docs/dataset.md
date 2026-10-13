# Dataset

## Source

For the plate detection model I used the "license plate detection" dataset by
ayesha, found on Roboflow Universe. It is licensed under CC BY 4.0, so I can
use it as long as I credit the author.

- Task: object detection with one class (license plate)
- Format: YOLOv8 (one image + one `.txt` label file per image)
- Total size: 9,978 images

I did not include the dataset in this repository because of its size and its
license. To reproduce my work, download it from Roboflow Universe and place it
in `data/plates/`.

## Split

| Split | Images | Use |
|---|---|---|
| train | 8,710 | training |
| valid | 836 (878 plates) | validation during training |
| test | TODO (count with `ls`) | final evaluation |

## Label format

Each image has a `.txt` file with one line per plate:

    class x_center y_center width height

All values are between 0 and 1 (a fraction of the image size). Class `0` is the
license plate. The labels only give the position of the plate, not its text.
Reading the text is the job of the OCR step.

## What I noticed while checking the data

- Roughly half of the images show a full vehicle and the other half are
  close-ups of the plate. I kept both: the full vehicles teach the model to
  find a small plate in a big scene, which is my parking use case.
- Many images are near-duplicates (augmented variants of the same photo) spread
  across train, valid and test. Because of this, my validation scores are
  optimistic, and I do not treat them as real-world performance.
- Most plates are not Moroccan. I will measure the real performance on my own
  test images and videos.

## Training setup

- Model: YOLOv8n, pretrained on COCO and fine-tuned for one class
- 30 epochs, image size 640, batch size 16, early stopping patience of 10
- Hardware: Google Colab with a T4 GPU

## Credit

"license plate detection" by ayesha, Roboflow Universe, CC BY 4.0.
