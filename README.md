# Fruit Spoilage Detection System

A computer-vision system that decides whether a fruit is **fresh or rotten** from a photo or a live webcam feed. A convolutional neural network (CNN) classifies apples, bananas, oranges and grapes. A Tkinter desktop app lets you capture or load an image and see the prediction.

Built as the minor project for my Bachelor's in Computer Engineering (National College of Engineering, Nepal, 2024).

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow%2FKeras-FF6F00?logo=tensorflow&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white) ![Tkinter](https://img.shields.io/badge/GUI-Tkinter-blue)

## Results

Evaluated on a held-out test set of **900 images** (100 per class, 9 classes including "unknown"):

| Metric | Score |
|---|---|
| Accuracy | **98.0%** (882 / 900) |
| Precision (macro) | 98.0% |
| Recall (macro) | 98.0% |
| F1-score (macro) | 98.0% |

| Confusion matrix | Per-class scores |
|---|---|
| ![Confusion matrix](images/performance-2.png) | ![Per-class scores](images/performance-3.png) |

Most errors are between visually similar pairs, for example rotten grape predicted as fresh grape (5 images).

## How it works

![System block diagram](images/block-diagram.png)

1. **Pre-processing:** each training image goes through five pre-processing functions written from scratch in NumPy:
   - K-means colour segmentation
   - Grayscale conversion
   - Sobel edge detection
   - Random noise
   - Gamma shading
2. **Combined data generator:** Keras' `ImageDataGenerator` accepts only one `preprocessing_function`. We wrote a custom `Sequence` class (`ConcatenateGenerators`) that merges five generators, one per pre-processing step. The model therefore learns from every view of each image, and this noticeably improved accuracy.
3. **CNN:** two Conv2D + MaxPooling blocks, then a 128-unit dense layer with 10% dropout and a softmax output. Uses the Adam optimiser (learning rate 0.001), categorical cross-entropy loss, batch size 60, and 40×40 input images.
4. **Two-stage prediction in the app:** a gate model first rejects images that are not fruit (people, drawings). Then the classifier predicts one of 8 fresh or rotten classes.

<details>
<summary>Model architecture and training curves</summary>

![Model summary](images/architecture.png)
![Training curves](images/performance-1.png)
</details>

## Desktop app

![Prediction example](images/prediction-1.png)

Capture from a webcam or load an image, then press **Process**. Rotten predictions are shown in red and fresh ones in green.

## Running the app

```bash
pip install -r requirements.txt
python app.py               # default webcam
python app.py --camera 1    # external webcam
```

The trained model files are not included in this repo. Put them in `models/` as `gate_model.keras` and `fruit_model.keras`, or pass their paths with `--gate-model` and `--fruit-model`. To train your own, run `Final-Code-for-Minor-Project.ipynb` on a folder dataset laid out as `dataset/training_set/<class>/` and `dataset/test_set/<class>/`.

## Dataset

- Images collected by our team at different stages of spoilage
- [Fruits-360 (Kaggle)](https://www.kaggle.com/datasets/moltean/fruits) and other fresh/rotten fruit sets on Kaggle

## Repository contents

| File | What it is |
|---|---|
| `Final-Code-for-Minor-Project.ipynb` | Pre-processing, combined generator, CNN training and evaluation |
| `app.py` | Tkinter desktop app (cleaned-up version of the original GUI notebook) |
| `Gui_for_Minor_project.ipynb` | Original GUI notebook, kept for reference |
| `Project Report.md` | Abstract, aims, system design and conclusions |
| `images/` | Diagrams, results and screenshots from the report |

## Future work

- Real-time detection on video instead of single frames
- More fruit types
- Infrared or gas sensors for spoilage that is not visible on the surface

## Team

Aavash Adhikari · Abashesh Ranabhat · **Krisham Rai** · Sumnima Giri
