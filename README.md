# Multimodal Machine Learning: Audio, Image, and Text Classification

## Project Overview

This project explores machine-learning workflows across three different data modalities: speech audio, natural images, and emotion-related text. It builds separate data-processing and classification pipelines for each modality, then evaluates their performance using reproducible experiments.

The implementation focuses on data preparation, metadata validation, fixed-length feature representation, leakage-safe preprocessing, balanced sampling, model selection, statistical evaluation, and an optional late-fusion utility for aligned multimodal predictions.

The notebook is designed to run in **Google Colab** and can also discover datasets from a local working directory.

## Datasets

The project uses three supplied datasets:

| Modality | Dataset | Purpose |
|---|---|---|
| Audio | SAVEE | Speech emotion recognition from `.wav` recordings |
| Image | CIFAR-10 | Image classification using RGB image features |
| Text | DAIR Emotion | Emotion classification from text records |

The datasets are supplied separately and are not included in this repository. Place the supplied data archive or extracted dataset folders in the notebook's data search location before running the experiments.

### Dataset details observed in the executed notebook

- **SAVEE:** 480 audio records across seven emotion labels: anger, disgust, fear, happiness, neutral, sadness, and surprise.
- **CIFAR-10:** 10 image classes.
- **DAIR Emotion:** six emotion classes, using the supplied train, validation, and test CSV files.

## Methodology

### 1. Data preparation and validation

- Extract and locate the supplied data files.
- Build structured manifests for audio, image, and text samples.
- Parse SAVEE speaker and emotion information from audio filenames.
- Match CIFAR-10 image identifiers with their labels.
- Validate records, remove invalid entries where required, and audit missing values, duplicate identities, and class distributions.
- Create reproducible data partitions while respecting the selected course-level configuration.

### 2. Feature representation

**Image features**

- Divide each RGB image into a 4 × 4 spatial grid.
- Calculate the mean RGB values for each grid cell (48 values).
- Compute an eight-bin gradient-orientation histogram weighted by gradient magnitude.
- Concatenate the features into a **56-dimensional image descriptor**.

**Audio features**

Audio is processed in 25 ms frames with a 10 ms hop. For each frame, the pipeline computes:

- Root mean square (RMS)
- Zero-crossing rate
- Spectral centroid
- Spectral bandwidth
- 85% spectral rolloff
- Spectral flatness

The mean and standard deviation of these six frame-level features form a **12-dimensional audio descriptor**. The implementation handles short and silent signals while keeping the output finite.

**Text features**

- Learn a TF-IDF vocabulary from training text only.
- Transform text into dense numeric feature arrays.
- Keep the learned vocabulary unchanged when transforming validation or test text.

**Standardization**

Z-score statistics are learned from the training partition and then applied to validation and test data. Zero-variance features are handled to avoid non-finite values.

### 3. Dimensionality reduction and feature selection

The notebook supports two configurations:

- **3xx configuration:** PCA is fitted using training data only, then applied to validation and test data.
- **5xx configuration:** a bootstrap-based feature panel ranks features using mutual information on training data only. Features are selected by selection frequency, with deterministic tie-breaking.

The executed notebook is configured for **5xx**.

### 4. Balanced sampling and batch generation

- Select a requested number of unique training examples.
- Allocate the sampling budget fairly across classes, redistributing unused places when a class does not have enough examples.
- Support deterministic sampling through a fixed random seed.
- Generate mini-batches that cover selected rows exactly once per iteration.

The 5xx sampling path combines model uncertainty with diversity among selected examples.

### 5. Model training and evaluation

The classification pipeline compares three model families:

- Logistic Regression
- Linear Support Vector Classifier (LinearSVC)
- Random Forest

Model selection is performed using validation data. The selected model is refitted on the combined training and validation partitions, and the locked test set is used only for final evaluation.

Evaluation includes:

- Accuracy
- Macro-F1 score
- Balanced accuracy
- Per-class recall
- Confusion matrix
- Bootstrap confidence intervals for macro-F1
- Additional level-specific learning-curve or robustness evidence

The candidate grid and experiment records are generated programmatically rather than relying on manually entered scores.

### 6. Optional multimodal late fusion

A reusable late-fusion function combines class-probability matrices from multiple modalities using normalized weights. Fusion is valid only when the probability blocks refer to the **same examples and the same class order**.

The supplied SAVEE, CIFAR-10, and DAIR datasets are not sample-aligned. Therefore, their rows must not be treated as corresponding multimodal observations. The fusion function is intended for genuinely aligned prediction outputs.

## Experimental Results

The uploaded notebook contains an executed end-to-end run with the following test-set results:

| Modality | Selected model | Test accuracy | Macro-F1 | Balanced accuracy |
|---|---|---:|---:|---:|
| SAVEE audio | `linearsvc_bal_c01` | 21.67% | 15.55% | 22.86% |
| CIFAR-10 image | `logreg_c03` | 44.13% | 42.91% | 43.16% |
| DAIR Emotion text | `linearsvc_bal_c03` | 84.40% | 79.00% | 81.10% |

These values are the results stored in the current notebook execution. They are experiment-specific and may vary if the data, configuration, or candidate models are changed. The SAVEE result in particular indicates that performance is uneven across emotion classes; consult the notebook's per-class recall and confusion matrix for further detail.

## Technologies and Libraries

- Python
- NumPy
- Pandas
- Pillow (PIL)
- SciPy
- scikit-learn
- Jupyter Notebook / Google Colab

## Repository Structure

```text
multimodal-machine-learning/
├── MT26030_a2.ipynb
└── README.md
```

## Running the Notebook

### Google Colab

1. Open `MT26030_a2.ipynb` in Google Colab.
2. Upload or mount the supplied dataset archive/folders in the Colab environment.
3. Run the setup and data-discovery cells.
4. Confirm that SAVEE, CIFAR-10, and DAIR Emotion data are detected.
5. Run the notebook cells in order.

### Local Jupyter environment

Install the required Python packages:

```bash
pip install numpy pandas pillow scipy scikit-learn jupyter
```

Start Jupyter:

```bash
jupyter notebook
```

Open `MT26030_a2.ipynb` and make the supplied datasets available beneath the working directory. The notebook searches the current working directory by default.

If the data is stored in a different location, set `A2_DATA_ROOT` to the directory containing `data.zip` or the extracted course data before running the setup cells.

## Reproducibility and Data Leakage Prevention

- Randomized operations use a fixed seed.
- Sampling is reproducible.
- TF-IDF vocabulary, standardization statistics, PCA, and feature ranking are learned from training data only.
- Model selection uses validation metrics.
- The test set is reserved for final evaluation.
- The notebook includes quick checks for data preparation, feature shapes, finite values, and sampling behavior.

## Author

**Arush Samanth**  
M.Tech, Computer Science and Engineering  
IIIT Delhi
