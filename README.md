# Pixel and subpixel marker displacement estimation with a multi-stage CNN

## Introduction

This project implements a multi-stage convolutional neural network (CNN) pipeline for pixel and subpixel marker displacement estimation in camera-based force/torque sensors as an alternative to conventional digital image correlation (DIC).

With only **52 original images** available, rotation-based directional decomposition and coarse-to-fine displacement estimation were introduced to reduce classification complexity and training data requirements.

The pipeline consists of three successive CNNs operating at different displacement resolutions, with intermediate displacement compensation between stages.

| Network | Task | Resolution | Classes |
| --- | --- | --- | --- |
| F-CNN | Coarse estimation | 10 pixels | 5 |
| S-CNN | Fine estimation | 1 pixel | 10 |
| T-CNN | Subpixel estimation | 0.1 pixel | 10 |

The work includes image preprocessing, dataset preparation, CNN architecture design, hyperparameter tuning, and experimental performance evaluation.

## Installation

The scripts use the Keras 2 API. Python 3.10 is recommended.

Install the required Python packages:

```bash
pip install "tensorflow==2.15.*" "keras==2.15.*" "numpy<2" scipy pandas openpyxl Pillow matplotlib scikit-learn h5py
```

## Repository Structure

1. `CNN_final.py` — Main implementation of the multi-stage CNN pipeline.
   - Image preprocessing and subset extraction.
   - Dataset preparation and rotation-based directional decomposition.
   - CNN architecture definition and training.
   - Displacement compensation and prediction.
   - Performance evaluation.

2. `Datasets_50x50_F_F.npz` — Preprocessed dataset containing input samples and corresponding displacement labels for the three CNNs using 50 × 50 pixel subsets.

3. `parameter_tuning.py` — Visualization of the recorded hyperparameter tuning results, including classification accuracy, displacement estimation errors, and computational efficiency.

4. `parameter_tuning.docx` — Documentation of the hyperparameter experiments and corresponding network configurations.

5. `Readme.pdf` — Detailed documentation of the implementation, self-defined functions, input and output formats, and usage instructions.

## Usage

Set `task_number` in `CNN_final.py` to select the desired operation.

| task_number | Operation |
| --- | --- |
| 0 | Dataset generation |
| 1 | CNN training |
| 2 | Performance evaluation |
| 3 | Displacement prediction |

Run the main script:

```bash
python CNN_final.py
```

To train a CNN using the provided dataset, set `task_number = 1` and select the corresponding dataset keys and model filename.

The raw experimental images, DIC spreadsheets, and pretrained models are not included. File paths and model configurations should be adjusted according to the available data.

## Hyperparameter Tuning

Six hyperparameters were systematically investigated using a One-Factor-at-a-Time (OFAT) parameter study.

- Subset Size
- Number of Basic Units
- Number of Convolutional Layers per Basic Unit
- Number of Fully Connected Layers
- Number of Convolutional Filters
- Convolutional Kernel Size

The network configurations were evaluated in terms of individual CNN classification accuracy, overall displacement estimation accuracy, and computational efficiency.

## Experimental Results

The following results were obtained using the selected network architecture with 80 × 80 pixel subsets.

| Evaluation Metric | Result |
| --- | --- |
| F-CNN Classification Accuracy | **97.569%** |
| S-CNN Classification Accuracy | **89.584%** |
| T-CNN Classification Accuracy | **82.636%** |
| Mean Absolute Percentage Error (MAPE) | **5.066%** |
| Processing Time per Image | **1.3134 s** |

The results reflect the experimental conditions of the original project and were not independently validated on a separate test dataset.

## Contact

[zhangboxuannick@gmail.com](mailto:zhangboxuannick@gmail.com)

## Visualization

https://boxuan1123.github.io/projects/project3/CNN.html
