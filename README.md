# ReCoMat

**Cross-Token Relation-Guided Global Contextual Compensation for Memory-Efficient High-Resolution Image Matting**

ReCoMat is a high-resolution image matting method designed for memory-constrained inference. It addresses the **Missing Informative Token Problem (MITP)** in token-routing-based matting. When global attention is restricted to a limited token budget, some informative tokens may not receive global contextual modeling.

ReCoMat estimates relations between **Selected Informative Tokens (SITs)** and **Missed Informative Tokens (MITs)**, then propagates global-context-enhanced features from SITs to related MITs. This improves the representations of missed informative tokens without applying additional global attention to every token during inference.

This release provides the **ViT-S (Small) configuration** of ReCoMat.

## Method Overview

ReCoMat introduces a relation-guided global context compensation mechanism:

1. **Token routing.** A token router selects informative tokens for global attention. These selected tokens are referred to as SITs, while informative tokens not selected for global attention are referred to as MITs.
2. **Multi-scale token mixing.** The Multi-Scale Convolutional Token Mixer (MS-CTM) extracts lightweight multi-scale features to construct a consistent feature space for relation estimation.
3. **Token relation estimation.** ReCoMat estimates SIT–MIT affinities by combining feature similarity and spatial proximity.
4. **Global context propagation.** The estimated affinities are used to aggregate globally contextualized SIT features and compensate the corresponding MIT features. The compensation is applied to tokens in the unknown region.
5. **Propagation supervision.** During training, a global-attention reference is used to supervise the compensated MIT features. This additional reference computation is only required during training.
6. **Matte decoding.** A lightweight detail-capture decoder combines transformer features with convolutional detail features to predict the alpha matte.

## Environment

The reference environment is:

- Python 3.9.23
- PyTorch 2.5.1
- torchvision 0.20.1
- CUDA 12.1
- Detectron2 0.6

### 1. Clone the repository

```bash
git clone https://github.com/The-One-coder-cv/ReCoMat.git
cd ReCoMat
```

### 2. Create the environment

```bash
conda create -n recomat python=3.9 -y
conda activate recomat
```

### 3. Install the project dependencies

The `requirements.txt` file pins PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.1 support, along with the other Python dependencies.

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Install Detectron2

ReCoMat uses Detectron2 0.6. Install a source version compatible with the PyTorch and CUDA environment by following the official [Detectron2 installation instructions](https://github.com/facebookresearch/detectron2/blob/main/INSTALL.md).

Verify the installation:

```bash
python -c "import torch, detectron2; print('PyTorch:', torch.__version__); print('Detectron2:', detectron2.__version__)"
```

## Model Checkpoint

The trained ReCoMat-S checkpoint is distributed separately because of its file size.

### Download

Download the official `recomat.pth` checkpoint from Baidu Netdisk:

- **Download link:** [recomat.pth](https://pan.baidu.com/s/1RjQPjIj3I7Ke0XJRDkQiXQ?pwd=3c9d)
- **Extraction code:** `3c9d`

After downloading and extracting the file, place it at:

```text
outputoftrain/
└── recomat.pth
```

The repository ignores checkpoint files, so large model weights will not be included in Git history.

The trained `recomat.pth` checkpoint is sufficient for inference. The ViTMatte initialization checkpoint described in the Training section is only needed when training ReCoMat from initialization.

## Inference

### Dataset layout

For the standard dataset layout, organize the test data as follows:

```text
test_dataset/
├── merged/
│   ├── image_001.png
│   └── image_002.jpg
└── trimaps/
    ├── image_001.png
    └── image_002.png
```

Each input image must have a corresponding trimap with the same filename stem. PNG, JPG, and JPEG images are supported.

For the AIM-style layout, use:

```text
AIM_dataset/
├── original/
└── trimap/
```

### Run inference

Place the trained checkpoint at `outputoftrain/recomat.pth`, then run:

```bash
python inference.py \
    --config configs/recomat_s_inference.py \
    --checkpoint outputoftrain/recomat.pth \
    --data-dir /path/to/test_dataset \
    --output-dir inference_results \
    --max-number-token 18500
```

For AIM-style data, add `--layout aim`:

```bash
python inference.py \
    --config configs/recomat_s_inference.py \
    --checkpoint outputoftrain/recomat.pth \
    --data-dir /path/to/AIM_dataset \
    --output-dir inference_results \
    --max-number-token 18500 \
    --layout aim
```

The predicted alpha mattes are saved as PNG files in the output directory.

### Inference options

| Argument | Description | Default |
|---|---|---|
| `--config` | ReCoMat-S inference configuration | `configs/recomat_s_inference.py` |
| `--checkpoint` | Trained ReCoMat-S checkpoint | `outputoftrain/recomat.pth` |
| `--data-dir` | Input dataset directory | Required |
| `--output-dir` | Directory for predicted mattes | `inference_results` |
| `--max-number-token` | Maximum global-attention token budget | `18500` |
| `--layout` | Dataset layout: `standard` or `aim` | `standard` |
| `--device` | Inference device | `cuda` |

## Training

### Training data

The training configuration uses Adobe Composition-1K. Arrange the training data under a root directory with the following subdirectories:

```text
Adobe/
├── alpha/
├── fg/
└── train2014/
```

Set the dataset root with the `RECOMAT_ADOBE_ROOT` environment variable. If it is not set, the default path is `./datasets/Adobe`.

```bash
export RECOMAT_ADOBE_ROOT=/path/to/Adobe
```

The data loader defaults to `.jpg` files for alpha mattes, foregrounds, and backgrounds. If your files use different extensions, set the corresponding variables before training. For example:

```bash
export RECOMAT_ALPHA_EXT=.png
export RECOMAT_FG_EXT=.jpg
export RECOMAT_BG_EXT=.jpg
```

The included data loader uses the Adobe foreground, alpha matte, and background images to generate composite training samples with online augmentation.

### Initialization checkpoint

The ReCoMat-S training configuration initializes from the ViTMatte-S checkpoint. Place the initialization file at:

```text
pretrained/
└── ViTMatte_S_Com_with_teacher.pth
```

This initialization checkpoint is separate from the trained ReCoMat checkpoint used for inference.

### Run training

After installing the dependencies, preparing Adobe Composition-1K, and placing the initialization checkpoint, run:

```bash
python main.py \
    --config-file configs/recomat_s_train.py \
    --num-gpus 2
```

Adjust `--num-gpus` according to the available GPU resources. Training outputs and checkpoints are written to `outputoftrain/`.

## Datasets

The paper evaluates ReCoMat on:

- **UHR-395** — ultra-high-resolution image matting.
- **Transparent-460** — transparent-object matting.
- **PPM-100** — real-world portrait matting.

The training setup uses **Adobe Composition-1K**. Dataset files are not distributed in this repository. Please obtain the datasets from their respective sources and comply with their terms of use.

## Acknowledgements

The Adobe matting data-loading and augmentation pipeline in `data/` is adapted from [GCA-Matting](https://github.com/Yaoyi-Li/GCA-Matting).

## Citation

If you find ReCoMat useful in your research, please cite the corresponding paper. The BibTeX entry will be added when the publication details are finalized.
