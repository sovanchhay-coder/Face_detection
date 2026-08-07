---
name: face-skin-tone-dev
description: Face Detection + Skin Tone Classification project. Use when working on files under D:\face_detection, especially app/, src/, scripts/, tests/, or when the user mentions training, inference, Streamlit, MediaPipe, skin mask, or ONNX export.
---

# Face Detection + Skin Tone Classification

This is a PyTorch + Streamlit project that detects a face, extracts a clean skin patch, and classifies skin tone into 5 categories.

## Categories & HEX codes

- very_light: `#f0ded1`
- light: `#e6cebc`
- medium: `#d2946b`
- tan: `#c97e51`
- dark: `#3d2314`

## Tech stack

- PyTorch + torchvision (transfer learning: ResNet50 primary, EfficientNet-B3 comparison)
- MediaPipe Tasks Face Detector (`models/face_detector.tflite`)
- OpenCV for YCrCb skin masking and patch extraction
- ONNXRuntime for Streamlit inference
- Streamlit (`app/main.py`) with upload + webcam snapshot

## Dataset

Located at `D:\face_detection\dataset\`:

```
dataset/
├── train/
├── validation/
├── test/
└── processed/       # generated crops, masks, patches
```

- Images are 224×224 JPGs.
- Training duplicates (`... - Copy.jpg`) were already removed.
- Final split: train 5,628 / validation 599 / test 596.

## Common commands

Run from `D:\face_detection\` (preferably inside `.venv`):

```powershell
# Build metadata & class weights
python scripts\audit_data.py

# Preprocess faces/masks/patches
python scripts\preprocess_dataset.py

# Train ResNet50 + EfficientNet-B3
python scripts\run_training.py

# Evaluate best checkpoint
python scripts\run_evaluation.py --model resnet50

# Export trained model to ONNX
python scripts\export_model.py --model resnet50

# Launch Streamlit app
streamlit run app\main.py

# Run tests
python -m unittest discover -s tests -v
```

## Training on Google Colab

Use `notebooks/Train_on_Colab.ipynb` to train on a free Colab GPU (T4). The notebook mounts Google Drive, unzips the project, installs dependencies, runs the full pipeline, and saves the trained `models/` folder back to Drive. After training, copy `models/final/best_model.onnx` and `models/final/label_map.json` to the local PC for Streamlit inference.

## Key files

| Path | Purpose |
|------|---------|
| `src/utils/config.py` | Hyperparameters, paths, device |
| `src/utils/constants.py` | Class names, HEX codes, mappings |
| `src/detection/face_detector.py` | MediaPipe face detection wrapper |
| `src/preprocessing/skin_mask.py` | YCrCb skin mask |
| `src/preprocessing/patch_extractor.py` | Forehead/cheek patch extraction |
| `src/models/model_factory.py` | ResNet50 / EfficientNet-B3 builders |
| `src/models/train.py` | Two-stage transfer-learning loop |
| `src/models/evaluate.py` | Metrics + confusion matrix |
| `src/models/export_onnx.py` | PyTorch → ONNX export |
| `src/models/inference.py` | End-to-end predictor class |
| `src/utils/data_utils.py` | PyTorch dataset, transforms, dataloaders |
| `app/main.py` | Streamlit entry point |
| `notebooks/Train_on_Colab.ipynb` | Google Colab GPU training notebook |
| `requirements.txt` | Dependencies (Python 3.13 compatible) |

## Important notes

- Do **not** run `src/models/train.py` directly; use `scripts/run_training.py`.
- The build environment has no CUDA, so full training was not run here. The user must run `scripts/run_training.py` on their local GPU machine.
- Mixed precision (`FP16`) is enabled automatically only when CUDA is available.
- Batch size is 16 to fit a 4 GB VRAM GPU.
- Before launching the Streamlit app, export an ONNX model: `scripts/export_model.py --model resnet50`.
- If the face detector model is missing, download it with the command in `README.md`.

## When editing

- Keep changes minimal and match the existing style.
- Update `README.md` if you change commands, dependencies, or folder structure.
- If `requirements.txt` changes, verify installation works in `.venv`.
- Use the existing config values from `src/utils/config.py` instead of hard-coding paths or hyperparameters.
