# Interpretable and Robust Image Classification with CNNs

A comprehensive deep learning project implementing CNN-based image classification on CIFAR-10 with explainability methods (LIME, SHAP) and adversarial robustness testing (FGSM, PGD).

## 📋 Project Overview

This project explores the intersection of deep learning, model interpretability, and adversarial robustness through:
- **CNN Training**: Custom 4-block convolutional neural network achieving 84.50% accuracy on CIFAR-10
- **Explainability**: LIME and SHAP implementations to understand model decisions
- **Adversarial Attacks**: FGSM and PGD attack implementations to test model robustness
- **Comparative Analysis**: Visualization of how explanations change on adversarial examples

## 🎯 Key Features

### 1. CNN Architecture
- 4 convolutional blocks (32 → 64 → 128 → 256 channels)
- Batch normalization and dropout for regularization
- ~919K trainable parameters
- **Test Accuracy: 84.50%**

### 2. Explainability Methods

#### LIME (Local Interpretable Model-agnostic Explanations)
- **Challenge Solved**: Default LIME segmentation creates only 1-2 superpixels for 32×32 images
- **Solution**: Custom SLIC segmentation with 50 target segments → 26-29 actual superpixels
- **Output**: Region-based importance maps showing which areas support/oppose predictions

#### SHAP (SHapley Additive exPlanations)
- **Implementation**: DeepExplainer with gradient-based attribution
- **Model Modification**: Changed `inplace=True` → `inplace=False` for SHAP compatibility
- **Output**: Pixel-level importance heatmaps with directional contributions

### 3. Adversarial Attacks

#### FGSM (Fast Gradient Sign Method)
- Single-step gradient-based attack
- Tested epsilon values: [0.0, 0.01, 0.03, 0.1, 0.3]
- **Results**: 75% fooling rate at ε=0.03

#### PGD (Projected Gradient Descent)
- Iterative gradient-based attack (10 steps)
- More effective than FGSM at small perturbations
- **Results**: 50% fooling rate at ε=0.01 (vs 25% for FGSM)

## 🛠️ Installation

### Prerequisites
- Python 3.8+
- CUDA-capable GPU (recommended)

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/abdelaziz-lounes/Interpretable-and-Robust-Image-Classification-with-CNNs.git
cd Interpretable-and-Robust-Image-Classification-with-CNNs
```

2. **Create virtual environment**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/Mac
source .venv/bin/activate
```

3. **Install dependencies**
```bash
pip install torch torchvision matplotlib scikit-learn lime shap tqdm seaborn ipykernel scikit-image numpy
```

4. **Launch Jupyter**
```bash
jupyter notebook mini_project_notebook.ipynb
```

## 📊 Results

### Model Performance
- **Validation Accuracy**: 85.72%
- **Test Accuracy**: 84.50%
- **Most Confused Classes**: Cat ↔ Dog (as expected)

### Explainability Insights
- **LIME**: Provides interpretable region-based explanations (good for human understanding)
- **SHAP**: Offers detailed pixel-level attributions (more granular analysis)
- **Key Finding**: Explanations shift dramatically on adversarial examples, revealing model vulnerability

### Adversarial Robustness
- **FGSM**: Fast but less effective at small perturbations
- **PGD**: More powerful, achieves higher fooling rates with smaller epsilon
- **Observation**: Even imperceptible perturbations (ε=0.03) can fool the model with high confidence

## 📁 Project Structure

```
.
├── mini_project_notebook.ipynb    # Main notebook with all implementations
├── lime_explanations_detailed.png # Saved LIME visualization
├── data/                          # CIFAR-10 dataset (auto-downloaded)
├── porject_files/                 # Course materials (PDFs)
├── .gitignore                     # Git ignore configuration
└── README.md                      # This file
```

## 🔬 Implementation Highlights

### Phase 1: Data Loading & Preprocessing
- Train/Val/Test split: 45K/5K/10K
- Data augmentation: RandomHorizontalFlip, RandomCrop
- Normalization using CIFAR-10 statistics

### Phase 2: Model Training
- Optimizer: Adam (lr=0.001, weight_decay=1e-4)
- Loss: CrossEntropyLoss
- Training: 15 epochs with early stopping
- Monitoring: Training/validation loss and accuracy curves

### Phase 3: Explainability Analysis
- **LIME**: Custom segmentation for small images
- **SHAP**: Modified model architecture for compatibility
- **Comparison**: Side-by-side visualizations

### Phase 4: Adversarial Attacks
- **FGSM**: Single-step gradient sign attack
- **PGD**: 10-step iterative attack with projection
- **Visualization**: Perturbations amplified 10× for visibility

### Phase 5: Adversarial Explanation Analysis
- LIME and SHAP on adversarial examples
- Comparison of clean vs adversarial explanations
- Comprehensive multi-panel visualizations

## 🔑 Key Takeaways

1. **LIME Segmentation Challenge**: Default segmentation fails on small images; custom SLIC with higher segment count is essential
2. **SHAP Compatibility**: PyTorch models need `inplace=False` for gradient tracking
3. **Adversarial Effectiveness**: PGD finds better adversarial examples than FGSM at lower epsilon values
4. **Explanation Shift**: Important regions dramatically change on adversarial examples, even when perturbations are imperceptible

## 📚 References

- **LIME**: Ribeiro et al. - "Why Should I Trust You?" (2016)
- **SHAP**: Lundberg & Lee - "A Unified Approach to Interpreting Model Predictions" (2017)
- **FGSM**: Goodfellow et al. - "Explaining and Harnessing Adversarial Examples" (2014)
- **PGD**: Madry et al. - "Towards Deep Learning Models Resistant to Adversarial Attacks" (2017)

## 👤 Author

**Abdelaziz Lounes**
- GitHub: [@abdelaziz-lounes](https://github.com/abdelaziz-lounes)

## 📄 License

This project is part of the M2-I2A curriculum at Université Paris 8.

## 🙏 Acknowledgments

- Course materials by Prof. El-Yacoubi
- CIFAR-10 dataset by Alex Krizhevsky
- LIME and SHAP libraries by their respective authors
