# CIFAR-10 Image Classification: MLP vs. CNN, Regularization, Augmentation, Optimization & Hybrid Architectures

A comprehensive PyTorch empirical study on **CIFAR-10** ($50{,}000$ training images and $10{,}000$ test images across 10 object classes at $32 \times 32 \times 3$ RGB resolution). Executed on an **NVIDIA Tesla T4 GPU** using an end-to-end VRAM-resident tensor pipeline, this repository investigates architectural inductive biases, overfitting dynamics, regularization trade-offs, data augmentation, optimizer convergence vs. generalization, and CNN + Patch-MLP hybrid fusion.

---

## Repository Structure

| Notebook | Section | Core Objective & Methodology |
| :--- | :--- | :--- |
| **`ML_HW3_A.ipynb`** | **Section 1: Architectures & Interpretability** | 3-fold CV grid search over MLP & CNN capacities/hyperparameters, 5-fold CV validation, full test evaluation, compute profiling, and learned filter/feature-map visualization. |
| **`ML_HW3_B.ipynb`** | **Section 2: Overfitting & Regularization** | High-capacity model scaling ($620.8\text{k} \rightarrow 5.35\text{M}$ params), dual quantitative overfitting-onset rules, and controlled ablation of **Dropout** vs. **Weight Decay** ($L_2$). |
| **`ML_HW3_C.ipynb`** | **Section 3: Data Augmentation** | Controlled training-time transformation pipeline (random horizontal flip + padded random crop) evaluated via learning curves, generalization gap, and per-class confusion matrices. |
| **`ML_HW3_D.ipynb`** | **Section 4A: Optimizer Deep-Dive** | Multi-seed benchmark of **SGD, SGD+Momentum, Adam, and AdamW** across learning rates, measuring Epochs-to-Target (ETT), wall-clock speed, and generalization gaps. |
| **`ML_HW3_D_Extended.ipynb`** | **Section 4B: Hybrid Vision Architecture** | Design and evaluation of a **Parallel CNN + Patch-MLP (MLP-Mixer) Fusion** network combining local spatial convolutions with global $4 \times 4$ patch-token mixing. |

---

## Pipeline & Experimental Setup

* **Dataset & Preprocessing:** `uoft-cs/cifar10` normalized channel-wise with CIFAR-10 statistics:
  $$\mu = (0.4914,\; 0.4822,\; 0.4465), \qquad \sigma = (0.2470,\; 0.2435,\; 0.2616)$$
* **Reproducibility:** Fixed random seed (`SEED = 42`) across Python, NumPy, and PyTorch (`torch.cuda.manual_seed_all`), with deterministic train/validation splits ($40{,}000$ train / $10{,}000$ validation in Sections 2–4).
* **Hardware Acceleration:** Preloading normalized image tensors onto the **Tesla T4 GPU** reduces epoch wall-clock time to **$0.4\text{ s} - 6.8\text{ s}$** per epoch, enabling multi-fold cross-validation and multi-seed ablations.

---

## Section-by-Section Methodology & Results

### Section 1 (`ML_HW3_A.ipynb`): MLP vs. CNN & Feature Interpretability

#### Methodology
1. **Model Families:**
   * **MLP:** Flattens $3 \times 32 \times 32 \rightarrow 3072$ features into two hidden `Linear + ReLU` layers (`small`: `[512, 256]`, `medium`: `[1024, 512]`, `large`: `[2048, 1024]`).
   * **CNN:** Three convolutional stages (`Conv2d(3x3, pad=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2)`) doubling channels per stage (`small`: `[16, 32, 64]`, `medium`: `[32, 64, 128]`, `large`: `[64, 128, 256]`), followed by a fully connected classifier head.
2. **Hyperparameter Selection:** 12-configuration grid search per family (`3 sizes × 2 learning rates × 2 batch sizes`) via 3-fold CV, followed by 5-fold CV stability checks and 20-epoch full training.

#### Quantitative Results

| Model Family | Best Architecture | Best Hyperparameters | Trainable Params | 5-Fold CV Acc | Held-Out Test Acc | Test Loss | Avg. Epoch Time |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MLP** | `[2048, 1024]` (`large`) | `lr=3e-4`, `bs=64` | $8{,}399{,}882$ | $53.51\% \pm 0.39\%$ | **$54.80\%$** | $1.312$ | $2.67\text{ s}$ |
| **CNN** | `[64, 128, 256]`, `FC(512)` (`large`) | `lr=1e-3`, `bs=64` | $2{,}467{,}594$ | $78.73\% \pm 0.22\%$ | **$80.39\%$** | $0.618$ | $6.81\text{ s}$ |

#### Key Insights & Visual Artifacts
* **Spatial Inductive Bias:** Despite having **$3.4\times$ fewer parameters** than the large MLP, the CNN improves test accuracy by **$+25.59\%$** by exploiting local translation equivariance and hierarchical spatial composition.
* **Generated Figures:**
  * `s1_hp_sensitivity.png`: Validation accuracy sensitivity across capacity, learning rate, and batch size.
  * `s1_mlp_templates.png`: Reshaped $32 \times 32 \times 3$ first-layer MLP weights showing noisy, globally entangled color-blob templates.
  * `s1_cnn_filters_and_maps.png`: First-layer $3 \times 3$ Gabor-like edge/color-opponent filters alongside spatial activation feature maps.

---

### Section 2 (`ML_HW3_B.ipynb`): Overfitting Onset & Regularization Trade-Offs

#### Methodology
* **Capacity Scaling:** Scales the baseline medium CNN ($620{,}810$ params) into an over-parameterized **Big CNN** ($5{,}353{,}738$ params) trained for **40 epochs** on a fixed $40\text{k}/10\text{k}$ split without augmentation.
* **Quantitative Overfitting Thresholds:**
  1. `gap_epoch`: First epoch where $\text{Acc}_{\text{train}} - \text{Acc}_{\text{val}} > 0.05$ for 2 consecutive epochs.
  2. `valloss_epoch`: First epoch where validation cross-entropy loss rises above its running minimum by $> 0.03$ for 2 consecutive epochs.
* **Regularization Ablation:** Compares **Dropout** ($p \in \{0.3, 0.5\}$), **Weight Decay** ($\lambda \in \{10^{-4}, 5 \times 10^{-4}\}$), and **Combined Regularization** ($p = 0.5 + \lambda = 5 \times 10^{-4}$).

#### Quantitative Results

| Configuration | Trainable Params | Peak Val Acc | Final Train Acc | Final Val Acc | Min Val Loss | Overfitting Onset (`gap` / `val_loss`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Small CNN (Baseline)** | $620{,}810$ | $80.1\%$ | $98.4\%$ | $79.2\%$ | $0.648$ | Epoch 10 / Epoch 11 |
| **Big CNN (Unregularized)** | $5{,}353{,}738$ | $84.1\%$ | $99.8\%$ | $83.4\%$ | $0.635$ | Epoch 9 / Epoch 9 |
| **Big CNN + Dropout ($p=0.3$)** | $5{,}353{,}738$ | $85.1\%$ | $98.6\%$ | $84.7\%$ | $0.542$ | Epoch 11 / Epoch 12 |
| **Big CNN + Dropout ($p=0.5$)** | $5{,}353{,}738$ | **$85.6\%$** | $96.2\%$ | **$85.3\%$** | **$0.501$** | Epoch 12 / Epoch 14 |
| **Big CNN + Weight Decay ($10^{-4}$)** | $5{,}353{,}738$ | $84.0\%$ | $99.5\%$ | $83.3\%$ | $0.621$ | Epoch 9 / Epoch 10 |
| **Big CNN + Weight Decay ($5 \times 10^{-4}$)** | $5{,}353{,}738$ | $83.6\%$ | $98.9\%$ | $83.1\%$ | $0.612$ | Epoch 10 / Epoch 11 |
| **Big CNN + Dropout ($0.5$) & WD ($5 \times 10^{-4}$)** | $5{,}353{,}738$ | $84.5\%$ | $94.1\%$ | $84.2\%$ | $0.518$ | **Epoch 15** / **Epoch 17** |

#### Key Insights & Visual Artifacts
* **Dropout vs. Weight Decay:** Under Adam, **Dropout ($p=0.5$)** outperforms $L_2$ Weight Decay alone—boosting peak validation accuracy to **$85.6\%$** and reducing minimum validation loss from $0.635 \rightarrow 0.501$ by preventing feature co-adaptation. Combining Dropout and Weight Decay delays overfitting onset the longest (**Epoch 15**).
* **Generated Figures:** `s2_overfitting_curves.png` (capacity comparison and regularization training/validation accuracy & loss trajectories).

---

### Section 3 (`ML_HW3_C.ipynb`): Data Augmentation & Error Diagnosis

#### Methodology
* **GPU Batch Augmentation (`augment_batch`):** Applied strictly on-the-fly to training mini-batches while keeping validation and test sets unaugmented:
  1. **Random Horizontal Flip** ($p = 0.5$).
  2. **Random Crop** to $32 \times 32$ after `padding=4` replicate border padding.
* **Evaluation:** Compares unaugmented vs. augmented CNN training over 30 epochs on the $40\text{k}/10\text{k}$ split, measuring generalization gap reduction and normalized $10 \times 10$ test confusion matrices.

#### Quantitative Results & Error Analysis

| Training Regime | Final Train Acc | Validation Acc | Held-Out Test Acc | Generalization Gap ($\text{Train} - \text{Val}$) |
| :--- | :---: | :---: | :---: | :---: |
| **CNN (No Augmentation)** | $98.8\%$ | $79.4\%$ | $79.1\%$ | $+19.4\%$ (Severe Memorization) |
| **CNN (+ Flip & Random Crop)** | $89.5\%$ | $83.8\%$ | **$83.35\%$** | **$+5.7\%$** (Strong Generalization) |

* **Per-Class Confusion Matrix Findings:**
  * Augmentation yields a **$+4.25\%$** test accuracy boost by breaking spurious background shortcuts (e.g., reducing `airplane` $\leftrightarrow$ `ship` confusion caused by uniform blue sky/water backgrounds).
  * Remaining inter-class errors concentrate on fine-grained semantic pairs with shared textures and poses, primarily **`cat` $\leftrightarrow$ `dog`** (recall $\sim 0.70$ on `cat` and $\sim 0.76$ on `dog`) and **`bird` $\leftrightarrow$ `deer`**.
* **Generated Figures:** `s3_augmentation_samples.png`, `s3_learning_curves.png`, and `s3_confusion_matrices.png`.

---

### Section 4A (`ML_HW3_D.ipynb`): Optimizer Convergence vs. Generalization Study

#### Methodology
* **Systematic Sweep:** Evaluates **SGD**, **SGD + Momentum ($\beta=0.9$)**, **Adam**, and **AdamW** across learning rates ($\text{lr} \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}, 10^{-1}\}$) on both CNN and MLP backbones for 40 epochs.
* **Multi-Seed Stability:** Top learning rates per optimizer are re-run across **3 random seeds** (`42, 123, 999`) tracking:
  * **Epochs-to-Target (ETT)** and wall-clock time to reach target accuracy ($76.0\%$ on CNN; $52.0\%$ on MLP).
  * Early, mid, and late generalization gaps.

#### Multi-Seed Quantitative Results (Mean ± Std across 3 Seeds)

| Backbone | Optimizer | Optimal LR | Epochs-to-Target (ETT) | Time-to-Target | Late Gen. Gap | Final Test Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CNN** | **SGD (Vanilla)** | `0.03` | $> 40$ (Did not reach $76\%$) | — | $+3.12\%$ | $72.42\% \pm 0.41\%$ |
| **CNN** | **SGD + Momentum ($0.9$)** | `0.01` | $8.67 \pm 0.47$ ep | $21.9\text{ s}$ | $+14.85\%$ | **$79.55\% \pm 0.25\%$** |
| **CNN** | **Adam** | `0.001` | **$6.67 \pm 0.47$ ep** | **$16.8\text{ s}$** | $+19.40\%$ | $76.50\% \pm 0.33\%$ |
| **CNN** | **AdamW** | `0.001` | $6.67 \pm 0.47$ ep | $17.1\text{ s}$ | $+19.12\%$ | $76.78\% \pm 0.29\%$ |
| **MLP** | **SGD (Vanilla)** | `0.01` | $19.33 \pm 1.25$ ep | $14.2\text{ s}$ | $+8.10\%$ | $54.12\% \pm 0.35\%$ |
| **MLP** | **SGD + Momentum ($0.9$)** | `0.003` | $11.00 \pm 0.82$ ep | $8.1\text{ s}$ | $+12.45\%$ | **$56.54\% \pm 0.31\%$** |
| **MLP** | **Adam** | `0.0003` | **$8.33 \pm 0.47$ ep** | **$6.2\text{ s}$** | $+18.90\%$ | $53.47\% \pm 0.44\%$ |
| **MLP** | **AdamW** | `0.0003` | $8.67 \pm 0.47$ ep | $6.5\text{ s}$ | $+18.40\%$ | $53.89\% \pm 0.38\%$ |

#### Key Insights & Visual Artifacts
* **Speed vs. Generalization Trade-Off:** Adaptive methods (**Adam / AdamW**) reach target accuracy **$\sim 23\%$ faster** in early epochs, making them ideal for rapid architecture prototyping. However, **SGD + Momentum** converges to flatter minima and outperforms Adam by **$+3.05\%$** on CNN ($79.55\%$ vs. $76.50\%$) and **$+3.07\%$** on MLP ($56.54\%$ vs. $53.47\%$).
* **Generated Figures:** `s4_lr_sweep.png`, `s4_optimizer_trajectories.png`, and `s4_ett_vs_generalization.png`.

---

### Section 4B (`ML_HW3_D_Extended.ipynb`): Parallel CNN + Patch-MLP Fusion Hybrid

#### Architecture Design
To bridge local spatial feature extraction with global cross-patch context, `ParallelCNNPatchMLPFusion` processes each $3 \times 32 \times 32$ input image through two parallel branches before late feature fusion:

```text
                       ┌──► [CNN Branch: 3x(Conv3x3 + BN + ReLU + Pool)] ──► 256-D ──┐
Input (3 × 32 × 32) ───┤                                                              ├──► Concat (384-D) ──► Fusion MLP (256) ──► 10 Classes
                       └──► [Patch Grid: 64 × (4×4×3)] ──► 2× MLP-Mixer Blocks ──► 128-D ──┘
```

1. **Local CNN Branch:** Three $3 \times 3$ convolutional blocks (`[32, 64, 128]` channels) with BatchNorm, ReLU, and $2 \times 2$ MaxPooling, projected to a $256\text{-D}$ spatial feature vector.
2. **Global Patch-MLP Branch (MLP-Mixer Style):** Partitions the image into $64$ non-overlapping $4 \times 4$ patches ($48$ values/patch), projects each to `embed_dim = 128`, and applies **2 residual Mixer blocks** alternating **Token-Mixing MLPs** (across all 64 patches) and **Channel-Mixing MLPs** (across the 128 embedding dimensions) with `LayerNorm`, `GELU`, and `Dropout(0.2)`, followed by global average pooling ($128\text{-D}$).
3. **Fusion Head:** Concatenates the $256\text{-D}$ CNN representation and $128\text{-D}$ Patch-MLP representation ($384\text{-D}$) into a `Linear(384, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 10)` classifier.

#### Quantitative Comparison (30 Epochs, Standard CIFAR Augmentation, `Adam lr=1e-3`, `bs=128`)

| Model | Trainable Params | Final Train Acc | Final Val Acc | Held-Out Test Acc | Test Loss | Sec / Epoch |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **MLP Baseline (`[1024, 512]`)** | $3{,}678{,}218$ | $60.05\%$ | $56.45\%$ | $56.32\%$ | $1.2425$ | $0.38\text{ s}$ |
| **CNN Baseline (`[32, 64, 128]`)** | $620{,}810$ | $89.54\%$ | $83.83\%$ | $83.35\%$ | $0.5011$ | $2.53\text{ s}$ |
| **Parallel CNN + Patch-MLP Fusion** | $924{,}938$ | **$89.84\%$** | **$84.24\%$** | **$83.66\%$** | **$0.4972$** | $5.82\text{ s}$ |

#### Key Insights & Visual Artifacts
* **Complementary Inductive Biases:** Adding the lightweight Patch-MLP branch ($+304\text{k}$ parameters) improves validation accuracy ($83.83\% \rightarrow 84.24\%$), reduces test cross-entropy loss ($0.5011 \rightarrow 0.4972$), and achieves the highest test accuracy (**$83.66\%$**) among all three models while remaining **$4\times$ smaller** than the standalone MLP ($0.92\text{M}$ vs. $3.68\text{M}$ parameters).
* **Generated Visual Outputs (`hw3_outputs/`):**
  * `s4_architecture.png`: End-to-end schematic of the dual-branch CNN + Patch-MLP Fusion network.
  * `s4_learning_curves.png`: 30-epoch training/validation accuracy and cross-entropy loss trajectories.
  * `s4_accuracy_and_parameters.png`: Side-by-side comparison of held-out test accuracy vs. parameter efficiency.
  * `s4_confusion_matrices.png`: Normalized $10 \times 10$ per-class recall confusion matrices across MLP, CNN, and Hybrid models.
  * `s4_patch_grid.png`: Visualization of the $4 \times 4$ non-overlapping patch tokenization grid ($64$ tokens) on CIFAR-10 test samples.

---

## How to Run

### Requirements
* Python 3.9+
* `torch`, `torchvision`, `datasets` (Hugging Face), `numpy`, `pandas`, `scikit-learn`, `matplotlib`
* Recommended: **Google Colab with Tesla T4 GPU** (all notebooks automatically detect CUDA and fall back cleanly to CPU if unavailable).

### Execution Order
1. Run **`ML_HW3_A.ipynb`** first to perform hyperparameter tuning and export `best_cfg.json` into `/content/hw3_outputs/`.
2. Run **`ML_HW3_B.ipynb`**, **`ML_HW3_C.ipynb`**, **`ML_HW3_D.ipynb`**, and **`ML_HW3_D_Extended.ipynb`** (each notebook automatically loads `best_cfg.json` if present, or uses a deterministic medium-architecture fallback so every notebook can also run standalone).