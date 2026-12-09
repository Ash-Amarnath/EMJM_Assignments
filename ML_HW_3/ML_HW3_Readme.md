# ML & Neural Networks for Neuroscience (HW03): CIFAR-10 Empirical Study

**Authors:** Amarnath (Ash) & Mansi Khadilkar

A comprehensive PyTorch empirical study on **CIFAR-10** ($50{,}000$ training images and $10{,}000$ test images across 10 object classes at $32 \times 32 \times 3$ RGB resolution). Executed on an **NVIDIA Tesla T4 GPU** using an end-to-end VRAM-resident tensor pipeline, this repository investigates architectural inductive biases, overfitting onset thresholds, regularization trade-offs, data augmentation ablations, optimizer convergence vs. generalization dynamics, and CNN + Patch-MLP hybrid fusion.

---

## Repository Structure

| Notebook | Section | Core Objective & Methodology |
| :--- | :--- | :--- |
| **`ML_HW3_A.ipynb`** | **Task 1: Architectures & Interpretability** | 12-config 3-fold stratified CV grid search over MLP & CNN capacities/hyperparameters, 20-epoch full training, compute/memory profiling, and learned weight/feature-map visualization. |
| **`ML_HW3_B.ipynb`** | **Task 2: Overfitting & Regularization** | High-capacity scaling ($620{,}810 \rightarrow 5{,}352{,}778$ params), streak-based quantitative overfitting-onset rules (`Rule A` & `Rule B`), and controlled ablation of **Dropout** vs. **Weight Decay** ($L_2$). |
| **`ML_HW3_C.ipynb`** | **Task 3: Data Augmentation** | GPU-batched augmentation engine evaluating **10 individual transforms** and **2 composite pipelines** (`STANDARD_CFG` vs. `PAPER_CFG`) across Small & Big CNNs, plus confusion-matrix error deltas. |
| **`ML_HW3_D.ipynb`** | **Task 4A: Optimizer Dynamics** | 15-epoch per-optimizer LR grid search + 3-seed 40-epoch benchmark of **SGD, SGD+Momentum, Adam, and AdamW** (constant vs. `CosineAnnealingLR`), layer-wise weight displacement, and Spearman speed-overfitting analysis. |
| **`ML_HW3_D_Extended.ipynb`** | **Task 4B: Hybrid Vision Architecture** | Design and evaluation of **Parallel CNN + Patch-MLP Fusion** (`ParallelCNNPatchMLPFusion`) combining local $3 \times 3$ convolutions with global $4 \times 4$ MLP-Mixer patch tokens. |

---

## Pipeline & Experimental Setup

* **Dataset & Channel Normalization:** `uoft-cs/cifar10` normalized per channel using standard CIFAR-10 statistics:
  $$\mu = (0.4914,\; 0.4822,\; 0.4465), \qquad \sigma = (0.2470,\; 0.2435,\; 0.2616)$$
* **Reproducibility & Splits:** Deterministic seeding (`SEED = 42` across Python, NumPy, and `torch.cuda.manual_seed_all`). Task 1 uses 3-fold stratified cross-validation on the $50{,}000$ training images; Tasks 2, 3, 4A, and 4B use an identical fixed **$40{,}000$ train / $10{,}000$ validation** split and evaluate on the held-out **$10{,}000$-image test set**.
* **Hardware Acceleration:** Preloading normalized image tensors onto the **Tesla T4 GPU** yields $0.20\text{ s} - 13.29\text{ s}$ per epoch depending on model width and augmentation complexity.

---

## Task-by-Task Methodology & Verified Results

### Task 1 (`ML_HW3_A.ipynb`): Comparison Between CNN and MLP

#### 1.1 Architectural Design & Hyperparameter Search
* **Multi-Layer Perceptron (MLP):** Flattens $3 \times 32 \times 32 \rightarrow 3{,}072$ features into two hidden `Linear + ReLU` layers and a 10-class output head ($3072 \rightarrow h_1 \rightarrow h_2 \rightarrow 10$):
  * `small`: `(512, 256)` — $1{,}707{,}274$ params
  * `medium`: `(1024, 512)` — $3{,}676{,}682$ params
  * `large`: `(2048, 1024)` — $8{,}401{,}930$ params
* **Convolutional Neural Network (CNN):** Three sequential convolutional blocks ($3 \rightarrow c \rightarrow 2c \rightarrow 4c$), each with `Conv2d(3x3, padding=1) -> BatchNorm2d -> ReLU -> MaxPool2d(2)` ($32 \times 32 \rightarrow 16 \times 16 \rightarrow 8 \times 8 \rightarrow 4 \times 4$), followed by flattening and two fully connected layers ($4c \cdot 16 \rightarrow fc \rightarrow 10$, depth = 5 weighted layers):
  * `small`: `(16, 128)` — $156{,}298$ params
  * `medium`: `(32, 256)` — $620{,}810$ params
  * `large`: `(64, 512)` — $2{,}474{,}506$ params
* **Grid Search:** Both families were evaluated over an identical **12-configuration grid** (`3 sizes × 2 learning rates [1e-3, 3e-4] × 2 batch sizes [64, 128]`) using Adam, cross-entropy loss, and **3-fold Stratified Cross-Validation** (8 epochs/fold).

#### 1.2 Quantitative Comparison

| Metric / Dimension | MLP | CNN | Key Analytical Takeaway |
| :--- | :--- | :--- | :--- |
| **Best Search Config** | `large (2048, 1024)`, `lr=3e-4`, `bs=64` | `large (64, 512)`, `lr=1e-3`, `bs=64` | MLP needs a smaller LR (`3e-4`) to avoid instability; CNN thrives at `1e-3`. |
| **Best 3-Fold CV Acc** | $52.73\% \pm 0.43\%$ | $77.00\% \pm 0.87\%$ | CNN achieves a **$+24.27$ percentage point** validation accuracy advantage. |
| **Worst 3-Fold CV Acc** | $49.42\% \pm 0.50\%$ (`large`, `1e-3`, `64`) | $68.78\% \pm 0.67\%$ (`small`, `3e-4`, `128`) | Even the worst CNN configuration beats the best MLP by $+16.05$ points. |
| **Hyperparameter Spread** | $3.31\text{ pp}$ ($49.42\% \rightarrow 52.73\%$) | $8.22\text{ pp}$ ($68.78\% \rightarrow 77.00\%$) | MLP hits an architectural ceiling near $\sim 53\%$; CNN scales strongly with width & LR. |
| **Trainable Params (Best)** | $8{,}401{,}930$ (`large`) | $2{,}474{,}506$ (`large`) | Large CNN uses **$3.4\times$ fewer parameters** than Large MLP while scoring $+24.27\%$ higher. |
| **Training Speed (sec/ep)** | Small (`bs=128`): $\sim 0.20\text{ s}$<br>Large (`bs=64`): $\sim 1.78\text{ s}$ | Small (`bs=128`): $\sim 0.94\text{ s}$<br>Large (`bs=64`): $\sim 4.55\text{ s}$ | Dense GEMMs give MLP $\sim 2.5\times - 4.7\times$ faster per-epoch throughput. |
| **Memory Footprint** | Static weights: $8{,}401{,}930 \times 4\text{ B}$ | Static weights: $2{,}474{,}506 \times 4\text{ B}$ | MLP has $3.4\times$ larger static checkpoints; CNN uses more transient activation VRAM ($32\times32, 16\times16, 8\times8$ maps). |

#### 1.3 Interpretability & Visual Artifacts
* **MLP First-Layer Weights:** Reshaping individual rows of the first linear layer back into $3 \times 32 \times 32$ RGB images reveals noisy, low-frequency color blobs because flattening destroys 2D spatial topology.
* **CNN First-Layer Filters & Feature Maps:** Visualizing `models["CNN"].features[0][0].weight` shows structured $3 \times 3 \times 3$ oriented edge detectors and color-opponent gradients, while post-ReLU feature maps (`s1_cnn_feature_maps.png`) preserve 2D object contours.
* **Saved Figures:** `s1_hp_sensitivity.png`, `s1_learning_curves.png`, `s1_mlp_templates.png`, `s1_cnn_filters.png`, and `s1_cnn_feature_maps.png`.

---

### Task 2 (`ML_HW3_B.ipynb`): Overfitting Analysis & Regularization

#### 2.1 Model Scaling & Streak-Based Overfitting Thresholds
Two unregularized CNNs were trained for **40 epochs** (`SEED=42`, `LR=0.001`, `BATCH_SIZE=128`, $40\text{k}/10\text{k}$ split):
1. **Small Reference CNN (`medium` config):** 1 conv layer/block (`32 -> 64 -> 128`, `FC 256`) — **$620{,}810$ parameters**.
2. **Big Baseline CNN:** 2 conv layers/block (`64 -> 128 -> 256`, `FC 1024`) — **$5{,}352{,}778$ parameters** ($8.62\times$ parameter increase).

To pinpoint overfitting onset objectively, we defined two streak-based rules (`PATIENCE = 3` consecutive epochs):
* **Rule A (Generalization Gap Threshold):** First epoch of a 3-epoch consecutive streak where $\text{TrainAcc} - \text{ValAcc} > 0.05$ ($5\text{ percentage points}$).
* **Rule B (Validation-Loss Divergence Threshold):** First epoch of a 3-epoch consecutive streak after `best_epoch` (minimum validation loss) where $\text{ValLoss} > 1.02 \times \min(\text{ValLoss})$.

#### 2.2 Regularization Comparison: Dropout vs. Weight Decay ($L_2$)
We compared **Dropout** ($p \in \{0.3, 0.5\}$ on the 1,024-unit FC layer), **Weight Decay** ($\lambda \in \{10^{-4}, 5 \times 10^{-4}\}$ via Adam), and **Combined Regularization** ($p=0.5 + \lambda=5 \times 10^{-4}$) on the $5{,}352{,}778$-parameter Big CNN:

| Configuration | Params | Overfitting Onset (`best` / `Rule A` / `Rule B`) | Epoch 40 Train Acc | Epoch 40 Val Acc / Loss |
| :--- | :--- | :--- | :--- | :--- |
| **Small Reference CNN** | $620{,}810$ | Ep 7 / Ep 4 / Ep 10 | $99.0\%$ | $77.5\% \;/\; 1.518$ |
| **Big CNN (Baseline)** | $5{,}352{,}778$ | Ep 8 / Ep 5 / Ep 9 | $99.2\%$ | $83.6\% \;/\; 1.013$ |
| **Big + Dropout ($p=0.3$)** | $5{,}352{,}778$ | Ep 7 / Ep 7 / Ep 12 | $99.2\%$ | $84.3\% \;/\; 0.926$ |
| **Big + Dropout ($p=0.5$)** | $5{,}352{,}778$ | Ep 11 / Ep 7 / Ep 12 | $99.6\%$ | **$85.5\%$** / $0.810$ |
| **Big + Weight Decay ($10^{-4}$)** | $5{,}352{,}778$ | Ep 9 / Ep 5 / Ep 11 | $98.6\%$ | $83.3\% \;/\; 0.764$ |
| **Big + Weight Decay ($5 \times 10^{-4}$)** | $5{,}352{,}778$ | Ep 9 / Ep 6 / Ep 10 | $97.4\%$ | $83.5\% \;/\; 0.670$ |
| **Big + Combined Best ($p=0.5 + \lambda=5 \times 10^{-4}$)** | $5{,}352{,}778$ | **Ep 14** / **Ep 8** / **Ep 15** | $98.3\%$ | $84.5\% \;/\;$ **$0.619$** |

#### 2.3 Key Analytical Insights
* **Dropout ($p=0.5$)** prevents feature co-adaptation in the 1,024-unit FC head via implicit ensemble averaging over thinned sub-networks, lifting Epoch 40 validation accuracy from $83.6\% \rightarrow 85.5\%$ ($+1.9\text{ pp}$) and cutting validation loss by $20.0\%$ ($1.013 \rightarrow 0.810$).
* **Weight Decay ($5 \times 10^{-4}$)** shrinks global $L_2$ weight norms across both convolutional filters and FC layers (reducing final weight norm from $\sim 133 \rightarrow \sim 32$), yielding superior probability calibration (`0.670` validation loss).
* **Combined Regularization** delays overfitting onset the longest (`best_epoch = 14`, `Rule A = Ep 8`, `Rule B = Ep 15`) and achieves the lowest final validation loss (**`0.619`**).

---

### Task 3 (`ML_HW3_C.ipynb`): Data Augmentation & Error Diagnosis

#### 3.1 Transformations & Composite Pipelines
Using a GPU-batched affine + photometric augmentation engine applied on-the-fly during training (`40 epochs`, `LR=0.001`, `BATCH_SIZE=128`), we evaluated **10 individual transforms** and **2 composite pipelines**:
* **Standard CIFAR Pipeline (`STANDARD_CFG`):** Random Crop (`pad=4`, replicate border) + Random Horizontal Flip ($p=0.5$).
* **Full Paper Pipeline (`PAPER_CFG`, adapted from Amarnath et al., 2024):** Brightness ($[0.8, 1.0]$) $\rightarrow$ Affine (Rotation $\pm 20^\circ$, Zoom $\pm 20\%$, Shear $\pm 10^\circ$, Width/Height Shift $\pm 20\%$, Horizontal Flip, Vertical Flip) $\rightarrow$ Random Crop (`pad=4`) $\rightarrow$ Samplewise Centering.

#### 3.2 Complete Augmentation Ablation Table

| Run / Configuration | Params | Test Acc | $\Delta$ Test Acc vs. No Aug | Final Train Acc | Final Val Acc | Gap ($\text{Train} - \text{Val}$) | Final Val Loss | Sec / Epoch |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNN \| No Augmentation** | $620{,}810$ | $76.16\%$ | $0.00\%$ | $98.05\%$ | $76.13\%$ | $+21.92\%$ | $1.5981$ | $2.48\text{ s}$ |
| **CNN \| Standard (`crop + hflip`)** | $620{,}810$ | **$83.91\%$** | **$+7.75\%$** | $91.63\%$ | **$84.57\%$** | $+7.06\%$ | **$0.4677$** | $2.53\text{ s}$ |
| **CNN \| Paper Pipeline (All)** | $620{,}810$ | $71.91\%$ | $-4.25\%$ | $74.14\%$ | $71.95\%$ | $+2.19\%$ | $0.8507$ | $2.07\text{ s}$ |
| **CNN \| Only: Random Crop (`pad=4`)** | $620{,}810$ | $82.79\%$ | $+6.63\%$ | $94.82\%$ | $83.53\%$ | $+11.29\%$ | $0.5594$ | $2.46\text{ s}$ |
| **CNN \| Only: Height Shift ($\pm 20\%$)** | $620{,}810$ | $80.16\%$ | $+4.00\%$ | $96.97\%$ | $80.47\%$ | $+16.50\%$ | $0.7820$ | $2.05\text{ s}$ |
| **CNN \| Only: Width Shift ($\pm 20\%$)** | $620{,}810$ | $79.85\%$ | $+3.69\%$ | $96.18\%$ | $79.70\%$ | $+16.48\%$ | $0.8719$ | $2.04\text{ s}$ |
| **CNN \| Only: Rotation ($\pm 20^\circ$)** | $620{,}810$ | $79.50\%$ | $+3.34\%$ | $96.14\%$ | $79.98\%$ | $+16.16\%$ | $0.8989$ | $2.05\text{ s}$ |
| **CNN \| Only: Zoom ($\pm 20\%$)** | $620{,}810$ | $79.47\%$ | $+3.31\%$ | $98.48\%$ | $79.84\%$ | $+18.64\%$ | $1.0595$ | $2.04\text{ s}$ |
| **CNN \| Only: Horizontal Flip** | $620{,}810$ | $79.42\%$ | $+3.26\%$ | $97.33\%$ | $79.64\%$ | $+17.69\%$ | $1.0393$ | $2.05\text{ s}$ |
| **CNN \| Only: Shear ($\pm 10^\circ$)** | $620{,}810$ | $78.22\%$ | $+2.06\%$ | $98.32\%$ | $77.81\%$ | $+20.51\%$ | $1.2823$ | $2.05\text{ s}$ |
| **CNN \| Only: Brightness (`0.8-1.0`)** | $620{,}810$ | $76.70\%$ | $+0.54\%$ | $99.07\%$ | $77.33\%$ | $+21.74\%$ | $1.6236$ | $2.43\text{ s}$ |
| **CNN \| Only: Samplewise Center** | $620{,}810$ | $76.47\%$ | $+0.31\%$ | $98.75\%$ | $76.22\%$ | $+22.53\%$ | $1.5484$ | $2.43\text{ s}$ |
| **CNN \| Only: Vertical Flip** | $620{,}810$ | $73.95\%$ | $-2.21\%$ | $97.38\%$ | $74.73\%$ | $+22.65\%$ | $1.2461$ | $2.05\text{ s}$ |
| **Big CNN \| No Augmentation** | $5{,}352{,}778$ | $83.72\%$ | $0.00\%$ | $99.18\%$ | $83.66\%$ | $+15.52\%$ | $1.0220$ | $13.17\text{ s}$ |
| **Big CNN \| Paper Pipeline (All)** | $5{,}352{,}778$ | $80.96\%$ | $-2.76\%$ | $85.42\%$ | $81.67\%$ | $+3.75\%$ | $0.5827$ | $11.52\text{ s}$ |
| **Big CNN \| Standard (`crop + hflip`)** | $5{,}352{,}778$ | **$89.61\%$** | **$+5.89\%$** | $98.51\%$ | **$90.26\%$** | $+8.25\%$ | **$0.3696$** | $13.29\text{ s}$ |

#### 3.3 Key Findings & Confusion Matrix Error Shifts
* **Label-Preserving vs. Label-Corrupting Transforms:** Standard `crop + hflip` boosts test accuracy by **$+7.75\%$** on the Small CNN ($76.16\% \rightarrow 83.91\%$) and **$+5.89\%$** on the Big CNN ($83.72\% \rightarrow 89.61\%$). Conversely, **Vertical Flip** ($-2.21\%$) and the aggressive **Paper Pipeline** ($-4.25\%$) degrade accuracy because upside-down inversions violate gravity priors and simultaneous $\pm 20\%$ shifts/rotations push small $32 \times 32$ objects out of frame.
* **Confusion Matrix Error Reduction (`s3_fig3_confusion_matrices.png`):** Comparing `Standard crop+hflip` against `No augmentation` on the Small CNN shows dramatic per-class recall gains: **`horse` ($+17\text{ pp}$)**, **`deer` ($+16\text{ pp}$)**, **`dog` ($+16\text{ pp}$)**, **`bird` ($+12\text{ pp}$)**, and **`truck` ($+10\text{ pp}$)**, while slashing `truck` $\rightarrow$ `automobile` confusion by $-11\text{ pp}$ and `dog` $\rightarrow$ `cat` confusion by $-7\text{ pp}$.

---

### Task 4A (`ML_HW3_D.ipynb`): Creativity Task — Deep Dive into Optimizer Dynamics

#### 4.1 Experimental Design
We investigated optimization dynamics across the **Medium CNN `(32, 256)`** (`bs=128`) and **Large MLP `(2048, 1024)`** (`bs=64`) over **40 epochs** and **3 random seeds** on the $40\text{k}/10\text{k}$ split:
1. **Per-Optimizer LR Grid Search (`15 epochs`):** Tuned each `(model, optimizer)` pair across shifted learning-rate grids (`SGD` & `SGD+Momentum` with `wd=0.0`; `Adam` with `wd=0.0`; `AdamW` with `wd=1e-2`).
2. **Convergence Speed vs. Generalization:** Measured `epochs_to_target` (epochs required to reach $95\%$ of the best optimizer's final validation accuracy: **$76.0\%$** for CNN, **$53.7\%$** for MLP), final test accuracy, train-val generalization gap, and Spearman rank correlation $\rho$ between speed and overfitting.
3. **Constant LR vs. `CosineAnnealingLR(T_max=40)` & Layer-Wise Weight Displacement:** Compared constant learning rates against cosine decay and tracked relative weight displacement $\|w_{\text{final}} - w_{\text{init}}\|_2 / \|w_{\text{init}}\|_2$ across layers.

#### 4.2 Quantitative Results (3-Seed Mean Across Constant & Cosine Schedules)

| Backbone | Optimizer | Selected LR | `epochs_to_target` (Const / Cosine) | Final Test Acc (Const) | Final Test Acc (Cosine) | Gen. Gap (Const / Cosine) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNN (`32, 256`)** | **SGD (`mom=0.0`)** | `0.0030` | `NaN` / `NaN` (Never reached $76\%$) | $72.42\%$ | $72.07\%$ | $0.1370$ / $0.0679$ |
| **CNN (`32, 256`)** | **SGD + Momentum (`0.9`)** | `0.0100` | $8.67$ / **$6.00$** | **$79.55\%$** | **$79.55\%$** | $0.2000$ / $0.1974$ |
| **CNN (`32, 256`)** | **Adam (`wd=0.0`)** | `0.0010` | **$6.67$** / $7.00$ | $76.50\%$ | $79.27\%$ | $0.2160$ / $0.2044$ |
| **CNN (`32, 256`)** | **AdamW (`wd=1e-2`)** | `0.0010` | **$6.67$** / $7.00$ | $76.44\%$ | $79.37\%$ | $0.2175$ / $0.2045$ |
| **MLP (`2048, 1024`)** | **SGD (`mom=0.0`)** | `0.1000` | $8.00$ / $8.00$ | $53.88\%$ | **$57.16\%$** | $0.4368$ / $0.4243$ |
| **MLP (`2048, 1024`)** | **SGD + Momentum (`0.9`)** | `0.0030` | $9.33$ / $9.00$ | **$56.54\%$** | $56.40\%$ | $0.4343$ / $0.4366$ |
| **MLP (`2048, 1024`)** | **Adam (`wd=0.0`)** | `0.0001` | $6.00$ / **$6.00$** | $54.66\%$ | $56.41\%$ | $0.4434$ / $0.4325$ |
| **MLP (`2048, 1024`)** | **AdamW (`wd=1e-2`)** | `0.0001` | **$5.67$** / **$6.00$** | $54.40\%$ | $56.68\%$ | $0.4371$ / $0.4333$ |

#### 4.3 Key Optimization Insights
* **Adaptive Speed vs. Momentum Generalization:** Under constant learning rates, **Adam/AdamW** reach the validation target fastest ($6.67\text{ epochs}$ on CNN; $5.67 - 6.00\text{ epochs}$ on MLP), whereas **SGD + Momentum (`0.9`)** achieves the highest constant-LR test accuracy on both **CNN ($79.55\%$ vs. $76.50\%$)** and **MLP ($56.54\%$ vs. $54.66\%$)**.
* **Cosine Annealing Closes the Adaptive Generalization Gap:** Adding `CosineAnnealingLR(T_max=40)` boosts constant-LR **Adam/AdamW** test accuracy on CNN from **$76.50\% \rightarrow 79.27\%$** ($+2.77\text{ pp}$) and **$76.44\% \rightarrow 79.37\%$** ($+2.93\text{ pp}$), while lifting **MLP + SGD (`lr=0.1`)** to **$57.16\%$**.
* **Speed-Overfitting Correlation:** Faster early target attainment correlates moderately with larger final generalization gaps across runs (Spearman $\rho = -0.28, p = 0.47$ on CNN; $\rho = -0.52, p = 0.08$ on MLP).

---

### Task 4B (`ML_HW3_D_Extended.ipynb`): Creativity Extension — Parallel CNN + Patch-MLP Fusion

#### 4B.1 Dual-Branch Hybrid Architecture
To combine local translation-equivariant convolutions with global cross-patch interactions, we designed **`ParallelCNNPatchMLPFusion`**:

```
                       ┌──► [CNN Branch: 3×(Conv3×3 + BN + ReLU + Pool)] ──► 256-D ──┐
Input (3 × 32 × 32) ───┤                                                              ├──► Concat (384-D) ──► Fusion MLP (256) ──► 10 Classes
                       └──► [Patch Grid: 64 × (4×4×3)] ──► 2× MLP-Mixer Blocks ──► 128-D ──┘
```

1. **Branch 1 — Local Convolutional Feature Extractor:** Three `Conv2d(3x3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2)` stages (`3 -> 32 -> 64 -> 128`), flattening $128 \times 4 \times 4 = 2{,}048\text{-D}$ features into a $256\text{-D}$ vector (`Linear(2048, 256) -> ReLU -> Dropout(0.20)`).
2. **Branch 2 — Global Patch-MLP Mixer (`PatchMLPBranch`):** Unfolds the $3 \times 32 \times 32$ image into $8 \times 8 = 64$ non-overlapping $4 \times 4$ patches ($48$ values/patch), projects each to `embed_dim = 128`, and applies **2 residual `PatchMLPBlock` layers** alternating **Token-Mixing MLPs** (`64 -> 256 -> 64`) and **Channel-Mixing MLPs** (`128 -> 256 -> 128`) with `LayerNorm`, `GELU`, and `Dropout(0.20)`, followed by global average pooling ($128\text{-D}$).
3. **Feature Fusion & Classifier Head:** Concatenates both branches ($256 + 128 = 384\text{-D}$) into `Linear(384, 256) -> ReLU -> Dropout(0.20) -> Linear(256, 10)`.

#### 4B.2 Controlled Comparison (30 Epochs, `SEED=42`, `Adam lr=0.001`, `bs=128`, Standard `crop + hflip` Augmentation)

| Model Architecture | Trainable Params | Final Train Acc (Ep 30) | Final Val Acc (Ep 30) | Held-Out Test Acc | Held-Out Test Loss | Sec / Epoch |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MLP Baseline (`medium: 1024, 512`)** | $3{,}676{,}682$ | $60.01\%$ | $56.42\%$ | $56.32\%$ | $1.2425$ | $0.38\text{ s}$ |
| **CNN Baseline (`medium: 32, 256`)** | $620{,}810$ | $89.54\%$ | $83.83\%$ | $83.35\%$ | $0.5011$ | $2.53\text{ s}$ |
| **Parallel CNN + Patch-MLP Fusion** | **$924{,}938$** | **$89.84\%$** | **$84.24\%$** | **$83.66\%$** | **$0.4972$** | $5.82\text{ s}$ |

#### 4B.3 Key Analytical Findings
* **Parameter-Efficient Performance Gains:** Adding the Patch-MLP branch introduces only $304{,}128$ extra parameters ($3.98\times$ smaller than the Medium MLP) while outperforming both standalone baselines in test accuracy (**$83.66\%$** vs. $83.35\%$ CNN and $56.32\%$ MLP) and test cross-entropy loss (**$0.4972$** vs. $0.5011$).
* **Per-Class Complementarity (`s4_confusion_matrices.png`):** Macro F1 rises from $0.56$ (MLP) and $0.83$ (CNN) to **$0.84$ (Hybrid)**, driven by large recall jumps over the standalone CNN on **`cat` ($0.67 \rightarrow 0.76$, $+9\text{ pp}$)**, **`automobile` ($0.89 \rightarrow 0.96$, $+7\text{ pp}$)**, and **`ship` ($0.88 \rightarrow 0.93$, $+5\text{ pp}$)**, alongside precision gains on `dog` ($0.78 \rightarrow 0.88$) and `airplane` ($0.81 \rightarrow 0.86$).

---

## How to Run

### Requirements
* Python 3.9+
* `torch`, `datasets` (Hugging Face), `numpy`, `pandas`, `scikit-learn`, `matplotlib`
* Recommended: **Google Colab with Tesla T4 GPU** (all notebooks automatically detect CUDA and fall back cleanly to CPU if unavailable).

### Execution Order
1. Run **`ML_HW3_A.ipynb`** first to execute the 3-fold CV hyperparameter search and export `best_cfg.json` into `/content/hw3_outputs/`.
2. Run **`ML_HW3_B.ipynb`**, **`ML_HW3_C.ipynb`**, **`ML_HW3_D.ipynb`**, and **`ML_HW3_D_Extended.ipynb`** (each notebook automatically loads `best_cfg.json` when present or falls back to the deterministic `medium` baseline configuration so every notebook can also be run standalone).
