# 🧠 EdgeKD-NAS: Knowledge Distillation & Hardware-Aware Neural Architecture Search
> **Transferring Deep Neural Representations & Discovering Sub-Millisecond Edge CNNs**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-blue.svg)](https://onnxruntime.ai/)
[![Optuna](https://img.shields.io/badge/Optuna-5.0+-1f77b4.svg)](https://optuna.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

*Edge Computing & Intelligent Systems (Assignment # 04 | Roll No: 22i-0541 | Section: A)*

---

## 📌 Project Overview
This repository delivers an end-to-end Edge AI framework integrating two state-of-the-art edge model optimization strategies:
1. **End-to-End Multi-Task Knowledge Distillation (KD)**:
   - High-capacity **ResNet-50 Teacher** trained on **CIFAR-100**.
   - Three lightweight edge student architectures: **MobileNetV2**, **SqueezeNet**, and **EfficientNet-Lite0**.
   - Multi-component distillation objective:
     * **Soft-target knowledge distillation** with temperature scaling ($T = 4.0$).
     * **Hard-label cross-entropy supervision** with ground truth targets.
     * **Intermediate feature representation matching** with trainable $1 \times 1$ linear projection adapters.
   - Comprehensive comparative ablation against independently trained baseline students without distillation.

2. **Automated Hardware-Aware Neural Architecture Search (NAS)**:
   - Rich continuous/discrete search space: variable convolutional depth ($2-5$ stages), channel capacity ($16-128$), kernel sizes ($3\times 3, 5\times 5$), depthwise-separable vs standard convolutions, multiple activation functions (ReLU, ReLU6, LeakyReLU, SiLU), and variable input resolutions ($24\times 24, 28\times 28, 32\times 32$).
   - Dual search algorithms: **Bayesian Optimization using Optuna (TPE Sampler)** and **Evolutionary Architecture Search**.
   - Hardware-in-the-loop constraint enforcement: real CPU latency measurement, disk storage size profiling, and peak memory tracking. Discards candidate architectures violating latency ($\le 25$ ms) or storage ($\le 6$ MB) budgets.
   - Full automated retraining of the best discovered edge architecture from scratch on **CIFAR-10**.

3. **Unified Edge Inference & ONNX Runtime CPU Deployment**:
   - Executable unified inference script supporting all student models and the discovered NAS model.
   - Export to open **ONNX** format validated via `onnx.checker`.
   - Ultra-fast CPU inference benchmarking using **ONNX Runtime CPUExecutionProvider**.

---

## 📋 Deliverables Matrix (Requirements 1 – 13)

| # | Deliverable | Description | Key Implementation Files / Artifacts |
|:---:|:---|:---|:---|
| **1** | **Teacher Model** | Trained ResNet-50 checkpoint & training script on CIFAR-100 | [`scripts/01_train_teacher.py`](scripts/01_train_teacher.py)<br/>[`checkpoints/teacher_resnet50.pt`](checkpoints/teacher_resnet50.pt) |
| **2** | **Student Architectures** | MobileNetV2, SqueezeNet, and EfficientNet-Lite0 implementations | [`src/models/mobilenet_v2.py`](src/models/mobilenet_v2.py)<br/>[`src/models/squeezenet.py`](src/models/squeezenet.py)<br/>[`src/models/efficientnet_lite0.py`](src/models/efficientnet_lite0.py) |
| **3** | **Baseline Students** | Three independently trained student checkpoints without distillation | [`scripts/02_train_baseline_students.py`](scripts/02_train_baseline_students.py)<br/>[`checkpoints/baseline_*.pt`](checkpoints/) |
| **4** | **Knowledge Distillation** | Soft-label, temperature-scaled, hard-label, and feature-based KD | [`src/distillation/`](src/distillation/)<br/>[`scripts/03_run_distillation.py`](scripts/03_run_distillation.py)<br/>[`checkpoints/distilled_*.pt`](checkpoints/) |
| **5** | **NAS Search Space** | Configurable CNN space (depth, channels, kernel, separable conv, act, res) | [`src/nas/search_space.py`](src/nas/search_space.py)<br/>[`src/nas/generator.py`](src/nas/generator.py) |
| **6** | **NAS Search Algorithm** | Bayesian Optimization (Optuna) & Evolutionary search pipelines | [`src/nas/optimizer.py`](src/nas/optimizer.py)<br/>[`scripts/04_run_nas.py`](scripts/04_run_nas.py) |
| **7** | **NAS Results History** | Best architecture config & full trial history with CPU latency and memory | [`results/nas_search_history.csv`](results/nas_search_history.csv)<br/>[`results/nas_best_architecture.json`](results/nas_best_architecture.json) |
| **8** | **Optimized Architecture** | Trained checkpoint of the best discovered architecture from scratch | [`scripts/05_train_best_nas.py`](scripts/05_train_best_nas.py)<br/>[`checkpoints/nas_best_model.pt`](checkpoints/nas_best_model.pt) |
| **9** | **Inference Pipeline** | Unified executable inference pipeline supporting all student & NAS models | [`scripts/06_inference.py`](scripts/06_inference.py) |
| **10** | **ONNX Deployment** | Exported ONNX models and ONNX Runtime CPU inference benchmark | [`scripts/08_export_onnx.py`](scripts/08_export_onnx.py)<br/>[`scripts/09_cpu_onnx_inference.py`](scripts/09_cpu_onnx_inference.py)<br/>[`onnx_models/`](onnx_models/) |
| **11** | **Benchmarking Suite** | CPU latency, size, memory, throughput comparison script & CSV | [`scripts/07_benchmark.py`](scripts/07_benchmark.py)<br/>[`results/benchmark_results.csv`](results/benchmark_results.csv) |
| **12** | **Technical Report** | Publication-quality PDF documentation with theory, results, and charts | [`technical_report.pdf`](technical_report.pdf)<br/>[`22i-0541_A.pdf`](22i-0541_A.pdf) |
| **13** | **README** | Setup instructions, directory map, and step-by-step execution guidelines | [`README.md`](README.md) |

---

## 🗂️ Project Directory Structure

```text
Assignment 4/
├── checkpoints/                          # Executable PyTorch model checkpoints (.pt)
│   ├── teacher_resnet50.pt               # 1. ResNet-50 Teacher checkpoint (CIFAR-100)
│   ├── baseline_mobilenet_v2.pt          # 3. Baseline MobileNetV2 without KD
│   ├── baseline_squeezenet.pt            # 3. Baseline SqueezeNet without KD
│   ├── baseline_efficientnet_lite0.pt    # 3. Baseline EfficientNet-Lite0 without KD
│   ├── distilled_mobilenet_v2.pt         # 4. Distilled MobileNetV2 (Teacher representations)
│   ├── distilled_squeezenet.pt           # 4. Distilled SqueezeNet (Teacher representations)
│   ├── distilled_efficientnet_lite0.pt   # 4. Distilled EfficientNet-Lite0 (Teacher representations)
│   └── nas_best_model.pt                 # 8. Best discovered NAS architecture checkpoint
├── onnx_models/                          # Exported and verified ONNX models (Deliverable 10)
│   ├── teacher_resnet50.onnx
│   ├── baseline_mobilenet_v2.onnx
│   ├── distilled_mobilenet_v2.onnx
│   ├── baseline_squeezenet.onnx
│   ├── distilled_squeezenet.onnx
│   ├── baseline_efficientnet_lite0.onnx
│   ├── distilled_efficientnet_lite0.onnx
│   └── nas_best_model.onnx
├── results/                              # Benchmarking data, trial logs, and visual plots
│   ├── benchmark_results.csv             # Full benchmark comparison metrics across 8 models
│   ├── nas_search_history.csv            # Complete NAS search trials with latency, size, memory, acc
│   ├── nas_best_architecture.json        # Hyperparameter configuration of best NAS network
│   ├── kd_comparison.png                 # Visualization of Knowledge Distillation gains
│   └── edge_deployment_comparison.png    # CPU Latency & Memory vs Model Size Pareto plot
├── src/                                  # Core modular library
│   ├── __init__.py
│   ├── dataset.py                        # CIFAR-100 and CIFAR-10 data loaders & resolution transforms
│   ├── utils.py                          # CPU latency profiling, memory measurement, parameter counters
│   ├── models/                           # Neural network architectures
│   │   ├── __init__.py
│   │   ├── teacher.py                    # ResNet-50 Teacher with feature taps
│   │   ├── mobilenet_v2.py               # MobileNetV2 with inverted residuals & feature taps
│   │   ├── squeezenet.py                 # SqueezeNet 1_1 with Fire modules & feature taps
│   │   └── efficientnet_lite0.py         # EfficientNet-Lite0 (edge-optimized ReLU6 & no SE)
│   ├── distillation/                     # Knowledge Distillation framework
│   │   ├── __init__.py
│   │   ├── losses.py                     # Soft-target KLDiv, Hard CE, Feature Projector MSE loss
│   │   └── trainer.py                    # Joint distillation training and validation loops
│   └── nas/                              # Neural Architecture Search framework
│       ├── __init__.py
│       ├── search_space.py               # Search space definitions and random sampling
│       ├── generator.py                  # Dynamic CNN architecture builder
│       ├── evaluator.py                  # Hardware-aware evaluator & edge constraint filter
│       └── optimizer.py                  # Optuna Bayesian optimization & Evolutionary search
├── scripts/                              # Standalone executable pipeline scripts
│   ├── 01_train_teacher.py               # Deliverable 1: ResNet-50 Teacher training script
│   ├── 02_train_baseline_students.py     # Deliverable 3: Baseline student models training
│   ├── 03_run_distillation.py            # Deliverable 4: Knowledge distillation training
│   ├── 04_run_nas.py                     # Deliverables 5-7: Automated hardware-aware NAS search
│   ├── 05_train_best_nas.py              # Deliverable 8: Train best NAS architecture from scratch
│   ├── 06_inference.py                   # Deliverable 9: Unified inference pipeline
│   ├── 07_benchmark.py                   # Deliverable 11: CPU benchmarking & CSV generation
│   ├── 08_export_onnx.py                 # Deliverable 10: ONNX export script
│   ├── 09_cpu_onnx_inference.py          # Deliverable 10: ONNX Runtime CPU inference
│   └── 10_generate_report.py             # Deliverable 12: Publication-quality PDF technical report
├── run_all.py                            # Master reproducible execution script
├── package_submission.py                 # Packaging utility to create ROLL-NUM_SECTION.zip
├── technical_report.pdf                  # Deliverable 12: Publication-quality technical report
├── documentation.pdf                     # Deliverable 12: Mirror documentation copy
├── 22i-0541_A.pdf                        # Deliverable 12: Student named submission PDF
└── README.md                             # Deliverable 13: Technical documentation
```

---

## ⚙️ Installation & Environment Setup

### 1. Requirements
- Python 3.9+ (Tested on Python 3.9 & 3.12)
- PyTorch & Torchvision
- ONNX & ONNX Runtime
- Optuna
- Pandas, NumPy, Matplotlib
- ReportLab (for PDF generation)

### 2. Quick Setup
Using the local virtual environment:
```bash
source venv/bin/activate
```
Or install dependencies directly:
```bash
pip install "torch>=2.2" torchvision onnx onnxruntime optuna "reportlab<4.3" pandas "numpy<2" matplotlib
```

---

## 🚀 Step-by-Step Execution Guide

### Option A: Complete Automated Pipeline (Recommended)
Run the master end-to-end pipeline in a single command:
```bash
python3 run_all.py
```
To evaluate existing checkpoints without re-running long training loops:
```bash
python3 run_all.py --skip_training
```

---

### Option B: Running Individual Deliverable Modules

#### 1. Train Teacher Model (Deliverable 1)
Trains the ResNet-50 teacher network on CIFAR-100:
```bash
python3 scripts/01_train_teacher.py --epochs 1 --batch_size 128
```

#### 2. Train Baseline Student Models (Deliverable 3)
Trains MobileNetV2, SqueezeNet, and EfficientNet-Lite0 independently without distillation:
```bash
# Train all three baseline students
python3 scripts/02_train_baseline_students.py --model all --epochs 1

# Or train an individual student
python3 scripts/02_train_baseline_students.py --model mobilenet_v2 --epochs 1
```

#### 3. Run Knowledge Distillation (Deliverable 4)
Transfers teacher representations into student networks using soft-label ($T=4.0$), hard-label, and intermediate feature matching:
```bash
# Distill into all three student models
python3 scripts/03_run_distillation.py --model all --epochs 1 --temperature 4.0 --alpha 0.3 --beta 0.5 --gamma 0.2
```

#### 4. Hardware-Aware Edge NAS Search (Deliverables 5, 6, 7)
Discovers edge-optimal architectures under strict CPU latency and storage constraints using Bayesian Optimization (Optuna):
```bash
# Run Optuna Bayesian optimization (15 trials)
python3 scripts/04_run_nas.py --strategy optuna --trials 15 --max_latency_ms 25.0 --max_size_mb 6.0

# Alternatively, run Evolutionary Architecture Search
python3 scripts/04_run_nas.py --strategy evolutionary --population 6 --generations 3
```
Outputs generated:
- `results/nas_search_history.csv`
- `results/nas_best_architecture.json`

#### 5. Train Discovered NAS Model from Scratch (Deliverable 8)
Loads the optimal configuration discovered by NAS and trains it from scratch on CIFAR-10:
```bash
python3 scripts/05_train_best_nas.py --epochs 1 --batch_size 128
```

#### 6. Unified Inference Pipeline (Deliverable 9)
Runs sample test inference across all student models and the NAS model:
```bash
# Run inference on all models
python3 scripts/06_inference.py --model all --num_samples 5

# Run inference on a specific model
python3 scripts/06_inference.py --model distilled_mobilenet_v2 --num_samples 5
```

#### 7. Automated CPU Benchmarking Suite (Deliverable 11)
Profiles CPU latency, throughput, model size, and memory across all models:
```bash
python3 scripts/07_benchmark.py --batch_size 32 --runs 30 --warmup 10
```
Outputs generated:
- `results/benchmark_results.csv`
- `results/kd_comparison.png`
- `results/edge_deployment_comparison.png`

#### 8. Export to ONNX & CPU ONNX Runtime Inference (Deliverable 10)
```bash
# Export all models to ONNX
python3 scripts/08_export_onnx.py

# Benchmark CPU execution via ONNX Runtime
python3 scripts/09_cpu_onnx_inference.py
```

#### 9. Generate Publication-Quality PDF Report (Deliverable 12)
```bash
python3 scripts/10_generate_report.py
```
Generates `technical_report.pdf`, `documentation.pdf`, and `22i-0541_A.pdf`.

---

## 📦 Submission Packaging

To create the official submission archive formatted according to course guidelines (`ROLL-NUM_SECTION.zip`):
```bash
python3 package_submission.py --roll_num 22i-0541_A
```
The script packages all deliverables while strictly excluding raw dataset directories, virtual environments, binaries, and temporary build caches.

