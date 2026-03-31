# State-Space Neural Operator for Arbitrary-Scale Light Field Super-Resolution

Official anonymous implementation of the paper **"State-Space Neural Operator for Arbitrary-Scale Light Field Super-Resolution"** submitted to **ACMMM 2026**.

---

## 🌟 Introduction

This repository contains the core implementation of **SSNO**, a novel neural operator framework based on **State-Space Models**. SSNO is specifically designed to achieve high-fidelity light field super-resolution at any continuous scale by leveraging:

## 🛠️ Prerequisites

The code is developed with `Python 3.8` and `PyTorch 1.12.1`.


## 🚀 Getting Started

### 1. Dataset Preparation
Please follow the standard Light Field dataset structures . Update the `root_path` and other data settings in the corresponding configuration files in `./data/`.

### 2. Training
To train the SSNO model on a specific dataset :

`python train.py --config ./configs/train.yaml --gpu 0`

### 3. Testing
To evaluate the model performance on standard benchmarks:

`python test.py --config ./configs/test.yaml --model ./save/epoch-best.pth --gpu 0`
```bash

📝 Anonymous Review Note
This repository is provided solely for the Double-Blind Review process of ACMMM 2026.

Identity Protection: To comply with anonymity requirements, all author information, institutional affiliations, and specific local file paths have been strictly removed.

Full Release: The complete codebase, including optimized pre-trained weights and detailed reproduction guides, will be made publicly available upon paper acceptance.

© Anonymous Authors, ACMMM 2026 Submission.