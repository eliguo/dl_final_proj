# DS-GA 1008 Deep Learning — Final Project

This repository contains the **codebase for the DS-GA 1008 Deep Learning final project**.

## Project Overview

We study **self-supervised visual representation learning with Vision Transformers (ViTs)** by pretraining a ViT-B encoder using **MoCo v3** on a large-scale unlabeled image corpus.  
Our goal is to evaluate the **quality and transferability of learned representations** under a **strict frozen-encoder protocol**.

Specifically, we pretrain on a 500k-image unlabeled subset of **Conceptual Captions** and train **two models that differ only in patch size**:

- **ViT-B/16**
- **ViT-B/8**

All other architectural and training settings are kept identical.

## Evaluation Protocol

We evaluate the pretrained representations using **linear probing**, with the encoder fully frozen, on three downstream image classification benchmarks that vary in granularity and visual statistics:

- **CUB-200** (fine-grained bird species classification)
- **Mini-ImageNet** (object-centric classification)
- **SUN397** (scene recognition)

## Key Findings

Our experiments show that:

- **Reducing the patch size from 16 to 8 yields substantial gains** on fine-grained and texture-sensitive datasets such as **CUB-200**.
- The improvement is **more limited on scene-level recognition** tasks such as **SUN397**, where global layout dominates.
- These results highlight the importance of **patch granularity in ViT-based self-supervised learning**, and provide empirical evidence that **smaller patches improve transfer performance when local visual details are critical**.

## Repository Structure

```
.
├── moco-v3/              # MoCo v3 training and linear probing code
├── data/                 # Dataset-related scripts / placeholders
├── testset_1/            # Evaluation utilities for Track 1
├── testset_2/            # Evaluation utilities for Track 2
├── testset_3/            # Evaluation utilities for Track 3
├── scripts/              # Training / evaluation scripts
├── README.md
└── .gitignore
```

> **Note:** This repository contains **code only**. Large model checkpoints are not tracked in git.

## Pretrained Model Checkpoints

Pretrained model checkpoints for both **ViT-B/16** and **ViT-B/8** are available at:

**Google Drive:**  
https://drive.google.com/drive/folders/1dPNc3q1ybvL5JaST11fIEgDOxRGAV9Vc

Please download the checkpoints manually and place them in the appropriate local directory when running evaluation or linear probing.

## Usage Notes

- All experiments follow a **frozen encoder + linear classifier** protocol.
- No external labeled data is used during pretraining.
- The code is intended for **reproducibility and analysis**, rather than as a production training framework.

## Acknowledgments

This project builds upon the official **MoCo v3** implementation and standard Vision Transformer architectures.
