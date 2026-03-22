# AIST5030_2026Spring_Mini_Project

This repository contains the code for the mini-project on Parameter-Efficient Fine-Tuning using Orthogonal Fine-Tuning (OFT). The project fine-tunes Qwen2.5-0.5B on the SST-2 sentiment classification task.

## Requirements
- Python 3.10+
- PyTorch 2.1.0+cu121
- transformers >= 4.41.2
- peft >= 0.11.0
- datasets >= 2.19.0
- scikit-learn, matplotlib, accelerate

## Run
```bash
python train_oft.py
