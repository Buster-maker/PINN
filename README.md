# Attention-Guided Residual Gating and Learnable Reweighting for Physics-Informed Neural Networks

This repository contains the implementation of our proposed physics-informed neural network (PINN) framework for solving partial differential equations (PDEs).

## Repository Status

**The code is currently being organized and will be released progressively.**

We are currently organizing the source code, experimental configurations, pretrained model weights, and related materials. Additional PDE benchmark implementations and detailed instructions for reproducing the experimental results will be uploaded gradually.

## Pretrained Model Weights

The pretrained model weights and corresponding experimental configurations are available at:

- **Download:** [Baidu Netdisk](https://pan.baidu.com/s/1nPcnuOcUyjP1ysDwbZvS2w?pwd=cfs8)
- **Extraction Code:** `cfs8`

Please download and extract the files before running the evaluation scripts.

## Evaluation

The following commands can be used to evaluate the pretrained models on different PDE benchmarks.

### Helmholtz Equation (3D)

```bash
python evaluate_helmholtz_check.py --weights path/to/params.npy
```

### Diffusion Equation (3D)

```bash
python evaluate_diffusion3d_check.py --weights path/to/params.npy
```

### Klein–Gordon Equation (3D)

```bash
python evaluate_klein_gordon3d_check.py --weights path/to/params.npy
```

### Klein–Gordon Equation (4D)

```bash
python evaluate_klein_gordon4d_check.py --weights path/to/params.npy
```

Each evaluation script automatically loads the corresponding model parameters (`params.npy`) and experimental configuration (`configs.txt`).

The evaluation metrics include the relative L2 error (RL2) and root mean squared error (RMSE), reported in the following format:

```text
RL2  = ...
RMSE = ...
```

Please ensure that `params.npy` and `configs.txt` are located in the same directory and that the required benchmark data are available.

Thank you for your interest in our research and your patience.
