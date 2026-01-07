# SWT-PnP-DnCNN: Medical Image Fusion in MATLAB

This repository contains a MATLAB implementation of **SWT–PnP–DnCNN** based multimodal medical image fusion.  
The method uses **Stationary Wavelet Transform (SWT)** for multi-scale decomposition and a **Plug-and-Play (PnP) optimization framework** with a **DnCNN deep denoiser** as the image prior to obtain a high-quality fused image.

The main script is:

- `amit3code.m` – Image fusion using SWT and PnP optimization with DnCNN.

---

## 🔍 Method Overview

1. **Input images**  
   - Two source images (e.g., CT and MRI) are loaded via `uigetfile`.
   - Converted to grayscale (if RGB) and cast to `double`.
   - Resized to the same spatial resolution if necessary.

2. **SWT-based Fusion**
   - Stationary Wavelet Transform is applied to both images to obtain multi-scale approximation and detail subbands.
   - A fusion rule is applied to combine corresponding subbands from both modalities (e.g., energy/contrast based selection or max-abs rule).
   - Inverse SWT gives an **initial fused image** (`fused_image_swt`).

3. **Plug-and-Play (PnP) with DnCNN**
   - The SWT-fused image is refined using a PnP scheme:
     - Alternating between a **data-fidelity step** and a **DnCNN denoising step**.
   - The final result is `fused_image_pnp`, which has:
     - Reduced noise and artifacts,
     - Sharper edges,
     - Better preservation of diagnostically relevant structures.

4. **Visualization**
   - The script displays:
     - Image 1,
     - Image 2,
     - Fused Image (PnP–DnCNN).
   - Optionally saves the fused image (comment/uncomment `imwrite`).

---

## 📁 Suggested Folder Structure

```text
SWT-PnP-DnCNN-Fusion/
├─ src/
│  └─ amit3code.m
├─ data/
│  ├─ CT1.tif
│  ├─ MRT1.tif
│  ├─ c01_1.tif
│  └─ c01_2.tif
├─ models/
│  └─ dncnn_model.mat      # (optional, if you use a pre-trained DnCNN)
├─ results/
│  └─ fused_image_pnp.jpg  # output (created by the script)
├─ README.md
├─ LICENSE
└─ .gitignore
