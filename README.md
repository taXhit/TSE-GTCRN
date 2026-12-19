# TSE-GTCRN: Real-Time Target Speaker Extraction for Earbuds

A **27k-parameter (108 KB)** multichannel adaptation of the **GTCRN** (Grouped Temporal Convolutional Recurrent Network) speech-enhancement architecture for real-time **Target Speaker Extraction (TSE)** on a 4-microphone circular array — built as a B.Tech. Honors Thesis at **IIT Bombay** (*Guides: Prof. Srikanth Chetupalli & Prof. Rajbabu V., Dept. of Electrical Engineering*).

## Highlights

- **Ultra-Compact Multichannel Model:** 4-microphone adaptation of GTCRN (`models/gtcrn.py`) using compressed Complex Ideal Ratio Masks (**CIRM**, `FS=16 kHz`, `N_FFT=512`, `hop=256` / `16 ms`) in **PyTorch Lightning** / **ONNX**, alongside **GTCRN-no-RNN**, **JNF**, and **SSF** baselines.
- **Strong Compression-Quality Tradeoff:** **44x smaller** than the FT-JNF baseline while remaining within **0.07 ESTOI** (`0.63` vs. `0.70`; SI-SDR `2.5` vs. `6.0 dB`) on simulated reverberant mixtures with two interfering speakers at `-15` to `-5 dB` SNR.
- **Zero-Retraining Neural Steering:** Inference-time phase-based steering (`apply_neural_steer` in `eval_gtcrn.py` and `PolarResponseSimulation.py`) combining per-pair phase shifts and 90-degree quadrant rotation to steer the fixed-direction model toward any azimuth angle without retraining.
- **Live Streaming Hardware Demo:** Multiprocessing CPU streaming pipeline (`run.py`) tested live on a **ReSpeaker 4-mic array** at **16.5 ms** average end-to-end latency per frame (within the **40 ms** target).

## Repository Structure

```text
.
├── config/                    # YAML configs for GTCRN, JNF, and SSF experiments
├── data/                      # Synthetic reverberant mixture generators (pyroomacoustics) & PyTorch DataModule
├── models/                    # GTCRN, GTCRN-no-RNN, JNF, SSF, streaming wrapper & Lightning modules
├── scripts/                   # Training entry points (train_gtcrn.py, train_gtcrn_no_rnn.py, train_jnf.py, train_ssf.py)
├── utils/                     # Spectrogram / audio visualization logging utilities
├── logs/                      # Pretrained GTCRN checkpoints (gtcrn_ch4_sp2.ckpt, gtcrn_ch2_sp2.ckpt)
├── eval_gtcrn.py              # Offline evaluation (STOI, ESTOI, cross-correlation aligned SI-SDR) + neural steering
├── eval_jnf.py                # JNF baseline evaluation
├── PolarResponseSimulation.py # Spatial polar-response simulation for steered 4-mic GTCRN
├── run.py                     # Real-time multiprocessing CPU streaming pipeline (sounddevice)
├── check_hdf5.py              # Dataset inspection utility
├── realignment_testing.py     # Lag-alignment verification script
├── stoi_check.py              # STOI sanity-check helper
├── test_data_export.py        # Test fixture export script
└── requirements.txt           # Python dependencies
```

## Quick Start

### 1. Environment Setup

```bash
python -m venv venv
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements.txt
```

### 2. Training

Update dataset paths in `config/gtcrn_config.yaml` (generated via `data/data_gen_fixed_pos.py` or `data/data_gen_var_pos.py`), then run:

```bash
python scripts/train_gtcrn.py
```

### 3. Evaluation & Polar Response

Pretrained GTCRN checkpoints are included under `logs/gtcrn_ch4_sp2.ckpt` (4-channel) and `logs/gtcrn_ch2_sp2.ckpt` (2-channel):

```bash
python eval_gtcrn.py
python PolarResponseSimulation.py
```

### 4. Real-Time Microphone Streaming

Connect a 4-channel array (e.g., ReSpeaker) and run:

```bash
python run.py
```

Captured noisy and enhanced audio streams are written to `./streaming_output/`.

## Acknowledgements

This project builds on the following work:

- **GTCRN** (`models/gtcrn.py`): X. Rong et al., "GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources," *ICASSP 2024*. Original implementation: [Xiaobin-Rong/gtcrn](https://github.com/Xiaobin-Rong/gtcrn).
- **JNF, FT-JNF and SSF baselines** (`models/models.py` and the related experiment modules): K. Tesch and T. Gerkmann, "Insights into Deep Non-linear Filters for Improved Multi-channel Speech Enhancement," *IEEE/ACM TASLP*, vol. 31, pp. 563–575, 2023, and "Multi-channel Speech Separation Using Spatially Selective Deep Non-linear Filters." Original implementation: [sp-uhh/deep-non-linear-filter](https://github.com/sp-uhh/deep-non-linear-filter).
