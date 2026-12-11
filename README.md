# Transfer-learning OFDM receiver for underwater acoustic communication: reimplementation and improvement

This is a reimplementation of **Adil, Liu, Mazhar, Alharbi, Yan & Muzzammil (2025), "A Novel Transfer Learning-Based OFDM
Receiver Design for Enhanced Underwater Acoustic Communication", J. Mar. Sci. Eng. 13, 1284**
(https://doi.org/10.3390/jmse13071284). It adds one improvement: **pilot-supervised, label-free adaptation**.

## Where each part of the task is

| Task requirement | Where |
|---|---|
| Find an existing solution | None exists. The paper has no code, and its target data (Qingdao Lake) are available only on request, so the method was rebuilt from the paper's description. |
| Implement the paper | `ofdm_tl/models.py` → `PaperCNN` (Table 1 of the paper), pre-trained on the Watermark channels. `run_all.py` → transfer learning (TL): the convolutional layers are frozen and the dense layers are fine-tuned on **labelled** target data. In the results it is labelled **"TL, labelled data (paper)"**. |
| Suggest an improvement | **Pilot-supervised adaptation.** Every OFDM frame already carries known pilot symbols on every 4th subcarrier, so the dense layers are fine-tuned on the **pilot subcarriers only**. This needs no labelled training transmission. |
| Implement the improvement | `run_all.py` (same script, same test data). In the results it is labelled **"TL, pilots only (proposed)"**. |

## Folder layout

```
TL_OFDM_1a_Implementation_Improvement/
├── TL_OFDM_UWA_Kaggle.ipynb   notebook as run on Kaggle, with all outputs (logs, plots)
├── code/
│   ├── README.md              this file
│   ├── ofdm_tl/               Python package
│   ├── run_all.py             runs every experiment
│   └── make_figures.py        plots and summary tables from the result files
├── results/                   result files from the Kaggle run (JSON with every number, trained model weights)
└── figures/                   plots and markdown summary tables from the Kaggle run
```

`s10` in a file name means the paper's network (first-layer stride 10). `s1` means the ablation with stride 1.

## Setup compared with the paper

| | Paper | Here |
|---|---|---|
| Source channels | Watermark BCH1, NOF1, NCS1, KAU1, KAU2 | same (FFI WatermarkV1, free download) |
| Target channel | Qingdao Lake (private) | measured *red* channel, Singapore, 3 hydrophones (Underwater Acoustic Channel Library, Zenodo 10.5281/zenodo.21287414, CC BY 4.0) |
| OFDM | 1024 subcarriers, BPSK, comb pilots | 1024 subcarriers, BPSK, a pilot on every 4th subcarrier, 4 kHz band |
| Model | CNN of Table 1 | same (`PaperCNN`, stride 10 as in the paper; stride 1 as an ablation) |
| Baselines | LS, LMMSE, OMP, FC-NN, CNN | same, plus "No TL" (pre-trained model with no adaptation) |
| TL | freeze conv layers, fine-tune dense layers on labelled target data | same |
| Improvement | – | fine-tune the dense layers on pilot subcarriers only (no labelled data) |

## Main results (Kaggle run, bit error rate at the target channel)

The paper's network (stride 10) uses the mean of 3 seeds. The ablation (stride 1) uses 1 seed.

| Receiver | 10 dB | 15 dB |
|---|---|---|
| LMMSE (classical, given channel statistics) | 3.55 % | 2.04 % |
| LS (classical) | 4.51 % | 2.59 % |
| No TL (pre-trained only) | 6.34 % | 4.69 % |
| TL, labelled data (paper) | 5.87 % | 4.32 % |
| **TL, pilots only (proposed)** | **6.01 %** | **4.37 %** |
| Stride 1: No TL / TL / pilots only | 5.29 / 4.77 / 4.99 % | 3.77 / 3.32 / 3.57 % |

- **Pilot-only adaptation recovers 70 % of the TL gain** without any labelled data (58 % in the stride-1 ablation).
- With all 222 received frames, it matches labelled TL trained on 15 to 30 labelled symbols.
- Under measured impulsive ocean noise it stays within 0.1 percentage points of labelled TL.
- The paper's near-zero BER at 15 dB was not reproduced. In this setting no learned receiver beats LMMSE.
- The full numbers are in `../results/` and `../figures/summary_s10.md`, and are discussed in the report.

## How to run

**On Kaggle (recommended):**

1. Create a Kaggle account and verify your phone number (needed for Internet access).
2. *Create > New Notebook > File > Import Notebook*, then upload `TL_OFDM_UWA_Kaggle.ipynb`.
3. In *Settings*, turn **Internet ON**. Choose a GPU accelerator (T4 or P100) if you can. CPU works, but the full run then took about 4 hours.
4. *Run All*. The first cell downloads the Watermark archive (~770 MB) from ffi.no and the target channel and noise (~190 MB) from Zenodo. The notebook writes the source files with `%%writefile`, runs `run_all.py` for stride 10 and stride 1, then draws the figures.

**Locally:**

```
pip install uwa-channels torch scikit-learn matplotlib scipy h5py
# put the data in data/ as in the notebook's first cell:
#   data/Watermark/input/channels/<CH>/mat/*.mat, data/red_1.mat, data/red_noise.mat
python run_all.py --stride1 10
python run_all.py --stride1 1 --stages pretrain,classical,tlonly --pre_epochs 8 --ft_max 150000
python make_figures.py s10
python make_figures.py s1
```

`run_all.py` options:
- `--stages`: any of `pretrain, classical, main, tlonly, efficiency, noise`;
- `--seeds`: number of seeds (default 3);
- `--pre_epochs`, `--ft_epochs`: training lengths;
- `--ft_max`: limit on fine-tuning samples, used for stride 1 to save memory.

## Code files

| File | Content |
|---|---|
| `ofdm_tl/channels.py` | loads the Watermark and library channels; converts a measured time-varying impulse response to baseband taps on the OFDM band |
| `ofdm_tl/ofdm.py` | OFDM transmitter, time-varying channel and receiver; 46-value CNN input features; LS, LMMSE and OMP receivers |
| `ofdm_tl/models.py` | the paper's CNN (Table 1), the FC-NN baseline, and the training loop (Adam, step learning rate, early stopping) |
| `ofdm_tl/data.py` | source (Watermark) and target (red) datasets; the target is split in time: first half for adaptation, second half for testing |
| `ofdm_tl/experiment.py` | builds inputs and labels; train/validation split |
| `ofdm_tl/noise.py` | pink noise and measured impulsive ocean noise (library noise models) |
| `run_all.py` | all experiments: pre-training, classical receivers, main comparison, data efficiency, realistic noise |
| `make_figures.py` | plots and summary tables |

## Assumptions (where the paper is not specific)

* **Input:** 23 complex values, split into real and imaginary parts (46 numbers). They are the received value on the subcarrier plus the LS channel estimates at its 22 nearest pilots, in frequency order. Each sample is scaled by its pilots' RMS.
* **OFDM band:** 4 kHz (3.91 Hz subcarrier spacing, 0.256 s symbols), so that it fits every channel, including KAU's 4–8 kHz band.
* **Doppler:** a resampling front end removes the bulk platform Doppler, so drift-compensated responses are used for the target channel.
* **No overlap:** adaptation frames and test frames come from different halves of the recording.
* **Learning rate:** Adam, initial learning rate 0.01, step decay, early stopping on the validation set.

AI tools (Claude) were used to help write the code and the report, as the test instructions permit.
