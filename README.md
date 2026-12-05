# BreathSense – On-device Cough Detection (EFR32xG26)

Edge-AI pipeline for a privacy-first cough monitor. A wearable end device captures 16 kHz audio,
decides locally whether a cough happened, and sends only event metadata. Raw audio never leaves
the device.

> **Research prototype.** Not a medical device. The system supports staff review and does not
> provide diagnosis.

Team: SATY IoT_PTIT (IoT Challenge 2026). This repository contains the **Edge AI / TinyML** part only.

## Pipeline

```mermaid
flowchart TD
    A[Mic 16 kHz] --> B[Ring buffer]
    B --> C[1.632 s window]
    C --> D["Shared log-Mel [50 x 64]<br/>computed once"]
    D --> E["DCT 64→40"]
    E --> F["MFCC [40 x 50]"]
    F --> G["Stage 1 CNN<br/>cough / other / sneeze / speech"]
    G -->|no stable cough| B
    G -->|stable cough| H["Stage 2 CNN<br/>dry / wet"]
    D -. reused, not recomputed .-> H
```

- **Stage 1** is a 4-class gate. It runs continuously on MFCC features and outputs logits. The
  firmware compares the cough logit with a fixed threshold.
- **Stage 2** runs only after a stable cough is detected. It reuses the log-Mel tensor already
  computed for Stage 1, so the FFT is not repeated.

## Shared Front-End
Both stages use `training/frontend_common.py`:

| Parameter | Value |
|---|---|
| Sample rate | 16 kHz, mono |
| Window | 1.632 s = 26,112 samples |
| FFT / hop | 1024 / 512 |
| Mel bands | 64 (0–8 kHz) |
| Frames | 50 |
| Log-Mel tensor | [50 x 64] |
| Stage 1 input | MFCC [40 x 50] = DCT(64→40) applied to the log-Mel |
| Segment selection | highest-energy 1.632 s segment; short clips are centre-padded |

The DCT basis is exported as `shared_dct_basis_40x64.npy` and used by both the training script and
the firmware.

## Model Selection: Stage 1 Features (MFCC vs Log-Mel)

Both feature types were compared on the same 868-sample validation split (team report). These
results were measured **before** the front-end alignment and MVP changes below, so they are a
reference, not a final result. Stage 1 must be retrained and re-evaluated.

| Metric | Log-Mel | MFCC |
|---|---|---|
| Overall accuracy | **84.33%** | 82.26% |
| ROC-AUC (macro) | **0.9637** | 0.9619 |
| Cough precision | **84.08%** | 79.62% |
| Cough recall | 88.36% | **92.36%** |
| Cough F1 | **0.8617** | 0.8552 |

**Why MFCC for Stage 1.** Stage 1 is the gate that starts Stage 2. A cough that Stage 1 misses cannot
be recovered later, while a false alarm can be filtered by post-processing. Stage 1 therefore
prioritizes cough recall. MFCC detected 254 of 275 coughs, against 243 for Log-Mel.

**Trade-off.** Log-Mel is better on accuracy, precision and F1. MFCC's advantage is about 11 coughs
out of 275, and it produces more false cough alarms (precision 79.62% vs 84.08%).

**Open check.** After retraining, compare precision at the same cough recall (92.36%) for both feature
types. If Log-Mel has higher precision at that recall, the recall argument alone does not justify MFCC,
and the choice should be revisited.

## Repository Layout
```
training/
├── frontend_common.py        # shared front-end (single source of truth)
├── mfcc_reference.py         # numpy log-Mel and MFCC reference engine
├── train_stage1_embedded.py  # Stage 1 training, INT8 export, golden test
├── train_stage2_embedded.py  # Stage 2 training, threshold selection, INT8 export, golden test
├── requirements.txt
└── ALIGNMENT_CHANGES.md      # what was aligned and what remains open
profiling/
└── profile_models.sh         # MLTK profiling of both INT8 models
```

## Training

```bash
cd training
pip install -r requirements.txt

# Expected dataset layout (not included):
#   ml_model/raw_data/{cough,other,sneeze,speech}/*.wav   -> Stage 1
#   ml_model/raw_data_2/{dry,wet}/*.wav                   -> Stage 2

python train_stage1_embedded.py
python train_stage2_embedded.py
```

Each script writes to its own `integration_package*` folder:
- `*.tflite` INT8 model.
- `firmware_contract.txt`: scale, zero-point, normalization constants and class order.
- `golden_test/`: a reference clip with expected log-Mel, INT8 input and INT8/float outputs.
- Stage 2 also writes `validation_report.txt` and `training_log.csv`.

Stage 2 asserts that the INT8 model is at most 100 KB.

## Validation Protocol
- Files are split **before** augmentation. Validation data is never augmented.
- Model selection and the Stage 2 wet threshold use the **validation** split, so validation numbers
  are optimistic. A separate held-out test split is still needed.
- The public datasets provide no speaker or session IDs, so the split is **per file**, not per
  person. Results should not be read as generalization to unseen people.

## MVP Compatibility
Silicon Labs accelerates `CONV_2D`, `DEPTHWISE_CONV_2D`, `AVERAGE_POOL_2D`, `MAX_POOL_2D`,
`FULLY_CONNECTED` and `ADD`, and only when each tensor satisfies `width x channels <= 2047` with every
dimension at most 1024. Other operators or larger tensors fall back to CMSIS-NN or reference kernels,
which is correct but slower.

| Model | Change | Reason |
|---|---|---|
| Stage 1 | `GlobalMaxPooling2D` replaced by `MaxPooling2D((10, 12))` | Same result (max over the full 10x12 map), but an accelerated op |
| Stage 2 | Block 1 uses 30 filters (was 32) | 50x64x32 output is 2048 wide x channels, one over the limit |
| Stage 2 | Blocks 2–3 use 60 filters (was 64) | 25x32x64 output is 2048, one over the limit |

These checks were done by arithmetic on the layer shapes. Confirm them on the actual `.tflite`
(for example with Netron) before reporting speed or energy.

## Profiling
Flash and RAM are measured with the Silicon Labs MLTK profiler. `profiling/profile_models.sh` runs
each INT8 model without an accelerator, on the MVP simulator, and on a connected board. Results are
written to `profiling/results/`. `Unsupported Layer Count` should be 0 for an MVP-friendly model.
RAM from MLTK is the TFLite Micro runtime memory, not total firmware RAM.

## Known Limitations
- Stage 2 is a plain Conv2D network, not a depthwise-separable CNN.
- The filter changes above require retraining. Earlier models are not compatible.
- Data is public and small. Noisy-room and cross-person performance are unvalidated.
- The high-energy segment search runs over the incoming buffer. Its on-device cost must be measured.

## Data
This repository does not include audio. Datasets used for training have their own licenses:
- COUGHVID (EPFL) for Stage 2 dry/wet labels.
- VocalSound and other common-sound sources for Stage 1.

Check each dataset's license and attribution requirements before publishing results.

## Privacy and Clinical Boundary
- Raw audio stays on the device. Only event metadata (timestamp, type, duration, counter) is sent.
- Outputs support staff review. They are not a diagnosis.

## My Contributions
Edge AI / TinyML:
- Front-end and log-Mel / MFCC reference pipeline shared by both stages.
- Data preprocessing, waveform augmentation and SpecAugment.
- Stage 1 and Stage 2 CNN design and training.
- Split-first validation protocol and Stage 2 threshold selection.
- INT8 post-training quantization with a 100-sample representative dataset.
- Golden test and firmware contract for on-device verification.
- Feature-type comparison (MFCC vs Log-Mel) and MVP-compatible model changes.
- Profiling scripts for EFR32xG26 with MLTK.

## Team
- Võ Quang Vinh – end-device hardware and firmware.
- Nguyễn Bá Duy – Edge AI / TinyML (this repository).
- Nguyễn Đăng Doanh – gateway and backend.
- Nguyễn Ngọc Huyền Trang – dashboard and data.

## License
[Choose one: MIT, or "All rights reserved. For reference only."]
