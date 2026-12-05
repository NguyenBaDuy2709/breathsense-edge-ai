# Stage 1 / Stage 2 alignment

## What is now shared
- `frontend_common.py` is the single source for the front-end:
  16 kHz, FFT 1024, hop 512, 64 Mel bands (0-8 kHz), 50 frames,
  input length 26112 samples (1.632 s), high-energy 1.632 s segment selection.
- Stage 1 = DCT(64->40) applied to the shared log-Mel [50, 64] -> MFCC [40, 50].
- Stage 2 = shared log-Mel [50, 64] directly.
- `shared_dct_basis_40x64.npy` is exported by both stages (identical).

## Fixed in this pass
- Stage 1 golden test used 25600 samples; it now uses 26112 like Stage 2.
- Stage 1 golden test now stores expected logits and INT8 outputs.
- Stage 1 `firmware_contract.txt` now includes input/output scale and zero-point.
- Stage 2 no longer has its own copy of the front-end.
- Removed the stray "No Silicon Labs AFG" print string.

## Important
- Any change to the front-end changes the model inputs. Both models must be retrained
  before any reported accuracy is valid. Numbers from earlier runs (84.33%, 82.26%) do not apply.
- MVP changes (see README 'MVP Compatibility'): Stage 1 GlobalMaxPooling2D -> MaxPooling2D((10,12)); Stage 2 filters 32/64/64 -> 30/60/60 so width x channels <= 2047. These require retraining.
- Other open items:
  - Stage 2 is still Conv2D + AveragePooling(12,16), not the DS-CNN described in the report.
  - Stage 2 model size was 111.7 KB in the report, above the 100 KB assert in the script.
- Segment selection (high-energy) is used by both stages. On-device, this requires a
  sliding-energy search over the incoming buffer; measure its cost on the EFR32.
- Validation is still used for model selection. A separate test set is still needed.

## Verified here
- Both stage paths produce log-Mel [50, 64]; Stage 1 MFCC matches `PureNumpyMFCC.process_audio` with max difference 0.0.
- Both scripts compile. Training and INT8 export were not run (no dataset in this environment).
