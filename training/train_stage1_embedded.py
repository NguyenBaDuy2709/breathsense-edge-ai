import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import librosa
import soundfile as sf
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import frontend_common as fc

CONFIG = {
    "data_dir": "ml_model/raw_data",
    "export_dir": "integration_package_stage1",
    "classes": ["cough", "other", "sneeze", "speech"],
    "seed": 42,
    "epochs": 150,
    "batch_size": 32,
    "learning_rate": 1e-3,
}

np.random.seed(CONFIG["seed"])
tf.random.set_seed(CONFIG["seed"])


def augment_waveform(wav):
    """Waveform-domain augmentation (train only). Pitch shift is +/-1 semitone."""
    noise_amp = 0.005 * np.random.uniform() * np.amax(np.abs(wav))
    wav = wav + noise_amp * np.random.normal(size=wav.shape[0])
    wav = librosa.effects.pitch_shift(wav, sr=fc.SAMPLE_RATE, n_steps=np.random.uniform(-1, 1))
    return np.clip(wav, -1.0, 1.0).astype(np.float32)


def load_wave(path):
    wav, _ = librosa.load(path, sr=fc.SAMPLE_RATE, mono=True)
    return wav


def features_from_wave(wav, augment=False):
    if len(wav) < 1024:
        return None
    if augment:
        wav = augment_waveform(wav)
    fixed = fc.preprocess_wave(wav)
    lm = fc.logmel(fixed)
    return fc.mfcc_from_logmel(lm)[..., np.newaxis]  # (40, 50, 1)


def get_model(num_classes):
    reg = regularizers.l2(1e-4)
    return models.Sequential([
        layers.Input(shape=(fc.N_MFCC, fc.N_FRAMES, 1)),
        layers.Conv2D(32, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(0.2),
        layers.Conv2D(64, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.MaxPooling2D((2, 2)), layers.Dropout(0.2),
        layers.Conv2D(128, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg),
        layers.BatchNormalization(), layers.Activation("relu"),
        layers.Dropout(0.3),
        layers.MaxPooling2D(pool_size=(10, 12)),  # full 10x12 map after two 2x2 pools; same as global max, MVP-accelerated
        layers.Dense(64, activation="relu", kernel_regularizer=reg),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation=None),  # logits
    ])


def main():
    os.makedirs(CONFIG["export_dir"], exist_ok=True)
    class_names = CONFIG["classes"]

    pairs = []
    for f in glob.glob(os.path.join(CONFIG["data_dir"], "*", "*.wav")):
        cls = os.path.basename(os.path.dirname(f))
        if cls in class_names:
            pairs.append((f, class_names.index(cls)))

    # Split file paths first; validation is never augmented.
    train_pairs, val_pairs = train_test_split(
        pairs, test_size=0.2, random_state=CONFIG["seed"],
        stratify=[y for _, y in pairs])

    X_train, y_train = [], []
    for f, y in train_pairs:
        wav = load_wave(f)
        for aug in (False, True):
            feat = features_from_wave(wav, augment=aug)
            if feat is not None:
                X_train.append(feat); y_train.append(y)

    X_val, y_val = [], []
    for f, y in val_pairs:
        feat = features_from_wave(load_wave(f), augment=False)
        if feat is not None:
            X_val.append(feat); y_val.append(y)

    X_train = np.asarray(X_train, dtype=np.float32)
    X_val = np.asarray(X_val, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int32)
    y_val = np.asarray(y_val, dtype=np.int32)

    # Global normalization from TRAIN only.
    global_mean = float(np.mean(X_train))
    global_std = float(np.std(X_train))
    X_train = (X_train - global_mean) / (global_std + 1e-8)
    X_val = (X_val - global_mean) / (global_std + 1e-8)

    weights = compute_class_weight("balanced", classes=np.unique(y_train), y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(np.unique(y_train), weights)}

    model = get_model(len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"], clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=30, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10, min_lr=1e-6, verbose=1),
    ]
    model.fit(X_train, y_train, validation_data=(X_val, y_val),
              epochs=CONFIG["epochs"], batch_size=CONFIG["batch_size"],
              class_weight=class_weight, callbacks=callbacks, verbose=1)

    model.save(os.path.join(CONFIG["export_dir"], "stage1_float.keras"))

    # INT8 export. Representative data is fed one sample at a time.
    rng = np.random.default_rng(CONFIG["seed"])
    rep_idx = rng.choice(len(X_train), size=min(100, len(X_train)), replace=False)

    def rep_gen():
        for i in rep_idx:
            yield [X_train[i:i + 1].astype(np.float32)]

    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = rep_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    tflite = converter.convert()
    tflite_path = os.path.join(CONFIG["export_dir"], "stage1_final_mfcc_int8.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite)

    interp = tf.lite.Interpreter(model_content=tflite)
    interp.allocate_tensors()
    in_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]
    in_scale, in_zp = in_d["quantization"]
    out_scale, out_zp = out_d["quantization"]

    # Golden test: same segment path as firmware, with expected outputs saved.
    golden_dir = os.path.join(CONFIG["export_dir"], "golden_test")
    os.makedirs(golden_dir, exist_ok=True)
    golden_wav = load_wave(val_pairs[0][0])
    golden_fixed = fc.preprocess_wave(golden_wav)
    golden_lm = fc.logmel(golden_fixed)
    golden_mfcc = fc.mfcc_from_logmel(golden_lm)[..., np.newaxis]
    golden_norm = ((golden_mfcc - global_mean) / (global_std + 1e-8)).astype(np.float32)
    golden_in_int8 = np.clip(np.round(golden_norm[None] / in_scale + in_zp), -128, 127).astype(np.int8)
    interp.set_tensor(in_d["index"], golden_in_int8)
    interp.invoke()
    golden_out_int8 = interp.get_tensor(out_d["index"])
    golden_logits = (golden_out_int8.astype(np.float32) - out_zp) * out_scale

    sf.write(os.path.join(golden_dir, "golden.wav"), golden_fixed, fc.SAMPLE_RATE, subtype="PCM_16")
    np.save(os.path.join(golden_dir, "golden_logmel_50x64.npy"), golden_lm)
    np.save(os.path.join(golden_dir, "golden_input_int8.npy"), golden_in_int8)
    np.save(os.path.join(golden_dir, "golden_output_int8.npy"), golden_out_int8)
    np.save(os.path.join(golden_dir, "golden_output_logits.npy"), golden_logits)

    np.save(os.path.join(CONFIG["export_dir"], "shared_dct_basis_40x64.npy"), fc.DCT_BASIS)
    with open(os.path.join(CONFIG["export_dir"], "firmware_contract.txt"), "w", encoding="utf-8") as f:
        f.write(
            "=== SHARED FRONTEND (same as Stage 2) ===\n"
            f"Sample Rate = {fc.SAMPLE_RATE}\nFFT Size = {fc.N_FFT}\nHop Length = {fc.HOP_LENGTH}\n"
            f"Mel Bands = {fc.N_MELS}\nFrames = {fc.N_FRAMES}\nInput Samples = {fc.TARGET_SAMPLES}\n"
            "Shared Log-Mel = [50][64]\n\n"
            "=== STAGE 1 ===\n"
            "Log-Mel [50][64] -> DCT 64->40 (shared_dct_basis_40x64) -> MFCC [40][50]\n"
            f"Global Mean = {global_mean}\nGlobal Std = {global_std}\n"
            f"Input Scale = {in_scale}\nInput ZeroPoint = {in_zp}\n"
            f"Output Scale = {out_scale}\nOutput ZeroPoint = {out_zp}\n"
            "Classes = 0:cough, 1:other, 2:sneeze, 3:speech\n"
        )
    print("Stage 1 export complete:", tflite_path)


if __name__ == "__main__":
    main()
