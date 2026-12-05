import os
import glob
import numpy as np
import librosa
import soundfile as sf
import tensorflow as tf
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, CSVLogger
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix, classification_report
import frontend_common as fc

# ==============================================================================
# 1. CONFIG & SHARED FRONTEND (imported from frontend_common, same as Stage 1)
# ==============================================================================
CONFIG = {
    "data_dir": "ml_model/raw_data_2",
    "export_dir": "integration_package_stage2",
    "classes": ["dry", "wet"],
    "sample_rate": fc.SAMPLE_RATE,
    "epochs": 120,
    "batch_size": 32,
    "learning_rate": 5e-4,
    "wet_weight_boost": 1.15,
    "seed": 42,
}

np.random.seed(CONFIG["seed"])
tf.random.set_seed(CONFIG["seed"])

N_FRAMES, N_MELS = fc.N_FRAMES, fc.N_MELS

def load_audio(file_path):
    wav, _ = librosa.load(file_path, sr=CONFIG["sample_rate"], mono=True)
    return fc.preprocess_wave(wav)

def augment_waveform(wav):
    aug = wav.copy() * np.random.uniform(0.90, 1.10)
    peak = np.max(np.abs(aug)) + 1e-8
    aug += np.random.normal(0, peak * np.random.uniform(0.001, 0.003), size=aug.shape)
    max_shift = int(0.04 * CONFIG["sample_rate"])
    shift = np.random.randint(-max_shift, max_shift + 1)
    if shift > 0: aug = np.pad(aug[:-shift], (shift, 0), mode="constant")
    elif shift < 0: aug = np.pad(aug[-shift:], (0, -shift), mode="constant")
    return np.clip(aug, -1.0, 1.0).astype(np.float32)

def audio_to_logmel(wav_fixed):
    return fc.logmel(wav_fixed)

def process_audio_file(file_path, augment=False):
    wav = load_audio(file_path)
    if augment: wav = augment_waveform(wav)
    return audio_to_logmel(wav)

def apply_spec_augment(spec, time_mask_max=3, freq_mask_max=3):
    aug = spec.copy()
    frames, channels = aug.shape
    mask_value = np.min(aug)
    f = np.random.randint(1, freq_mask_max + 1)
    f0 = np.random.randint(0, channels - f + 1)
    aug[:, f0:f0 + f] = mask_value
    t = np.random.randint(1, time_mask_max + 1)
    t0 = np.random.randint(0, frames - t + 1)
    aug[t0:t0 + t, :] = mask_value
    return aug

# ==============================================================================
# 3. MODEL ARCHITECTURE
# ==============================================================================
def build_base_model():
    reg = regularizers.l2(5e-5)
    inputs = layers.Input(shape=(N_FRAMES, N_MELS, 1), name="logmel_input")
    
    # Block 1: 50x64 -> 25x32
    x = layers.Conv2D(30, (5, 3), padding="same", use_bias=False, kernel_regularizer=reg)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(0.05)(x)
    
    # Block 2: 25x32 -> 12x16
    x = layers.Conv2D(60, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.AveragePooling2D((2, 2))(x)
    x = layers.SpatialDropout2D(0.10)(x)
    
    # Block 3: 12x16 -> 1x1
    x = layers.Conv2D(60, (3, 3), padding="same", use_bias=False, kernel_regularizer=reg)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.15)(x)
    
    x = layers.AveragePooling2D(pool_size=(12, 16))(x)
    x = layers.Reshape((60,))(x)
    
    # Classifier
    x = layers.Dense(32, activation="relu", kernel_regularizer=reg)(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(2, activation=None, name="logits")(x)
    
    return models.Model(inputs, outputs, name="stage2_logmel_cnn")

def build_train_model(base_model):
    inputs = layers.Input(shape=(N_FRAMES, N_MELS, 1))
    x = layers.GaussianNoise(0.002)(inputs)
    return models.Model(inputs, base_model(x), name="stage2_train")

# ==============================================================================
# 4. TRAINING & EVALUATION UTILS
# ==============================================================================
def load_dataset_paths():
    paths, labels = [], []
    for label, class_name in enumerate(CONFIG["classes"]):
        folder = os.path.join(CONFIG["data_dir"], class_name)
        if not os.path.exists(folder): continue
        for file in glob.glob(os.path.join(folder, "*.wav")):
            paths.append(file)
            labels.append(label)
    if not paths: raise RuntimeError("Không tìm thấy dataset.")
    return train_test_split(paths, labels, test_size=0.20, stratify=labels, random_state=CONFIG["seed"])

def evaluate_predictions(y_true, y_pred, title=""):
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CONFIG["classes"], digits=4)
    print(f"\n===== {title} =====\nBalanced Accuracy: {bal_acc:.4f}\nMacro F1: {macro_f1:.4f}\nConfusion Matrix:\n{cm}\n\nClassification Report:\n{report}")
    return bal_acc, macro_f1, cm, report

# ==============================================================================
# 5. MAIN EXECUTION
# ==============================================================================
def main():
    os.makedirs(CONFIG["export_dir"], exist_ok=True)
    train_paths, val_paths, train_labels, val_labels = load_dataset_paths()
    print(f"Train: {len(train_paths)} | Validation: {len(val_paths)}")

    # Extract clean training features for Normalization
    print("\n🔊 Extracting clean training features...")
    clean_train_specs = np.asarray([process_audio_file(p, augment=False) for p in train_paths], dtype=np.float32)
    global_mean, global_std = float(np.mean(clean_train_specs)), float(np.std(clean_train_specs))
    print(f"Global Mean: {global_mean} | Global Std: {global_std}")

    # Build Train and Val datasets
    print("\n🧠 Building datasets...")
    X_train, y_train = [], []
    for path, label, clean_spec in zip(train_paths, train_labels, clean_train_specs):
        X_train.append(clean_spec)
        y_train.append(label)
        X_train.append(apply_spec_augment(process_audio_file(path, augment=True)))
        y_train.append(label)
        
    X_val = [process_audio_file(p, augment=False) for p in val_paths]

    X_train = (np.asarray(X_train, dtype=np.float32) - global_mean) / (global_std + 1e-8)
    X_val = (np.asarray(X_val, dtype=np.float32) - global_mean) / (global_std + 1e-8)
    X_train, X_val = X_train[..., np.newaxis], X_val[..., np.newaxis]
    y_train, y_val = np.asarray(y_train, dtype=np.int32), np.asarray(val_labels, dtype=np.int32)

    # Class Weights
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    class_weight_dict[1] *= CONFIG["wet_weight_boost"]
    print("Class weights:", class_weight_dict)

    # Compile & Train
    base_model = build_base_model()
    train_model = build_train_model(base_model)
    train_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CONFIG["learning_rate"]),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"]
    )
    
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=7, min_lr=1e-6, verbose=1),
        CSVLogger(os.path.join(CONFIG["export_dir"], "training_log.csv"))
    ]

    print("\n🚀 Training Stage 2...\n")
    train_model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=CONFIG["epochs"],
                    batch_size=CONFIG["batch_size"], class_weight=class_weight_dict, callbacks=callbacks, verbose=1)

    # Float Evaluation & Threshold Search
    logits = base_model.predict(X_val, verbose=0)
    float_bal_acc, float_macro_f1, float_cm, float_report = evaluate_predictions(y_val, np.argmax(logits, axis=1), "FLOAT MODEL - ARGMAX")
    
    wet_prob = tf.nn.softmax(logits, axis=1).numpy()[:, 1]
    best_threshold, best_threshold_bal_acc, best_threshold_pred = 0.50, 0.0, None
    for threshold in np.arange(0.30, 0.71, 0.01):
        pred = (wet_prob >= threshold).astype(np.int32)
        score = balanced_accuracy_score(y_val, pred)
        if score > best_threshold_bal_acc:
            best_threshold_bal_acc, best_threshold, best_threshold_pred = score, threshold, pred
    
    print(f"\nBest validation wet threshold: {best_threshold:.2f}\nBalanced Accuracy with threshold: {best_threshold_bal_acc:.4f}")
    evaluate_predictions(y_val, best_threshold_pred, "FLOAT MODEL - TUNED THRESHOLD")
    base_model.save(os.path.join(CONFIG["export_dir"], "stage2_float.keras"))

    # INT8 Quantization
    print("\n📦 Converting Stage 2 to INT8...")
    representative_indices = np.random.default_rng(CONFIG["seed"]).choice(len(X_train), size=min(100, len(X_train)), replace=False)
    def representative_data_gen():
        for idx in representative_indices: yield [tf.cast(X_train[idx:idx + 1], tf.float32)]
            
    converter = tf.lite.TFLiteConverter.from_keras_model(base_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_data_gen
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    
    tflite_model = converter.convert()
    model_path = os.path.join(CONFIG["export_dir"], "stage2_final_logmel_int8.tflite")
    with open(model_path, "wb") as f: f.write(tflite_model)
    
    size_kb = len(tflite_model) / 1024.0
    print(f"\nINT8 Model Size: {size_kb:.2f} KB")
    assert size_kb <= 100.0, f"Model vượt 100 KB: {size_kb:.2f} KB"

    # INT8 Interpreter & Validation
    interpreter = tf.lite.Interpreter(model_content=tflite_model)
    interpreter.allocate_tensors()
    input_details, output_details = interpreter.get_input_details()[0], interpreter.get_output_details()[0]
    input_scale, input_zero_point = input_details["quantization"]
    output_scale, output_zero_point = output_details["quantization"]

    print("\n🔬 Evaluating INT8 model...")
    int8_predictions = []
    for sample in X_val:
        input_int8 = np.clip(np.round(sample[np.newaxis, ...] / input_scale + input_zero_point), -128, 127).astype(np.int8)
        interpreter.set_tensor(input_details["index"], input_int8)
        interpreter.invoke()
        output_int8 = interpreter.get_tensor(output_details["index"])[0]
        int8_predictions.append(int(np.argmax(output_int8)))
        
    int8_bal_acc, int8_macro_f1, int8_cm, int8_report = evaluate_predictions(y_val, np.asarray(int8_predictions), "INT8 MODEL")

    # Golden Test Generation
    print("\n🧪 Creating Golden Test...")
    golden_dir = os.path.join(CONFIG["export_dir"], "golden_test")
    os.makedirs(golden_dir, exist_ok=True)
    golden_wav = load_audio(val_paths[0])
    golden_logmel = audio_to_logmel(golden_wav)
    golden_normalized = (golden_logmel - global_mean) / (global_std + 1e-8)
    golden_input_float = golden_normalized[np.newaxis, ..., np.newaxis].astype(np.float32)
    golden_input_int8 = np.clip(np.round(golden_input_float / input_scale + input_zero_point), -128, 127).astype(np.int8)
    
    interpreter.set_tensor(input_details["index"], golden_input_int8)
    interpreter.invoke()
    golden_output_int8 = interpreter.get_tensor(output_details["index"])
    golden_output_float = (golden_output_int8.astype(np.float32) - output_zero_point) * output_scale

    sf.write(os.path.join(golden_dir, "golden.wav"), golden_wav, CONFIG["sample_rate"], subtype="PCM_16")
    np.save(os.path.join(golden_dir, "golden_logmel_50x64.npy"), golden_logmel)
    np.save(os.path.join(golden_dir, "golden_normalized.npy"), golden_input_float)
    np.save(os.path.join(golden_dir, "golden_input_int8.npy"), golden_input_int8)
    np.save(os.path.join(golden_dir, "golden_output_int8.npy"), golden_output_int8)
    np.save(os.path.join(golden_dir, "golden_output_logits.npy"), golden_output_float)
    np.save(os.path.join(CONFIG["export_dir"], "shared_dct_basis_40x64.npy"), fc.DCT_BASIS)

    # Reports & Firmware Contract
    firmware_contract = f"""=== SHARED FRONTEND ===
Sample Rate = 16000 Hz
FFT Size = 1024
Hop Length = 512
Mel Bands = 64
Frames = 50
Input Samples = 26112
Duration = 1.632 s
Shared Log-Mel = [50][64]

=== STAGE 1 ===
Log-Mel [50][64] -> DCT 64->40 -> MFCC [40][50]

=== STAGE 2 ===
Model Input = [1][50][64][1]
Classes = 0:dry, 1:wet
Global Mean = {global_mean}
Global Std = {global_std}
Input Scale = {input_scale}
Input ZeroPoint = {input_zero_point}
Output Scale = {output_scale}
Output ZeroPoint = {output_zero_point}
Validation-tuned Wet Threshold = {best_threshold:.2f}
"""
    with open(os.path.join(CONFIG["export_dir"], "firmware_contract.txt"), "w", encoding="utf-8") as f:
        f.write(firmware_contract)
        
    report_content = f"=== FLOAT ARGMAX ===\nBalanced Accuracy = {float_bal_acc:.6f}\nMacro F1 = {float_macro_f1:.6f}\n\n{float_cm}\n\n{float_report}\n\n"
    report_content += f"=== INT8 ===\nBalanced Accuracy = {int8_bal_acc:.6f}\nMacro F1 = {int8_macro_f1:.6f}\n\n{int8_cm}\n\n{int8_report}\n\n"
    report_content += f"=== THRESHOLD ANALYSIS ===\nBest validation threshold = {best_threshold:.2f}\nBalanced Accuracy = {best_threshold_bal_acc:.6f}\n"
    with open(os.path.join(CONFIG["export_dir"], "validation_report.txt"), "w", encoding="utf-8") as f:
        f.write(report_content)

    print("\n==========================================\n STAGE 2 TRAINING COMPLETE\n==========================================")
    print(f"Model: {model_path}\nSize: {size_kb:.2f} KB\nShared Log-Mel: [50,64]\nGolden Test: {golden_dir}")

if __name__ == "__main__":
    main()