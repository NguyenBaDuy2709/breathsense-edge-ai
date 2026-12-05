import numpy as np

class PureNumpyMFCC:
    def __init__(self, sample_rate=16000, n_fft=1024, hop_length=512, 
                 n_mels=64, n_mfcc=40, fmin=0.0, fmax=8000.0, expected_frames=50):
        self.sample_rate = sample_rate
        self.n_fft, self.hop_length = n_fft, hop_length
        self.n_mels, self.n_mfcc = n_mels, n_mfcc
        self.fmin, self.fmax = fmin, fmax
        self.expected_frames = expected_frames

        # Hanning Window
        n = np.arange(self.n_fft)
        self.window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / self.n_fft)

        # Pre-compute matrices
        self.mel_basis = self._create_mel_filterbank()
        self.dct_basis = self._create_dct_matrix()

    def _hz_to_mel(self, hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def _create_mel_filterbank(self):
        mel_min, mel_max = self._hz_to_mel(self.fmin), self._hz_to_mel(self.fmax)
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = self._mel_to_hz(mel_points)
        bin_points = np.floor((self.n_fft + 1) * hz_points / self.sample_rate).astype(int)

        weights = np.zeros((self.n_mels, 1 + self.n_fft // 2), dtype=np.float32)
        for i in range(1, self.n_mels + 1):
            left, center, right = bin_points[i - 1], bin_points[i], bin_points[i + 1]
            for j in range(left, center):
                weights[i - 1, j] = (j - left) / (center - left)
            for j in range(center, right):
                weights[i - 1, j] = (right - j) / (right - center)
            weights[i - 1] *= 2.0 / (hz_points[i + 1] - hz_points[i - 1]) # Normalize
            
        return weights

    def _create_dct_matrix(self):
        basis = np.empty((self.n_mfcc, self.n_mels), dtype=np.float32)
        for k in range(self.n_mfcc):
            for n in range(self.n_mels):
                basis[k, n] = np.cos(np.pi * k * (2.0 * n + 1.0) / (2.0 * self.n_mels))
                
        basis[0] *= np.sqrt(1.0 / self.n_mels)
        basis[1:] *= np.sqrt(2.0 / self.n_mels)
        return basis

    # =========================================================
    # PCM -> LOG-MEL
    # =========================================================
    def process_logmel(self, audio_array):
        target_len = self.n_fft + (self.expected_frames - 1) * self.hop_length
        if len(audio_array) < target_len:
            audio_pad = np.pad(audio_array, (0, target_len - len(audio_array)), mode="constant")
        else:
            audio_pad = audio_array[:target_len]

        logmel_frames = []
        for i in range(self.expected_frames):
            start = i * self.hop_length
            frame = audio_pad[start:start + self.n_fft]
            windowed = frame * self.window
            spectrum = np.fft.rfft(windowed)
            power_spec = np.real(spectrum) ** 2 + np.imag(spectrum) ** 2
            
            mel_energies = np.dot(self.mel_basis, power_spec)
            logmel_frames.append(np.log(mel_energies + 1e-6))

        return np.array(logmel_frames, dtype=np.float32) # Shape: [50, 64]

    # =========================================================
    # PCM -> LOG-MEL -> DCT -> MFCC
    # =========================================================
    def process_audio(self, audio_array):
        logmel = self.process_logmel(audio_array) # [50, 64]
        mfcc = np.dot(logmel, self.dct_basis.T)   # [50, 64] @ [64, 40] -> [50, 40]
        return mfcc.T.astype(np.float32)          # Stage 1 cần [40, 50]