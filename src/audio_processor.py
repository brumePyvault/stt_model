import torch
import soundfile as sf


class AudioProcessor:

    def __init__(
        self,
        sample_rate=16000,
        n_fft=512,
        win_length=400,
        hop_length=160
    ):

        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.win_length = win_length
        self.hop_length = hop_length

        self.num_features = (n_fft // 2) + 1

        self.window = torch.hann_window(
            self.win_length
        )

    def load_audio(self, file_path):

        audio, sample_rate = sf.read(
            file_path,
            dtype="float32"
        )

        if sample_rate != self.sample_rate:
            raise ValueError(
                f"Expected {self.sample_rate} Hz, "
                f"received {sample_rate} Hz"
            )

        # Convert stereo recordings to mono
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        waveform = torch.from_numpy(audio)

        if waveform.numel() == 0:
            raise ValueError("Empty audio file")

        return waveform

    def compute_spectrogram(self, waveform):

        spectrum = torch.stft(
            waveform,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window.to(waveform.device),
            center=True,
            pad_mode="constant",
            return_complex=True
        )

        power_spectrum = spectrum.abs().square()

        log_spectrum = torch.log(
            power_spectrum + 1e-6
        )

        return log_spectrum

    def normalize(self, spectrogram):

        mean = spectrogram.mean()

        std = spectrogram.std(unbiased=False)

        normalized = (
            spectrogram - mean
        ) / (std + 1e-6)

        return normalized

    def extract_features(self, waveform):

        spectrogram = self.compute_spectrogram(
            waveform
        )

        features = self.normalize(
            spectrogram
        )

        # Return [time frames, frequency bins]
        return features.transpose(0, 1).contiguous()

    def process_file(self, file_path):

        waveform = self.load_audio(file_path)

        features = self.extract_features(waveform)

        return features