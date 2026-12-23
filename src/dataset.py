from pathlib import Path

import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from src.audio_processor import AudioProcessor
from src.tokenizer import Tokenizer


class SpeechDataset(Dataset):

    def __init__(
        self,
        root="data/raw/LibriSpeech",
        subsets=("train-clean-100", "train-clean-360")
    ):

        self.root = Path(root)

        self.audio_processor = AudioProcessor()
        self.tokenizer = Tokenizer()

        self.samples = []

        for subset in subsets:

            folder = self.root / subset

            if not folder.is_dir():
                raise FileNotFoundError(
                    f"Dataset not found: {folder}"
                )

            print(f"Indexing {subset}...")

            count = 0

            for transcript_file in sorted(
                folder.rglob("*.trans.txt")
            ):

                with open(
                    transcript_file,
                    encoding="utf-8"
                ) as file:

                    for line in file:

                        audio_id, text = (
                            line.strip().split(" ", 1)
                        )

                        audio_path = (
                            transcript_file.parent
                            / f"{audio_id}.flac"
                        )

                        self.samples.append({
                            "id": audio_id,
                            "path": audio_path,
                            "text": text.upper(),
                            "subset": subset
                        })

                        count += 1

            if count == 0:
                raise ValueError(
                    f"No samples found in {folder}"
                )

            print(f"Indexed {count:,} recordings")

        print(f"Total samples: {len(self.samples):,}")

    def __len__(self):

        return len(self.samples)

    def __getitem__(self, index):

        sample = self.samples[index]

        features = self.audio_processor.process_file(
            sample["path"]
        )

        tokens = self.tokenizer.encode(
            sample["text"]
        )

        targets = torch.tensor(
            tokens,
            dtype=torch.long
        )

        return {
            "id": sample["id"],
            "features": features,
            "targets": targets,
            "text": sample["text"],
            "subset": sample["subset"]
        }

def collate_batch(batch):

    features = [
        sample["features"]
        for sample in batch
    ]

    targets = [
        sample["targets"]
        for sample in batch
    ]

    texts = [
        sample["text"]
        for sample in batch
    ]

    ids = [
        sample["id"]
        for sample in batch
    ]

    # Preserve original audio lengths
    input_lengths = torch.tensor(
        [feature.shape[0] for feature in features],
        dtype=torch.long
    )

    # Preserve original transcript lengths
    target_lengths = torch.tensor(
        [len(target) for target in targets],
        dtype=torch.long
    )

    # Pad audio features
    padded_features = pad_sequence(
        features,
        batch_first=True,
        padding_value=0.0
    )

    # Combine transcript tokens for CTC
    combined_targets = torch.cat(targets)

    return {
        "features": padded_features,
        "targets": combined_targets,
        "input_lengths": input_lengths,
        "target_lengths": target_lengths,
        "texts": texts,
        "ids": ids
    }