import torch
import jiwer

from tqdm import tqdm


class SpeechMetrics:

    def __init__(self, tokenizer):

        self.tokenizer = tokenizer

        self.reset()

    def reset(self):

        self.references = []

        self.predictions = []

    def update(
        self,
        outputs,
        output_lengths,
        references
    ):

        predicted_tokens = outputs.argmax(
            dim=-1
        ).cpu()

        for i, tokens in enumerate(predicted_tokens):

            length = int(output_lengths[i])

            tokens = tokens[:length].tolist()

            prediction = self.tokenizer.ctc_decode(
                tokens
            )

            prediction = " ".join(
                prediction.strip().split()
            )

            reference = " ".join(
                references[i].strip().split()
            )

            self.references.append(reference)

            self.predictions.append(prediction)

    def compute(self):

        if not self.references:

            raise ValueError(
                "No recordings evaluated"
            )

        wer = jiwer.wer(
            self.references,
            self.predictions
        )

        cer = jiwer.cer(
            self.references,
            self.predictions
        )

        exact_matches = sum(
            reference == prediction
            for reference, prediction in zip(
                self.references,
                self.predictions
            )
        )

        total = len(self.references)

        return {
            "wer": wer,
            "cer": cer,
            "exact_matches": exact_matches,
            "total": total,
            "sentence_accuracy": exact_matches / total
        }

    def get_examples(self, count=5):

        return list(
            zip(
                self.references[:count],
                self.predictions[:count]
            )
        )


@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    tokenizer,
    device
):

    previous_mode = model.training

    model.eval()

    metrics = SpeechMetrics(tokenizer)

    total_loss = 0.0

    total_recordings = 0

    try:

        progress = tqdm(
            loader,
            desc="Validating",
            unit="batch"
        )

        for batch in progress:

            features = batch["features"].to(
                device,
                non_blocking=True
            )

            targets = batch["targets"].to(
                device,
                non_blocking=True
            )

            input_lengths = batch["input_lengths"]

            target_lengths = batch["target_lengths"]

            outputs, output_lengths = model(
                features,
                input_lengths
            )

            log_probs = outputs.float().transpose(
                0, 1
            ).contiguous()

            loss = criterion(
                log_probs,
                targets,
                output_lengths,
                target_lengths
            )

            if not torch.isfinite(loss):

                raise RuntimeError(
                    "Invalid validation loss"
                )

            batch_size = features.size(0)

            total_loss += loss.item() * batch_size

            total_recordings += batch_size

            metrics.update(
                outputs,
                output_lengths,
                batch["texts"]
            )

            progress.set_postfix(
                loss=f"{total_loss / total_recordings:.4f}"
            )

        results = metrics.compute()

        results["loss"] = (
            total_loss / total_recordings
        )

        results["examples"] = metrics.get_examples(
            count=5
        )

        return results

    finally:

        model.train(previous_mode)