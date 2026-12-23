import os
import random
import torch

from pathlib import Path


class CheckpointManager:

    def __init__(self, directory="checkpoints"):

        self.directory = Path(directory)

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def save(
        self,
        filename,
        model,
        optimizer,
        epoch,
        next_batch,
        global_step,
        best_wer,
        config,
        vocabulary,
        scheduler=None,
        scaler=None,
        extra_state=None
    ):

        checkpoint = {

            "format_version": 1,

            "model_state_dict": model.state_dict(),

            "optimizer_state_dict": optimizer.state_dict(),

            "epoch": epoch,

            "next_batch": next_batch,

            "global_step": global_step,

            "best_wer": best_wer,

            "extra_state": extra_state or {},

            "config": config,

            "vocabulary": vocabulary,

            "python_random_state": random.getstate(),

            "torch_random_state": torch.get_rng_state(),

            "cuda_random_state": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),

            "scheduler_state_dict": (
                scheduler.state_dict()
                if scheduler is not None
                else None
            ),

            "scaler_state_dict": (
                scaler.state_dict()
                if scaler is not None
                else None
            )
        }

        path = self.directory / filename

        temporary_path = self.directory / (
            filename + ".tmp"
        )

        # Write the new checkpoint first
        with open(temporary_path, "wb") as file:

            torch.save(checkpoint, file)

            file.flush()

            os.fsync(file.fileno())

        # Replace the previous checkpoint only
        # after the new file has been written
        os.replace(temporary_path, path)

        size = path.stat().st_size / (1024 ** 2)

        print(
            f"Checkpoint saved: {path} "
            f"({size:.2f} MiB)"
        )

        return path

    def load(
        self,
        filename,
        model,
        optimizer,
        config,
        vocabulary,
        scheduler=None,
        scaler=None
    ):

        path = self.directory / filename

        if not path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {path}"
            )

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["format_version"] != 1:

            raise ValueError(
                "Unsupported checkpoint format"
            )

        if checkpoint["config"] != config:

            raise ValueError(
                "Training configuration mismatch"
            )

        if checkpoint["vocabulary"] != vocabulary:

            raise ValueError(
                "Tokenizer vocabulary mismatch"
            )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if scheduler is not None:

            if checkpoint["scheduler_state_dict"] is None:
                raise ValueError("Missing scheduler state")

            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        if scaler is not None:

            if checkpoint["scaler_state_dict"] is None:
                raise ValueError("Missing scaler state")

            scaler.load_state_dict(
                checkpoint["scaler_state_dict"]
            )

        random.setstate(
            checkpoint["python_random_state"]
        )

        torch.set_rng_state(
            checkpoint["torch_random_state"]
        )

        if (
            torch.cuda.is_available()
            and checkpoint["cuda_random_state"] is not None
        ):

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_random_state"]
            )

        print(f"Checkpoint loaded: {path}")

        print("Epoch:", checkpoint["epoch"])

        print("Next batch:", checkpoint["next_batch"])

        print("Global step:", checkpoint["global_step"])

        return {

        "epoch": checkpoint["epoch"],

        "next_batch": checkpoint["next_batch"],

        "global_step": checkpoint["global_step"],

        "best_wer": checkpoint["best_wer"],

        "extra_state": checkpoint.get("extra_state", {})

    }