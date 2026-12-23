import random
import signal
import time

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from tqdm import tqdm

from src.config import Config
from src.model import SoronexaSTT
from src.tokenizer import Tokenizer
from src.dataset import SpeechDataset, collate_batch
from src.sampler import ResumableBatchSampler
from src.checkpoint import CheckpointManager
from src.metrics import validate


class Trainer:

    def __init__(self, smoke_test=False):

        self.config = Config

        self.smoke_test = smoke_test

        self.stop_requested = False

        Config.create_directories()

        self.device = torch.device(Config.DEVICE)

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")

        if Config.MIXED_PRECISION:
            raise ValueError("This trainer currently uses FP32")

        if Config.GRADIENT_ACCUMULATION != 1:
            raise ValueError("Gradient accumulation must be 1")

        random.seed(Config.SEED)

        torch.manual_seed(Config.SEED)

        self.tokenizer = Tokenizer()

        self.epoch = 0
        self.next_batch = 0
        self.global_step = 0

        self.best_wer = float("inf")

        self.epochs_without_improvement = 0

        self.epoch_loss_sum = 0.0
        self.epoch_recordings = 0

        self.checkpoint_dir = Config.CHECKPOINT_DIR

        self.log_dir = Config.LOG_DIR

        if smoke_test:

            self.checkpoint_dir = (
                self.checkpoint_dir / "smoke_test"
            )

            self.log_dir = (
                self.log_dir / "smoke_test"
            )

        self.manager = CheckpointManager(
            self.checkpoint_dir
        )

        self.run_config = Config.checkpoint_config()

        self.run_config["smoke_test"] = smoke_test

        self.run_config["learning_rate"] = Config.LEARNING_RATE

        self.run_config["weight_decay"] = Config.WEIGHT_DECAY

        self.run_config["gradient_clip"] = Config.GRADIENT_CLIP

        self.setup_datasets()

        self.setup_model()

        self.restore_checkpoint()

        self.writer = SummaryWriter(
            log_dir=str(self.log_dir),
            purge_step=self.global_step + 1
        )

        signal.signal(
            signal.SIGINT,
            self.request_stop
        )

    def request_stop(self, signum, frame):

        if self.stop_requested:
            raise KeyboardInterrupt

        self.stop_requested = True

        print(
            "\nSafe stop requested. "
            "Finishing the current operation..."
        )

    def setup_datasets(self):

        print("\n===== LOADING DATASETS =====")

        train_dataset = SpeechDataset(
            root=Config.DATA_DIR,
            subsets=Config.TRAIN_SUBSETS
        )

        validation_dataset = SpeechDataset(
            root=Config.DATA_DIR,
            subsets=Config.VALIDATION_SUBSETS
        )

        if len(train_dataset) != 132553:
            raise RuntimeError("Unexpected training dataset size")

        if len(validation_dataset) != 2703:
            raise RuntimeError("Unexpected validation dataset size")

        if self.smoke_test:

            rng = random.Random(Config.SEED)

            train_dataset = Subset(
                train_dataset,
                rng.sample(range(len(train_dataset)), 64)
            )

            validation_dataset = Subset(
                validation_dataset,
                list(range(32))
            )

        self.train_dataset = train_dataset

        self.validation_dataset = validation_dataset

        self.validation_loader = DataLoader(
            self.validation_dataset,
            batch_size=Config.VALIDATION_BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY,
            collate_fn=collate_batch,
            generator=torch.Generator().manual_seed(
                Config.SEED
            )
        )

    def setup_model(self):

        print("\n===== INITIALISING MODEL =====")

        self.model = SoronexaSTT(
            **Config.model_config()
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=Config.LEARNING_RATE,
            weight_decay=Config.WEIGHT_DECAY
        )

        self.criterion = nn.CTCLoss(
            blank=self.tokenizer.blank_id,
            reduction="mean",
            zero_infinity=False
        )

        self.scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=Config.LR_FACTOR,
                patience=Config.LR_PATIENCE,
                min_lr=Config.MIN_LEARNING_RATE
            )
        )

        print(
            "Trainable parameters:",
            f"{self.model.count_parameters():,}"
        )

    def restore_checkpoint(self):

        latest = self.checkpoint_dir / "latest.pt"

        if not latest.exists():

            print("\nStarting fresh training")

            return

        if not Config.AUTO_RESUME:

            raise RuntimeError(
                "Existing checkpoint found. "
                "Enable AUTO_RESUME or choose another directory."
            )

        print("\n===== RESTORING TRAINING =====")

        state = self.manager.load(
            filename="latest.pt",
            model=self.model,
            optimizer=self.optimizer,
            config=self.run_config,
            vocabulary=self.tokenizer.vocab,
            scheduler=self.scheduler
        )

        self.epoch = state["epoch"]

        self.next_batch = state["next_batch"]

        self.global_step = state["global_step"]

        self.best_wer = state["best_wer"]

        extra = state["extra_state"]

        self.epochs_without_improvement = extra.get(
            "epochs_without_improvement", 0
        )

        self.epoch_loss_sum = extra.get(
            "epoch_loss_sum", 0.0
        )

        self.epoch_recordings = extra.get(
            "epoch_recordings", 0
        )

        print("Resume epoch index:", self.epoch)

        print("Resume batch index:", self.next_batch)

        print("Completed updates:", self.global_step)

    def save_checkpoint(self, filename):

        return self.manager.save(
            filename=filename,
            model=self.model,
            optimizer=self.optimizer,
            epoch=self.epoch,
            next_batch=self.next_batch,
            global_step=self.global_step,
            best_wer=self.best_wer,
            config=self.run_config,
            vocabulary=self.tokenizer.vocab,
            scheduler=self.scheduler,
            extra_state={
                "epochs_without_improvement":
                    self.epochs_without_improvement,

                "epoch_loss_sum":
                    self.epoch_loss_sum,

                "epoch_recordings":
                    self.epoch_recordings
            }
        )

    def create_train_loader(self):

        sampler = ResumableBatchSampler(
            dataset_size=len(self.train_dataset),
            batch_size=Config.BATCH_SIZE,
            seed=Config.SEED,
            epoch=self.epoch,
            start_batch=self.next_batch
        )

        loader = DataLoader(
            self.train_dataset,
            batch_sampler=sampler,
            num_workers=Config.NUM_WORKERS,
            pin_memory=Config.PIN_MEMORY,
            collate_fn=collate_batch,
            generator=torch.Generator().manual_seed(
                Config.SEED + self.epoch
            )
        )

        return loader, sampler.total_batches

    def train_step(self, batch):

        features = batch["features"].to(
            self.device,
            non_blocking=True
        )

        targets = batch["targets"].to(
            self.device,
            non_blocking=True
        )

        input_lengths = batch["input_lengths"]

        target_lengths = batch["target_lengths"]

        self.optimizer.zero_grad(set_to_none=True)

        outputs, output_lengths = self.model(
            features,
            input_lengths
        )

        log_probs = outputs.transpose(
            0, 1
        ).contiguous()

        loss = self.criterion(
            log_probs,
            targets,
            output_lengths,
            target_lengths
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                f"Invalid loss at step {self.global_step}. "
                f"Recording IDs: {batch['ids']}"
            )

        loss.backward()

        gradient_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=Config.GRADIENT_CLIP,
            error_if_nonfinite=True
        )

        self.optimizer.step()

        return loss.item(), gradient_norm.item()

    def train_epoch(self, stop_after=None):

        self.model.train()

        loader, total_batches = (
            self.create_train_loader()
        )

        torch.cuda.reset_peak_memory_stats()

        progress = tqdm(
            loader,
            total=total_batches,
            initial=self.next_batch,
            desc=f"Epoch {self.epoch + 1}",
            unit="batch"
        )

        for batch in progress:

            loss, gradient_norm = self.train_step(batch)

            batch_size = len(batch["ids"])

            self.global_step += 1

            self.next_batch += 1

            self.epoch_loss_sum += loss * batch_size

            self.epoch_recordings += batch_size

            average_loss = (
                self.epoch_loss_sum
                / self.epoch_recordings
            )

            learning_rate = (
                self.optimizer.param_groups[0]["lr"]
            )

            if (
                self.global_step % Config.LOG_INTERVAL == 0
                or self.smoke_test
                or self.next_batch == 1
            ):

                memory = (
                    torch.cuda.memory_allocated()
                    / 1024**2
                )

                progress.set_postfix(
                    loss=f"{loss:.4f}",
                    avg=f"{average_loss:.4f}",
                    lr=f"{learning_rate:.6f}",
                    gpu=f"{memory:.0f}MiB"
                )

                self.writer.add_scalar(
                    "Training/Loss",
                    loss,
                    self.global_step
                )

                self.writer.add_scalar(
                    "Training/Average_Loss",
                    average_loss,
                    self.global_step
                )

                self.writer.add_scalar(
                    "Training/Gradient_Norm",
                    gradient_norm,
                    self.global_step
                )

                self.writer.add_scalar(
                    "Training/Learning_Rate",
                    learning_rate,
                    self.global_step
                )

                self.writer.add_scalar(
                    "GPU/Allocated_MiB",
                    memory,
                    self.global_step
                )

            if (
                stop_after is not None
                and self.global_step >= stop_after
            ):

                self.stop_requested = True

            if self.stop_requested:

                progress.close()

                self.save_checkpoint("latest.pt")

                self.writer.flush()

                print("\nTraining paused safely")

                return False

            if (
                self.global_step
                % Config.CHECKPOINT_INTERVAL == 0
            ):

                self.save_checkpoint("latest.pt")

                self.writer.flush()

        return True

    def validate_epoch(self):

        print("\n===== VALIDATION =====")

        results = validate(
            model=self.model,
            loader=self.validation_loader,
            criterion=self.criterion,
            tokenizer=self.tokenizer,
            device=self.device
        )

        print(
            "Validation loss:",
            round(results["loss"], 6)
        )

        print(f"WER: {results['wer']:.2%}")

        print(f"CER: {results['cer']:.2%}")

        print(
            "Exact matches:",
            results["exact_matches"],
            "/",
            results["total"]
        )

        for reference, prediction in results["examples"][:3]:

            print("\nActual:   ", reference)

            print("Predicted:", prediction)

        self.writer.add_scalar(
            "Validation/Loss",
            results["loss"],
            self.global_step
        )

        self.writer.add_scalar(
            "Validation/WER",
            results["wer"],
            self.global_step
        )

        self.writer.add_scalar(
            "Validation/CER",
            results["cer"],
            self.global_step
        )

        self.writer.add_scalar(
            "Validation/Sentence_Accuracy",
            results["sentence_accuracy"],
            self.global_step
        )

        self.writer.flush()

        return results

    def cleanup_checkpoints(self):

        files = sorted(
            self.checkpoint_dir.glob("epoch_*.pt")
        )

        keep = Config.KEEP_LAST_EPOCHS

        if keep > 0:

            for path in files[:-keep]:

                path.unlink()

                print("Removed old checkpoint:", path.name)

    def train(self, stop_after=None):

        max_epochs = (
            1 if self.smoke_test
            else Config.MAX_EPOCHS
        )

        print("\n" + "=" * 65)

        print("SORONEXA STT V3 TRAINING")

        print("=" * 65)

        print("GPU:", torch.cuda.get_device_name(0))

        print("Training recordings:", len(self.train_dataset))

        print("Validation recordings:", len(self.validation_dataset))

        print("Batch size:", Config.BATCH_SIZE)

        print("Maximum epochs:", max_epochs)

        print("Checkpoint directory:", self.checkpoint_dir)

        print("Smoke test:", self.smoke_test)

        try:

            while self.epoch < max_epochs:

                if (
                    self.epochs_without_improvement
                    >= Config.EARLY_STOPPING_PATIENCE
                ):

                    print("Early stopping reached")

                    break

                start = time.perf_counter()

                completed = self.train_epoch(stop_after)

                if not completed:

                    return

                print("\n===== PRE-VALIDATION CHECKPOINT =====")

                self.save_checkpoint("latest.pt")
                
                print("Training progress secured")
                
                # Release unused gradient storage
                self.optimizer.zero_grad(set_to_none=True)
                
                # Release unused cached GPU allocations
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                
                free, total = torch.cuda.mem_get_info()
                
                print(
                    "Free GPU memory before validation:",
                    round(free / 1024**3, 2),
                    "GiB"
                )
                
                results = self.validate_epoch()

                self.scheduler.step(results["loss"])

                improved = results["wer"] < self.best_wer

                if improved:

                    self.best_wer = results["wer"]

                    self.epochs_without_improvement = 0

                    print("\nNew best validation WER")

                else:

                    self.epochs_without_improvement += 1

                average_loss = (
                    self.epoch_loss_sum
                    / self.epoch_recordings
                )

                self.epoch += 1

                self.next_batch = 0

                self.epoch_loss_sum = 0.0

                self.epoch_recordings = 0

                if improved and Config.SAVE_BEST_MODEL:

                    self.save_checkpoint("best.pt")

                self.save_checkpoint(
                    f"epoch_{self.epoch:03d}.pt"
                )

                self.save_checkpoint("latest.pt")

                self.cleanup_checkpoints()

                elapsed = time.perf_counter() - start

                print("\n===== EPOCH SUMMARY =====")

                print("Completed epoch:", self.epoch)

                print("Global step:", self.global_step)

                print(f"Training loss: {average_loss:.6f}")

                print(f"Best WER: {self.best_wer:.2%}")

                print(
                    "Learning rate:",
                    self.optimizer.param_groups[0]["lr"]
                )

                print(
                    "Epochs without improvement:",
                    self.epochs_without_improvement
                )

                print(
                    "Elapsed this session:",
                    round(elapsed / 60, 2),
                    "minutes"
                )

                print(
                    "Peak GPU allocation:",
                    round(
                        torch.cuda.max_memory_allocated()
                        / 1024**2,
                        2
                    ),
                    "MiB"
                )

                if self.stop_requested:

                    print("Training paused safely")

                    return

            print("\nTRAINING COMPLETED")

        finally:

            self.writer.flush()

            self.writer.close()