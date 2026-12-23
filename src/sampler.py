import torch

from torch.utils.data import Sampler


class ResumableBatchSampler(Sampler):

    def __init__(
        self,
        dataset_size,
        batch_size,
        seed=42,
        epoch=0,
        start_batch=0
    ):

        if dataset_size <= 0:
            raise ValueError("Dataset must not be empty")

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        self.dataset_size = dataset_size

        self.batch_size = batch_size

        self.seed = seed

        self.epoch = epoch

        self.total_batches = (
            dataset_size + batch_size - 1
        ) // batch_size

        if not 0 <= start_batch <= self.total_batches:

            raise ValueError(
                "Invalid starting batch"
            )

        self.start_batch = start_batch

    def __iter__(self):

        generator = torch.Generator()

        generator.manual_seed(
            self.seed + self.epoch
        )

        indices = torch.randperm(
            self.dataset_size,
            generator=generator
        ).tolist()

        for batch_index in range(
            self.start_batch,
            self.total_batches
        ):

            start = batch_index * self.batch_size

            end = start + self.batch_size

            yield indices[start:end]

    def __len__(self):

        return self.total_batches - self.start_batch