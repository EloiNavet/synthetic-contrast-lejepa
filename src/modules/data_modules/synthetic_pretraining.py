"""Deterministic CPU view batches with the same per-rank slicing as global batches."""

import torch
from functools import partial
from lightning import LightningDataModule
from modules.synthetic.dataset import (
    DistinctSubjectBatchSampler,
    FixedBankBatchSampler,
    SyntheticViewsDataset,
    collate_views,
    worker_init,
)
from torch.utils.data import DataLoader, Sampler


class RankBatchSampler(Sampler):
    def __init__(self, sampler, rank: int, world_size: int):
        self.batches = sampler
        self.rank, self.world_size = rank, world_size
        self.sampler = getattr(sampler, "sampler", sampler)

    def __len__(self):
        return len(self.batches)

    def __iter__(self):
        for keys in self.batches:
            if len(keys) % self.world_size:
                raise ValueError("the global batch must divide evenly across ranks")
            local = len(keys) // self.world_size
            yield keys[self.rank * local : (self.rank + 1) * local]


class SyntheticContrastDataModule(LightningDataModule):
    def __init__(self, *, dataset_kwargs, train_subjects, val_subjects, training, validation_seed):
        super().__init__()
        self.dataset_kwargs = dataset_kwargs
        self.train_subjects, self.val_subjects = train_subjects, val_subjects
        self.training = training
        self.batch_size = training["batch_size"]
        self.validation_seed = validation_seed
        self.view_dtype = getattr(torch, training["view_dtype"])

    def _loader(self, subjects, sampler):
        trainer = self.trainer
        rank, world = (0, 1) if trainer is None else (trainer.global_rank, trainer.world_size)
        workers = self.training["num_workers"]
        return DataLoader(
            SyntheticViewsDataset(subjects=subjects, view_dtype=self.view_dtype, **self.dataset_kwargs),
            batch_sampler=RankBatchSampler(sampler, rank, world),
            collate_fn=partial(collate_views, view_dtype=self.view_dtype),
            num_workers=workers,
            worker_init_fn=worker_init,
            prefetch_factor=self.training["prefetch_factor"] if workers else None,
            persistent_workers=workers > 0,
            pin_memory=True,
        )

    def train_dataloader(self):
        training = self.training
        sampler = DistinctSubjectBatchSampler(
            len(self.train_subjects), training["batch_size"], training["steps"], training["seed"]
        )
        if self.trainer is not None:
            sampler.set_epoch(self.trainer.current_epoch)
            sampler.start_step = self.trainer.global_step - self.trainer.current_epoch * training["steps"]
        return self._loader(self.train_subjects, sampler)

    def val_dataloader(self):
        sampler = FixedBankBatchSampler(
            len(self.val_subjects),
            self.training["val_batch_size"],
            self.training["bank_draws_per_subject"],
            self.validation_seed,
        )
        return self._loader(self.val_subjects, sampler)

    def on_after_batch_transfer(self, batch, dataloader_idx):
        for key in ("global_views", "local_views", "image"):
            batch[key] = batch[key].float()
        return batch
