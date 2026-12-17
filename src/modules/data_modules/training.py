import lightning as pl
import logging
import torch.distributed as dist
from functional.collate import collate_return
from lightning.fabric.utilities.distributed import DistributedSamplerWrapper
from modules.datasets.TrainDataset import (
    ClsRegDataset,
    ClsRegTestDataset,
    SegDataset,
    SegTestDataset,
    SingleSubjectPredictDataset,
)
from torch.utils.data import DataLoader, RandomSampler
from torchvision.transforms import Compose
from typing import Literal, Optional

#: How a validation loader draws its subjects.
#:
#: ``legacy_replacement`` is the historical behaviour and stays the default so no existing run
#: changes: ``RandomSampler(replacement=True, num_samples=999999)`` combined with a truncated
#: ``limit_val_batches`` means a validation epoch is a small random multiset of the cohort -- some
#: subjects seen twice, others not at all, and a different draw every epoch.
#:
#: ``deterministic`` walks the validation dataset once, in dataset order, with no replacement and no
#: tail dropped. Under DDP every rank walks the SAME full cohort rather than a strided share: a
#: strided share gives the ranks unequal iteration counts, and a forward through the DDP wrapper
#: still runs buffer-broadcast collectives, so unequal counts can deadlock. Replicating the cohort
#: keeps the collectives balanced. The replicated pass is the *diagnostic* loss only; the
#: exactly-once scientific metric is produced separately, on global rank zero against the unwrapped
#: module (see ``pipeline.run.full_volume_validation``).
VAL_SAMPLING_MODES = ("legacy_replacement", "deterministic")


def _check_val_sampling(val_sampling: str) -> str:
    if val_sampling not in VAL_SAMPLING_MODES:
        raise ValueError(f"val_sampling must be one of {list(VAL_SAMPLING_MODES)}, got {val_sampling!r}.")
    return val_sampling


class SegDataModule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        num_workers: int,
        train_split: list,
        val_split: list,
        test_samples: list = [],
        predict_samples: Optional[list] = [],
        predict_transforms: Optional[Compose] = None,
        train_transforms: Optional[Compose] = None,
        test_transforms: Optional[Compose] = None,
        val_transforms: Optional[Compose] = None,
        val_sampling: str = "legacy_replacement",
    ):
        super().__init__()
        self.batch_size = batch_size
        self.train_transforms = train_transforms
        self.test_transforms = test_transforms
        self.val_transforms = val_transforms
        self.num_workers = num_workers
        self.train_split = train_split
        self.test_samples = test_samples
        self.val_split = val_split
        self.predict_samples = predict_samples
        self.predict_transforms = predict_transforms
        self.val_sampling = _check_val_sampling(val_sampling)

        logging.info(f"Using {self.num_workers} workers")

    def setup(self, stage: Literal["fit", "test", "predict"]):
        if stage == "fit":
            self.setup_fit()
        elif stage == "test":
            self.setup_test()
        elif stage == "predict":
            self.setup_predict()

    def setup_fit(self):
        self.train_dataset = SegDataset(
            self.train_split,
            transforms=self.train_transforms,
        )

        self.val_dataset = SegDataset(
            self.val_split,
            transforms=self.val_transforms,
        )

    def setup_test(self):
        self.test_dataset = SegTestDataset(
            self.test_samples,
            transforms=self.test_transforms,
        )

    def setup_predict(self):
        self.predict_dataset = SingleSubjectPredictDataset(
            self.predict_samples,
            transforms=self.predict_transforms,
        )

    def train_dataloader(self):
        sampler = RandomSampler(self.train_dataset, num_samples=999999, replacement=True)
        if dist.is_initialized():
            sampler = DistributedSamplerWrapper(sampler)

        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            drop_last=True,
            sampler=sampler,
        )

    def val_dataloader(self):
        if self.val_sampling == "deterministic":
            # No sampler, no shuffle, no dropped tail: dataset order, every subject once.
            # ``drop_last=True`` is deliberately NOT carried over -- it silently deletes the final
            # partial batch, which for a 14-subject cohort at batch_size 2 is a whole subject.
            return DataLoader(
                self.val_dataset,
                num_workers=self.num_workers,
                batch_size=self.batch_size,
                pin_memory=False,
                shuffle=False,
                persistent_workers=self.num_workers > 0,
                drop_last=False,
                sampler=None,
            )

        sampler = RandomSampler(self.val_dataset, num_samples=999999, replacement=True)
        if dist.is_initialized():
            sampler = DistributedSamplerWrapper(sampler)

        return DataLoader(
            self.val_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            shuffle=False,
            persistent_workers=self.num_workers > 0,
            drop_last=True,
            sampler=sampler,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            num_workers=self.num_workers,
            batch_size=1,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_return,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            num_workers=self.num_workers,
            batch_size=1,
            collate_fn=collate_return,
        )


class ClsRegDataModule(pl.LightningDataModule):
    def __init__(
        self,
        batch_size: int,
        num_workers: int,
        train_split: list,
        val_split: list,
        train_transforms: Optional[Compose] = None,
        val_transforms: Optional[Compose] = None,
        test_transforms: Optional[Compose] = None,
        predict_transforms: Optional[Compose] = None,
        test_samples: Optional[list] = [],
        predict_samples: Optional[list] = [],
        use_random_datasampler: Optional[bool] = True,
        val_sampling: str = "legacy_replacement",
    ):
        super().__init__()
        self.batch_size = batch_size
        self.train_transforms = train_transforms
        self.val_transforms = val_transforms
        self.test_transforms = test_transforms
        self.num_workers = num_workers
        self.train_split = train_split
        self.val_split = val_split
        self.test_samples = test_samples
        self.use_random_datasampler = use_random_datasampler
        self.val_sampling = _check_val_sampling(val_sampling)
        self.predict_samples = predict_samples
        self.predict_transforms = predict_transforms
        logging.info(f"Using {self.num_workers} workers")

    def setup(self, stage: Literal["fit", "test", "predict"]):
        if stage == "fit":
            self.setup_fit()
        elif stage == "test":
            self.setup_test()
        elif stage == "predict":
            self.setup_predict()

    def setup_fit(self):
        self.train_dataset = ClsRegDataset(
            self.train_split,
            transforms=self.train_transforms,
        )

        self.val_dataset = ClsRegDataset(
            self.val_split,
            transforms=self.val_transforms,
        )

    def setup_test(self):
        self.test_dataset = ClsRegTestDataset(
            self.test_samples,
            transforms=self.test_transforms,
        )

    def setup_predict(self):
        self.predict_dataset = SingleSubjectPredictDataset(
            self.predict_samples,
            transforms=self.predict_transforms,
        )

    def train_dataloader(self):
        sampler = None
        if self.use_random_datasampler:
            sampler = RandomSampler(self.train_dataset, num_samples=999999, replacement=True)
            sampler = DistributedSamplerWrapper(sampler) if dist.is_initialized() else sampler

        return DataLoader(
            self.train_dataset,
            num_workers=self.num_workers,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            drop_last=True,
            shuffle=sampler is None,
            sampler=sampler,
        )

    def val_dataloader(self):
        sampler = None
        # ``deterministic`` overrides the training-sampler switch: the two decisions are separate,
        # and a scientific validation cohort must not inherit the training draw.
        if self.use_random_datasampler and self.val_sampling != "deterministic":
            sampler = RandomSampler(self.val_dataset, num_samples=999999, replacement=True)
            sampler = DistributedSamplerWrapper(sampler) if dist.is_initialized() else sampler

        return DataLoader(
            self.val_dataset,
            num_workers=self.num_workers // 2,
            batch_size=self.batch_size,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            drop_last=False,
            sampler=sampler,
            shuffle=False,
        )

    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            num_workers=1,
            batch_size=1,
            pin_memory=False,
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_return,
        )

    def predict_dataloader(self):
        return DataLoader(
            self.predict_dataset,
            num_workers=self.num_workers,
            batch_size=1,
            collate_fn=collate_return,
        )
