"""Deterministic batch keys and CPU view loading."""

import numpy as np
import torch
from modules.synthetic.anatomy import load_anatomy
from modules.synthetic.appearance import AppearanceStage
from modules.synthetic.targets import RegionCounter
from modules.synthetic.views import SubjectViewBuilder, derive_seed
from pathlib import Path
from torch.utils.data import Dataset, Sampler


class SyntheticViewsDataset(Dataset):
    def __init__(self, *, subjects, rows, directory: Path, spec, lut, generator=None, view_dtype=None):
        self.subjects = tuple(subjects)
        self.rows = rows
        self.directory = directory
        self.spec = spec
        self.lut = lut
        self.generator = generator
        self.view_dtype = view_dtype
        self._builder = None

    def __len__(self):
        return len(self.subjects)

    def __getitem__(self, key):
        index, seed = key
        if self._builder is None:
            self._builder = SubjectViewBuilder(
                self.spec, AppearanceStage(self.spec.appearance), RegionCounter(self.lut.label_ids), self.generator
            )
        subject = self.subjects[index]
        sample = self._builder.build(subject, seed, load_anatomy(self.rows[subject], self.directory))
        sample["subject_index"] = index
        if self.view_dtype is not None:
            for name in ("global_views", "local_views"):
                sample[name] = sample[name].to(self.view_dtype)
        return sample


class _EpochSetter:
    """Lightning calls ``set_epoch`` on ``dataloader.sampler`` and ``dataloader.batch_sampler.sampler``, never on the
    batch sampler itself: this attribute forwards the call."""

    def __init__(self, owner: "DistinctSubjectBatchSampler"):
        self._owner = owner

    def set_epoch(self, epoch: int) -> None:
        self._owner.set_epoch(epoch)


class DistinctSubjectBatchSampler(Sampler):
    """``steps`` batches per epoch, each of ``batch_size`` *distinct* subjects with fresh draw seeds.

    Subjects are taken from consecutive seeded permutations; a batch never repeats a subject. The
    sequence is a pure function of ``(base_seed, epoch)``; Lightning sets the epoch through ``.sampler``.
    """

    def __init__(self, n_subjects: int, batch_size: int, steps: int, base_seed: int):
        if not 1 <= batch_size <= n_subjects:
            raise ValueError(f"batch_size must be in [1, {n_subjects}] distinct subjects, got {batch_size}")
        self.n_subjects, self.batch_size, self.steps, self.base_seed = n_subjects, batch_size, steps, int(base_seed)
        self.epoch = 0
        #: batches of the current epoch already consumed (a resumed run): they are drawn again, not yielded, so step
        #: ``k`` of an epoch receives the same keys whether or not the run was interrupted before it
        self.start_step = 0
        self.sampler = _EpochSetter(self)

    def set_epoch(self, epoch: int) -> None:
        if int(epoch) != self.epoch:
            self.start_step = 0  # a skip applies to the resumed epoch only
        self.epoch = int(epoch)

    def __len__(self) -> int:
        # The epoch's nominal length: a resumed loop counts the steps it already consumed (restored progress).
        return self.steps

    def __iter__(self):
        if not 0 <= self.start_step <= self.steps:
            raise ValueError(f"start_step {self.start_step} outside the epoch's {self.steps} steps")
        rng = np.random.default_rng(derive_seed("batches", self.base_seed, self.epoch))
        pool: list[int] = []
        for step in range(self.steps):
            batch: list[int] = []
            deferred: list[int] = []
            while len(batch) < self.batch_size:
                if not pool:
                    pool = rng.permutation(self.n_subjects).tolist()
                candidate = pool.pop()
                if candidate in batch:
                    deferred.append(candidate)  # served first in the next batch
                else:
                    batch.append(candidate)
            pool.extend(reversed(deferred))
            keys = [(index, int(rng.integers(0, 2**31 - 1))) for index in batch]
            if step >= self.start_step:
                yield keys


class FixedBankBatchSampler(Sampler):
    """A fixed bank: ``draws_per_subject`` draws of every subject, seeds derived from ``bank_seed``."""

    def __init__(self, n_subjects: int, batch_size: int, draws_per_subject: int, bank_seed: int):
        keys = [(i, derive_seed("bank", bank_seed, i, d)) for d in range(draws_per_subject) for i in range(n_subjects)]
        self.batches = [keys[i : i + batch_size] for i in range(0, len(keys), batch_size)]

    def __len__(self) -> int:
        return len(self.batches)

    def __iter__(self):
        yield from (list(batch) for batch in self.batches)


def collate_views(items: list[dict], view_dtype: torch.dtype | None = None) -> dict:
    """Stack items; ``view_dtype`` (e.g. float16) casts the views only, for a lighter transfer from the workers."""
    batch = {
        key: torch.stack([item[key] for item in items])
        for key in ("global_views", "local_views", "targets", "counts", "mask_voxels")
    }
    if view_dtype is not None:
        batch["global_views"] = batch["global_views"].to(view_dtype)
        batch["local_views"] = batch["local_views"].to(view_dtype)
    batch["subject_index"] = torch.tensor([item["subject_index"] for item in items])
    # The parent LeJEPA hooks size their logging from ``image``: the first contrast's global view.
    batch["image"] = batch["global_views"][:, 0]
    return batch


def worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)
