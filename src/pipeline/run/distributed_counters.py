"""Per-rank counters that make the distributed scientific contract checkable rather than asserted.

The prose "every rank sees the cohort exactly once" is ambiguous across layers, and the ambiguity is
where a leak would hide. Three different things can each be true or false independently:

* how many forwards each rank performs for the DIAGNOSTIC loss;
* how many forwards each rank performs whose output actually FEEDS THE SCIENTIFIC REDUCER;
* how many subject identities each rank produced locally versus received over the wire.

A design can be correct on the first and wrong on the second: if every rank's replicated predictions
were gathered into the reducer, a 7-subject cohort at ``world_size=2`` would reduce over 14 values,
each subject counted twice, and the metric would look perfectly reasonable.

So the contract is counted, per rank, and asserted.

The contract these counters exist to prove
------------------------------------------
::

    diagnostic_forwards            {rank0: N, rank1: N, ...}   replicated, ON PURPOSE
    scientific_forwards            {rank0: N, rank1: 0, ...}   ONE global producer
    scientific_ids_produced_local  {rank0: N, rank1: 0, ...}   produced once, globally
    scientific_ids_received_bcast  {rank0: 0, rank1: N, ...}   every other rank receives them
    reducer_inputs                 N unique, on rank 0 only
    checkpoint_writes              1 globally

**Nothing is gathered on the scientific path. Everything is broadcast.** That asymmetry is the
design: a gather is what would let replicated predictions reach the reducer, and a broadcast cannot,
because it only ever moves rank 0's already-reduced result outward.

The diagnostic forwards stay replicated deliberately. A strided split would give the ranks unequal
iteration counts, and a forward through the DDP wrapper still runs buffer-broadcast collectives, so
unequal counts can hang instead of failing. Replication keeps the collectives balanced; exactly-once
is delivered by the single scientific producer, not by the loader.
"""

from __future__ import annotations

from dataclasses import dataclass, field

#: Where the counters live on the trainer, so any callback can find the same instance.
COUNTERS_ATTR = "_fomo26_distributed_counters"


@dataclass
class DistributedScientificCounters:
    """One rank's own tally. Never merged locally -- the test compares the ranks' separate records."""

    global_rank: int = 0
    world_size: int = 1
    diagnostic_forwards: int = 0
    scientific_forwards: int = 0
    scientific_ids_produced_local: int = 0
    scientific_ids_received_broadcast: int = 0
    reducer_inputs: int = 0
    checkpoint_writes: int = 0
    gathers_on_scientific_path: int = 0
    broadcasts_on_scientific_path: int = 0
    #: The subject identities this rank's reducer actually consumed, in order.
    reducer_subject_ids: list = field(default_factory=list)

    def reset_per_validation(self) -> None:
        """Zero the per-validation tallies at the start of each validation.

        Without this the counters accumulate across epochs, and a two-epoch run over a 7-subject
        cohort reports 14 diagnostic forwards -- which reads exactly like the duplication bug these
        counters exist to detect. ``checkpoint_writes`` is deliberately NOT reset: it counts
        publications over the whole fit, and "exactly one per selection" is a run-level property.
        """
        self.diagnostic_forwards = 0
        self.scientific_forwards = 0
        self.scientific_ids_produced_local = 0
        self.scientific_ids_received_broadcast = 0
        self.reducer_inputs = 0
        self.gathers_on_scientific_path = 0
        self.broadcasts_on_scientific_path = 0
        self.reducer_subject_ids = []

    def as_dict(self) -> dict:
        return {
            "global_rank": self.global_rank,
            "world_size": self.world_size,
            "diagnostic_forwards": self.diagnostic_forwards,
            "scientific_forwards": self.scientific_forwards,
            "scientific_ids_produced_local": self.scientific_ids_produced_local,
            "scientific_ids_received_broadcast": self.scientific_ids_received_broadcast,
            "reducer_inputs": self.reducer_inputs,
            "checkpoint_writes": self.checkpoint_writes,
            "gathers_on_scientific_path": self.gathers_on_scientific_path,
            "broadcasts_on_scientific_path": self.broadcasts_on_scientific_path,
            "reducer_subject_ids": list(self.reducer_subject_ids),
        }


def counters_for(trainer) -> DistributedScientificCounters:
    """The trainer's counters, created on first use and bound to this rank."""
    existing = getattr(trainer, COUNTERS_ATTR, None)
    if existing is None:
        existing = DistributedScientificCounters(
            global_rank=int(getattr(trainer, "global_rank", 0)),
            world_size=int(getattr(trainer, "world_size", 1)),
        )
        setattr(trainer, COUNTERS_ATTR, existing)
    return existing
