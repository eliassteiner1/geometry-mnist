""" callbacks for mixstep / simstep: they receive a StepEvent after every update and every resample """

from dataclasses import dataclass, field

import numpy as np
import torch

from geometry_mnist.knotscramble.events import StepEvent
from geometry_mnist.diagnostics.quality import min_strandsep
from geometry_mnist.diagnostics.writhe import WritheJumpLocation, locate_writhe_jump, writhe_batched


# ===== iteration counter ======================================================

class IterationCounter:
    """ simstep callback that counts how many sim iterations ran """

    def __init__(self) -> None:
        self.n_iterations = 0

    def __call__(self, event: StepEvent) -> None:
        """ remembers the highest sim iteration seen so far """

        if event.phase == "sim:update":
            self.n_iterations = max(self.n_iterations, event.iteration + 1)


# ===== snapshots (showcase) ===================================================

class SnapshotRecorder:
    """ mixstep / simstep callback that keeps a copy of chain 0 after every resample, with a label of where it came from """

    def __init__(self) -> None:
        self.snapshots: list[np.ndarray] = [] # each [n, 3]
        self.labels: list[str] = []
        self.n_mixsteps = 0 # counted from the events: a new mix/sim block starts when the iteration counter is back at 0
        self.n_simsteps = 0

    def add(self, pts: torch.Tensor, label: str) -> None:
        """ stores one state of a single chain [n, 3] (e.g. the start) """

        self.snapshots.append(pts.detach().cpu().numpy().copy())
        self.labels.append(label)

    def __call__(self, event: StepEvent) -> None:
        """ stores chain 0 after every resample, i.e. once per loop iteration """

        if not event.phase.endswith("resample"):
            return
        is_mix = event.phase.startswith("mix")
        if event.iteration == 0:
            if is_mix: self.n_mixsteps += 1
            else: self.n_simsteps += 1
        block = f"mix {self.n_mixsteps}" if is_mix else f"sim {self.n_simsteps}"
        self.add(event.pts_after[0], f"{block} · it {event.iteration}")


# ===== sim traces (convergence / jitter) ======================================

class SimTraceRecorder:
    """ simstep callback storing the pre-step min strand separation, max angle and dt of every iteration and chain """

    def __init__(self, batch_size: int, d0: float) -> None:
        self.batch_size = batch_size
        self.d0 = d0
        self.records = [] # one (iteration, chain indices, minsep, min cos phi, dt) tuple per iteration

    def __call__(self, event: StepEvent) -> None:
        """ stores the values simstep already computed for its stop check """

        if event.phase == "sim:update":
            self.records.append((event.iteration, event.idx.cpu().numpy(), event.min_strandsep.cpu().numpy(),
                                 event.min_cos_phi.cpu().numpy(), event.dt_eff.cpu().numpy()))

    def to_arrays(self) -> dict[str, np.ndarray]:
        """ returns minsep (in d0), max angle (deg) and dt as [iterations, b]; nan where a chain had already converged """

        # simstep only keeps iterating the unconverged chains, so each iteration covers a different subset of the batch
        shape = (len(self.records), self.batch_size)
        minsep, angle, dt = np.full(shape, np.nan), np.full(shape, np.nan), np.full(shape, np.nan)
        for iteration, chains, minsep_it, min_cos_phi_it, dt_it in self.records:
            minsep[iteration, chains] = minsep_it / self.d0
            angle[iteration, chains] = np.degrees(np.arccos(np.clip(min_cos_phi_it, -1, 1)))
            dt[iteration, chains] = dt_it
        return dict(minsep=minsep, angle=angle, dt=dt)


# ===== writhe tracker (crossing detection) ====================================

@dataclass
class WritheJump:
    """ one logged writhe jump: when, where and how close the strands were just before """

    step: int # compound mix+sim step, as set on the tracker from outside
    phase: str
    iteration: int
    chain: int # index in the full batch
    dwr: float
    minsep_before: float
    location: WritheJumpLocation


@dataclass
class WritheTracker:
    """ callback for mixstep / simstep: measures the writhe change of every update and resample and logs jumps """

    far_pairs_mask: torch.Tensor
    track_mix: bool = False # mix is a smooth flow and the most expensive part to track
    jump_threshold: float = 1.0 # a strand passage changes writhe by 2, smooth deformation per event stays far below 1
    step: int = 0 # set from outside, so logged jumps know which compound step they belong to
    jumps: list[WritheJump] = field(default_factory=list)
    _abs_dwr_chunks: dict[str, list[np.ndarray]] = field(default_factory=dict) # phase -> one |dWr| array [b_active] per event

    def __call__(self, event: StepEvent) -> None:
        """ measures the writhe change of one event and logs every chain whose change exceeds the threshold """

        if event.phase.startswith("mix") and not self.track_mix:
            return

        # before and after are both computed per event (instead of reusing the last "after"),
        # so the tracker doesn't rely on the order of events
        dwr = (writhe_batched(event.pts_after) - writhe_batched(event.pts_before)).cpu()
        self._abs_dwr_chunks.setdefault(event.phase, []).append(dwr.abs().numpy())

        for k in (dwr.abs() > self.jump_threshold).nonzero().flatten().tolist():
            self.jumps.append(WritheJump(
                step=self.step, phase=event.phase, iteration=event.iteration, chain=int(event.idx[k]), dwr=dwr[k].item(),
                minsep_before=min_strandsep(event.pts_before[k:k+1], self.far_pairs_mask).item(),
                location=locate_writhe_jump(event.pts_before[k], event.pts_after[k]),
            ))

    def abs_dwr_by_phase(self) -> dict[str, np.ndarray]:
        """ all measured |dWr| values per phase, one entry per event and chain """

        return {phase: np.concatenate(chunks) for phase, chunks in self._abs_dwr_chunks.items()}
