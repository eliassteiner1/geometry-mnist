

import torch


from dataclasses import dataclass
from typing import Literal


@dataclass
class StepEvent: # (just diagnostics)
    """ what mixstep / simstep hand to their optional callback after every update and every resample """

    phase: Literal["mix:update", "mix:resample", "sim:update", "sim:resample"] # where in the loop
    iteration: int # which iteration of this mixstep/simstep
    idx: torch.Tensor # which batch members these points belong to (sim only works on the unconverged ones)
    pts_before: torch.Tensor # state before this operation
    pts_after: torch.Tensor # state after it

    # extra info sim already computed (None in mix)
    min_strandsep: torch.Tensor | None = None
    min_cos_phi: torch.Tensor | None = None
    dt_eff: torch.Tensor | None = None