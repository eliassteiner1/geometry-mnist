from dataclasses import dataclass
import numpy as np
from geometry_mnist.knotscramble.chain import arc_length_resample_batched, calc_total_ropelength_batched
from geometry_mnist.knotscramble.events import StepEvent
import torch
import itertools
from typing import Callable, Literal


class NoiseFieldBatched:

    DIM = 3
    STEP_SAFETY = {"euler": 0.01, "rk2": 0.30, "rk4": 0.80} # calculated to achieve rtol ~1e-3


    def __init__(
        self,
        batch_size: int,
        max_wavelength: float, # largest feature size; ~ knot diameter
        min_wavelength: float, # smallest feature size (link len); keep >= 2-3x tube diameter
        n_waves: int = 128, # number of modes that are summed
        dtype: torch.dtype = torch.float32,
        spectrum_exp: float = 1.0, # |amplitude| ~ |k|^-p ; 0 = crinkly, 1 = balanced, >1 = big smooth swirls
        time_variation: float = 1.0, # 1.0 = each mode changes on its own turnover time; 0 = frozen field
    ) -> None:
        """ creates a noisy but smooth (divergence free) vector field. constrained wavelength band to have guaranteed smoothness on the scale of the smallest feature. largest feature is set not to "waste any modes/waves on super large wavelength waves that basically have no change in the space of interest. 

        field is calculate as :v(x, t) = Σ a * sin(k@x + phi + omega*t)
        """

        if min_wavelength >= max_wavelength:
            raise ValueError(f"min wavelength must be smaller than max wavelength! (got {min_wavelength=}, {max_wavelength=})")

        b, w, d = batch_size, n_waves, self.DIM

        # ========== spatial frequency (vector) [k] ==========
        # "random direction for the wave in space" (this vector determines which changes in x change the scalar value of the sin -> change x in direction of k = dot product changes, change x perpendicular to direction of k = dot product stays constant)

        # random unit-direction-vectors
        wave_directions = torch.randn(size=(b, w, d), dtype=dtype)
        wave_directions = wave_directions / wave_directions.norm(dim=2, keepdim=True) # [b, w, d]

        # wave numbers according to desired feature size range. Using a log-uniform distribution to pull the wavenumbers from. This gives us an equal number of "modes" per scale, where scale is defined by "halving and doubling". so this kinda gives the same AMOUNT of modes for each "order of magnitude" (of feature scales)
        log_k_min = np.log(2 * np.pi / max_wavelength)
        log_k_max = np.log(2 * np.pi / min_wavelength)
        wave_numbers = torch.exp(log_k_min + (log_k_max - log_k_min)*torch.rand(size=(b, w), dtype=dtype)) # [b, w]
        wave_vectors = wave_directions * wave_numbers[:, :, None] # [b, w, d]

        self.wave_vectors = wave_vectors # [b, w, d]

        # ========== amplitude vectors [a] ==========
        # these are the actual (velocity) vectors that constitute the field. their direction is constant, they are only scaled by the result of the sine (spatial and temporal frequency)

        # random directions. here not normalizing is deliberate. the amplitude vector norms should also be random and this is the textbook definition for a random gaussian field (note > lengths of random vectors in 3D are chi-distributed)
        amplitude_vectors = torch.randn(size=(b, w, d), dtype=dtype) # [b, w, d]

        # remove the part that is parallel to k -> this apparently gives a divergence free vector field
        along_wave_scalar = torch.einsum("bwd, bwd -> bw", amplitude_vectors, wave_directions)
        amplitude_vectors -= along_wave_scalar[:, :, None] * wave_directions # a ⟂ k -> divergence-free

        # this scales the amplitude vector according to its corresponding frequency -> usually lower amplitude for higher frequency a = (1/wavenumber) is desired to balance the influence of high and low frequencies
        amplitude_vectors *= (wave_numbers ** -spectrum_exp)[:, :, None] # spectrum shaping

        # this makes field invariant to the number of modes chosen. as random vectors add up like a random walk: sqr(n)
        amplitude_vectors /= np.sqrt(n_waves)

        self.amplitude_vectors = amplitude_vectors # [b, w, d]

        # ========== time phases and frequencies ==========
        self.phases = (2 * np.pi) * torch.rand(size=(b, w), dtype=dtype) # [b, w]

        # while the phaseshifts are trivial, the temporal frequency omega is actually kinda important to tune: the turnover rate gives a measure for how much each combination of k and a roughly needs time to meaningfully influence a particle in the field. also, drawing omegas close to 0 only contributes to a static field, so try to avoid that with a split distribution.
        amplitude_norms = amplitude_vectors.norm(dim=2) # [b, w]
        turnover_rates = amplitude_norms * wave_numbers # |a|*|k|  [b, w]
        signs_distr = 2*torch.randint(0, 2, size=(b, w), dtype=dtype) -1 # either -1 or +1
        split_distr = signs_distr * (torch.rand(size=(b, w), dtype=dtype) + 0.5)
        time_frequencies = time_variation * turnover_rates * split_distr # [b, w]

        self.time_frequencies = time_frequencies # [b, w]

        # L (lipschitz bound) is kind of a measure for how fast things change in this field -> determines integrator step recommendation
        self.lipschitz_bound = turnover_rates.sum(dim=1)

    def to(self, device: str) -> NoiseFieldBatched:
        """ moves all tensors of noise field to device (analog to nn.module's to()) """

        self.wave_vectors = self.wave_vectors.to(device)
        self.amplitude_vectors = self.amplitude_vectors.to(device)
        self.phases = self.phases.to(device)
        self.time_frequencies = self.time_frequencies.to(device)

        return self

    def get_recommended_dt(self, integrator_method: Literal["rk4", "rk2", "euler"]) -> float:
        """ dt such that neither space (L) nor time (max |omega|) variation is under-resolved. """
        return self.STEP_SAFETY[integrator_method] / self.lipschitz_bound.max().item()

    def get_velocity(self, x: torch.Tensor, t: float) -> torch.Tensor:
        """ x: [batch, N_points, Dim], t: scalar -> returns the velocities at each point [batch, N_points, Dim] """
        # field is calculate as :v(x, t) = Σ a * sin(k@x + phi + omega*t)

        # this is basically batched dot product (where n_points N is also a "batch")
        kx = torch.einsum("bnd, bwd -> bnw", x, self.wave_vectors)
        kx_plus_phases = kx + self.phases[:, None, :] + t*self.time_frequencies[:, None, :] # [b, n, w]

        # this is also kinda batched over N, and it multiplies each scalar result from sin() with the corresponding amplitude vectos (and then sums up all the amplitude vectors!)
        velocities = torch.einsum("bnw, bwd -> bnd ", torch.sin(kx_plus_phases), self.amplitude_vectors)

        return velocities

    def get_effective_velocity_rk4(self, x: torch.Tensor, t: float, dt: float) -> torch.Tensor:
        """ secant velocity over [t, t+dt]: x + dt * v_eff ≈ exact flow of x after dt """
        # x: [batch, N_points, Dim], t: scalar -> returns the velocities at each point [batch, N_points, Dim]

        k1 = self.get_velocity(x, t)
        k2 = self.get_velocity(x + 0.5 * dt * k1, t + 0.5 * dt)
        k3 = self.get_velocity(x + 0.5 * dt * k2, t + 0.5 * dt)
        k4 = self.get_velocity(x + dt * k3, t + dt)
        vel = (k1 + 2 * k2 + 2 * k3 + k4) / 6

        return vel

    def get_effective_velocity_rk2(self, x: torch.Tensor, t: float, dt: float) -> torch.Tensor:
        """ midpoint method: v at the half-step point. x + dt * v_eff ≈ exact flow of x after dt """
        # x: [batch, N_points, Dim], t: scalar -> returns the velocities at each point [batch, N_points, Dim]

        k1 = self.get_velocity(x, t)
        vel = self.get_velocity(x + 0.5 * dt * k1, t + 0.5 * dt)

        return vel

@dataclass(frozen=True)
class MixParams:
    dt: float
    v_avg_limit: float


def mixstep(
    pts_batch: torch.Tensor,
    nsf_batch: NoiseFieldBatched,
    mix_params: MixParams,
    t0: float = 0,
    callback: Callable[[StepEvent], None] | None = None, # (for diagnostics)
) -> tuple[torch.Tensor, float]:
    """ mix until the summed up average v (step) has reached a limit """

    t = t0
    v_avg_total = 0
    idx_all = torch.arange(pts_batch.shape[0], device=pts_batch.device) # (just diagnostics)

    for it in itertools.count(): # like while True, but with an iteration counter

        v_eff = nsf_batch.get_effective_velocity_rk4(pts_batch, t=t, dt=mix_params.dt)

        # update points and resample
        pts_next = pts_batch + v_eff * mix_params.dt

        if callback is not None: # (just diagnostics)
            callback(StepEvent("mix:update", it, idx_all, pts_batch, pts_next))

        pts_next_resampled = arc_length_resample_batched(pts_next)

        if callback is not None: # (just diagnostics)
            callback(StepEvent("mix:resample", it, idx_all, pts_next, pts_next_resampled))

        pts_batch = pts_next_resampled

        # step end
        t += mix_params.dt
        v_avg_total += v_eff.norm(dim=2).mean() * mix_params.dt
        if v_avg_total > mix_params.v_avg_limit:
            break

    # recenter and rescale
    pts_batch = pts_batch - pts_batch.mean(dim=1, keepdim=True) # re-center each knot individually
    pts_batch = pts_batch / calc_total_ropelength_batched(pts_batch)[:, None, None]

    return pts_batch, t-t0