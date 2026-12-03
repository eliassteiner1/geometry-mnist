from dataclasses import dataclass, astuple
import numpy as np
import torch

from geometry_mnist.knotgen.chain import ChainProps, _arc_length_resample
from geometry_mnist.knotgen.chain import _calc_total_ropelength
from geometry_mnist.knotgen.chain import _construct_far_pairs_mask
from geometry_mnist.knotgen.chain import _construct_sobolev_kernel
from geometry_mnist.knotgen.energy import EnergyWeights, e_total_with_grad

@dataclass(frozen=True)
class SimParams:
    dt_limit: float
    temperature: float = 0.00
    max_strand_gap_closure: float = 0.25
    max_link_strain: float = 0.15
    sigma_security: float = 4.00 # for what counts as the empirical "max" of noise distribution

@dataclass    
class DtAdmissible: 
    limiter: float
    
    pushabs: float
    pushdff: float
    kickabs: float
    kickdff: float
    
    @property
    def binding(self) -> float: 
        return min(astuple(self))
    
    @property
    def binding_reason(self) -> str:
        dct = vars(self)
        return min(dct, key=dct.get)

@dataclass
class StepResult:
    pts_next: torch.Tensor
    pts_eff_step: torch.Tensor
    g: torch.Tensor
    e: float
    dt_info: DtAdmissible
    
@dataclass
class RelaxConfig:
    sim_params: SimParams
    e_weights: EnergyWeights
    chain_props: ChainProps
    n_steps: int

    @classmethod
    def from_defaults(cls, n_pts: int, n_steps: int) -> RelaxConfig:
        
        e_weights = EnergyWeights(
            conf=1,
            bend=1,
            frep=20,
            crep=10,
            crep_r0=1/80,
        )
        
        sim_params = SimParams(
            dt_limit=1e-3, # mostly auto limited anyways
            temperature=0.00,
        )
        
        K_1 = _construct_sobolev_kernel(n_pts=n_pts, reach_percentage=0.02) # not super critical here as no small kinks
        K_2 = torch.linalg.matrix_power(K_1, 2)
        chain_props = ChainProps(
            resolution=n_pts,
            far_pairs_mask=_construct_far_pairs_mask(n_pts=n_pts, excl_percentage=0.02), # not critical as no bends
            sobolev_k1=K_1,
            sobolev_k2=K_2,
        )
        
        return cls(
            sim_params = sim_params,
            e_weights = e_weights,
            chain_props = chain_props,
            n_steps = n_steps   
        )


def _max_admissible_dt(
    g: torch.Tensor, pts_dst: torch.Tensor,
    chain_props: ChainProps,
    sim_params: SimParams,
) -> DtAdmissible:
    
    """ finds the maxium timestep that is possible with the current chain layout - so that no limits are violated: no strands can come too close to each other (max_strand_gap_closure * min_present_strand_sep) and no links should be stretched too much (max_link_strain * linklen). for Push its possible to find the actual maximum value and then set dt_admissible according to that. for Kick (noise) empirical maximum values are used. """
    
    min_strand_separation = torch.sqrt(pts_dst[chain_props.far_pairs_mask].min())
    displacement_limit_strandsep = sim_params.max_strand_gap_closure * min_strand_separation
    displacement_limit_links =sim_params.max_link_strain * chain_props.linklen
    
    # ===== limits for PUSH 
    push_per_dt = -g/chain_props.linklen
    max_push_per_dt = push_per_dt.norm(dim=1).max() # how much ist teh 
    max_pushdiff_per_dt = (push_per_dt - push_per_dt.roll(shifts=1, dims=0)).norm(dim=1).max() # from point to point
    
    dt_max_push = displacement_limit_strandsep / max_push_per_dt
    dt_max_pushdiff = displacement_limit_links / max_pushdiff_per_dt
    
    # ===== limits for KICK
    if sim_params.temperature > 0:
        # these only make sense if there is a temperature at all
        dt_max_empiric_kick = (1
            * displacement_limit_strandsep**2 
            * (chain_props.linklen / (2 * sim_params.temperature))
            * (1 / (sim_params.sigma_security**2 * chain_props.sobolev_k1_gain_point**2))
        )
        dt_max_empiric_kickdiff = (1
            * displacement_limit_links**2
            * (chain_props.linklen / (2 * sim_params.temperature))
            * (1 / (sim_params.sigma_security**2 * chain_props.sobolev_k1_gain_diff**2))
        )
    else: 
        # if no temperature, it's dt limits should be ignored under min
        dt_max_empiric_kick = float("inf")
        dt_max_empiric_kickdiff = float("inf")
        
    dt_admissible = DtAdmissible(
        limiter=sim_params.dt_limit,
        pushabs=float(dt_max_push),
        pushdff=float(dt_max_pushdiff),
        kickabs=float(dt_max_empiric_kick),
        kickdff=float(dt_max_empiric_kickdiff),
    )
    
    return dt_admissible

def _simstep(
    pts: torch.Tensor, # the main state
    chain_props: ChainProps, # static stuff regarding the chain
    e_weights: EnergyWeights, # energy balancing weights
    sim_params: SimParams, # temp, dt_limits, etc
):
    
    # ===== calculating the total energy term and differentiating it to find the gradients
    e, g, pts_dst = e_total_with_grad(pts, chain_props=chain_props, e_weights=e_weights)
    
    # preconditioning (smoothing) the gradients
    g = chain_props.sobolev_k2@g
    
    # ===== dt checks (find the effective largest dt that this step can run with)
    dt_admissible = _max_admissible_dt(g, pts_dst, chain_props, sim_params)
    dt_eff = dt_admissible.binding
      
    # ===== actual update step - but with dt_eff
    l0 = chain_props.linklen
    T = sim_params.temperature
    dx = (-g/l0)*dt_eff + (2*T*dt_eff/l0)**0.5 * (chain_props.sobolev_k1@torch.randn_like(pts))
    pts_next = pts + dx
        
    # ===== apply constraints
    pts_next = pts_next - pts_next.mean(dim=0) # center
    pts_next = pts_next / _calc_total_ropelength(pts_next)
    pts_next = _arc_length_resample(pts_next)

    # ===== return outputs
    result = StepResult(
        pts_next=pts_next,
        pts_eff_step=pts_next - pts,
        g=g,
        e=e,
        dt_info=dt_admissible,
    )

    return result

def relax_knot(pts: np.ndarray, n_steps: int) -> np.ndarray:

    # setup
    pts = torch.as_tensor(pts, dtype=torch.float64)
    cfg = RelaxConfig.from_defaults(n_pts=len(pts), n_steps=n_steps)
    
    # RUN 
    for i in range(cfg.n_steps):

        result = _simstep(pts, cfg.chain_props, cfg.e_weights, cfg.sim_params)
        pts = result.pts_next

        # logging 
        limiter_ratio = result.dt_info.limiter / min(v for k, v in vars(result.dt_info).items() if k != "limiter")
        print(
            f"step: {i+1:05d}  |  "
            f"e = {result.e:010.3e}  |  "
            f"dt_eff = {result.dt_info.binding:010.3e},  "
            f"dt_reason: {result.dt_info.binding_reason},  "
            f"limiter_ratio: {limiter_ratio:.4f}"
        )

    return pts.numpy()


