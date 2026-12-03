import tyro
import numpy as np
from pathlib import Path

from geometry_mnist.knotgen.braidclosure import generate_braid_closure
from geometry_mnist.knotgen.braidclosure import resample_normalize_braid_closure
from geometry_mnist.knotgen.energy import EnergyWeights
from geometry_mnist.knotgen.sim import SimParams
from geometry_mnist.knotgen.sim import relax_knot
from geometry_mnist.knotgen.gen import generate_and_relax_knot



def main(word: list[int], save_path: Path, n_resample: int = 1024, n_steps: int = 800) -> None:
    
    # generate the knot (from braidclosure and relax)
    pts = generate_and_relax_knot(word, n_resample=n_resample, n_steps=n_steps)
    
    # save the knot
    np.save(save_path, pts)
    print("saved relaxed knot!")

    return

if __name__ == "__main__":
    tyro.cli(main)





