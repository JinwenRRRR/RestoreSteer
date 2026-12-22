from ..energies import BlurGlobalProjectionEnergy
from .projectors import HardObservablePyramidProjector


def build(observation, size, steps):
    """Build separate first-intervention and subsequent observation models."""
    later = BlurGlobalProjectionEnergy(
        observation=observation,
        output_size=size,
        nullspace_strength=1.0,
        projection_iterations=4,
        global_factor=8,
    )
    first = HardObservablePyramidProjector(
        observation=observation,
        output_size=size,
        observable_factor=8,
        detail_strength=1.0,
        projection_iterations=8,
        adaptive_hard_transport=True,
    )
    return (first, later)
