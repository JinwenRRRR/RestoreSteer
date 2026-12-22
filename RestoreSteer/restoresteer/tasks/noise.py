from .projectors import HardObservablePyramidProjector, StatisticalNoiseBallProjector


def build(observation, size, steps):
    """Build separate first-intervention and subsequent observation models."""
    later = StatisticalNoiseBallProjector(
        observation=observation, output_size=size, radius_multiplier=1.25, minimum_sigma=0.005
    )
    first = HardObservablePyramidProjector(
        observation=observation,
        output_size=size,
        observable_factor=4,
        detail_strength=1.0,
        projection_iterations=8,
        adaptive_hard_transport=True,
    )
    return (first, later)
