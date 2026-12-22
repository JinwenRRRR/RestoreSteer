from .projectors import LowLightInputAnchoredHardPyramidProjector, LowLightReExposureProjector


def build(observation, size, steps):
    """Build separate first-intervention and subsequent observation models."""
    later = LowLightReExposureProjector(
        observation=observation,
        output_size=size,
        projection_iterations=4,
        projection_strength=4.0,
        nuisance_grid_long_side=16,
    )
    first = LowLightInputAnchoredHardPyramidProjector(
        observation=observation,
        output_size=size,
        observable_factor=4,
        detail_strength=1.0,
        projection_iterations=8,
        adaptive_hard_transport=True,
    )
    return (first, later)
