from .projectors import HazeInputAnchoredHardPyramidProjector, HazeScatteringLikelihoodProjector


def build(observation, size, steps):
    """Build separate first-intervention and subsequent observation models."""
    later = HazeScatteringLikelihoodProjector(
        observation=observation,
        output_size=size,
        projection_iterations=4,
        projection_strength=4.0,
        nuisance_grid_long_side=16,
    )
    first = HazeInputAnchoredHardPyramidProjector(
        observation=observation,
        output_size=size,
        observable_factor=2,
        detail_strength=1.0,
        projection_iterations=8,
        adaptive_hard_transport=True,
    )
    return (first, later)
