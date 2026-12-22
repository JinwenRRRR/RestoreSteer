from .projectors import ColorizationMeanObservationProjector


def build(observation, size, steps):
    """Build separate first-intervention and subsequent observation models."""
    later = ColorizationMeanObservationProjector(
        observation=observation, output_size=size, projection_iterations=4, projection_strength=1.0
    )
    first = ColorizationMeanObservationProjector(
        observation=observation, output_size=size, projection_iterations=8, projection_strength=1.0
    )
    return (first, later)
