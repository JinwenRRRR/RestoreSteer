"""Construct one fresh controller per image. All checkpoint numbers are one-based."""

from copy import deepcopy
from dataclasses import dataclass

from .alignment import AlignmentController
from .detail import MidBandDetailObserver
from .energies import FirstInterventionGlobalEnergy, JointGlobalLocalEnergy
from .layout_gate import FixedCoordinateLayoutGateEnergy
from .middle import MiddleTaskCleanProposal
from .observation import ForwardObservationLikelihood
from .obsrefine import ObsRefine, RestoreSteerController
from .regions import RegionBalancedStructureEnergy
from .tasks import BUILDERS


@dataclass(frozen=True)
class Schedule:
    steps: int
    phases: tuple[int, int, int]
    checkpoints: tuple[int, ...]
    late: tuple[int, ...]
    adaptive: bool
    align: bool
    budget: int
    limits: tuple[int, int, int]


def schedule_for(backend, variant="full"):
    if backend == "flux2" and variant == "full":
        return Schedule(
            50,
            (10, 19, 35),
            (10, 19, 20, 21, 35),
            tuple(range(35, 50, 2)),
            False,
            True,
            5,
            (1, 3, 1),
        )
    if backend != "qwen" or variant not in (
        "full",
        "no-routecal",
        "no-structalign",
        "no-obsrefine",
    ):
        raise ValueError(f"Unknown paper configuration: {backend}/{variant}")
    align = variant != "no-structalign"
    route = variant != "no-routecal"
    late = tuple(range(25, 40, 2)) if variant != "no-obsrefine" else ()
    checkpoints = ((5,) if route else ()) + (tuple(range(15, 25)) if align else ()) + late[:1]
    return Schedule(
        40,
        (5, 15, 25),
        checkpoints,
        late,
        align,
        align,
        4 * int(align) + int(route),
        (5, 5, 5) if align else (1, 1, 1),
    )


def build_controller(schedule, task, observation, size, observer, adapter):
    width, height = size
    local = RegionBalancedStructureEnergy(
        observation=observation,
        task=task,
        output_size=size,
        maximum_native_transport_ratio=0.0,
        border_region_weight=0.0,
        border_side_temperature=0.05,
        analysis_max_side=512,
        local_normalization_kernel=17,
        fine_structure_kernel=5,
        coarse_structure_kernel=13,
        coordinate_weight=1.0,
        gradient_weight=0.35,
        orientation_weight=0.2,
        common_blur_kernel=7 if task in ("NOISE", "HAZE", "BLUR") else 5,
        region_rows=9,
        region_columns=16,
        hard_region_fraction=0.2,
        hard_region_weight=1.0,
        reliability_floor=0.5,
    )
    layout = FixedCoordinateLayoutGateEnergy(observation=observation, analysis_long_side=192)
    first, later = BUILDERS[task](observation, size, schedule.steps)
    # Keep the first projector as a regression guard after the first accepted write.
    global_energy = FirstInterventionGlobalEnergy(first_energy=first, later_energy=later)
    proposal = MiddleTaskCleanProposal(
        base_energy=global_energy,
        observation=observation,
        task=task,
        middle_start_step=schedule.phases[1],
        late_step=schedule.phases[2],
        noise_observable_factor=8,
        noise_regression_kernel=9,
        noise_removal_strength=1.0,
        lowlight_residual_factor=8,
        lowlight_maximum_gain=4.0,
    )
    joint = JointGlobalLocalEnergy(
        local_energy=local, global_energy=proposal, global_weight=1.0, local_weight=1.0
    )
    shared = dict(
        schedule=schedule,
        observation=observation,
        width=width,
        height=height,
        observer=observer,
        adapter=adapter,
    )
    base = AlignmentController(task=task, joint=joint, local=local, layout=layout, **shared)
    if not schedule.late:
        return base
    likelihood = ForwardObservationLikelihood(
        observation=observation,
        task=task,
        output_size=size,
        minimum_sigma=0.01,
        maximum_sigma=0.2,
        blur_sigma=2.0,
        blur_kernel_size=11,
        haze_omega=0.95,
        haze_dark_kernel_size=15,
        haze_minimum_transmission=0.2,
        lowlight_illumination_kernel_size=31,
        lowlight_minimum_illumination=0.12,
    )
    late = ObsRefine(
        consistency=likelihood,
        geometry=deepcopy(local),
        detail=MidBandDetailObserver(analysis_long_side=256),
        **shared,
    )
    return RestoreSteerController(base, late, schedule.late)
