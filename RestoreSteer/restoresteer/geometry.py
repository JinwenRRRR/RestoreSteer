"""Similarity and stationary velocity field optimization on the current endpoint."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .records import StructureTransportRecord
from .scores import CompatibilityResult


class Geometry:
    @staticmethod
    def _base_grid(like: torch.Tensor) -> torch.Tensor:
        height, width = like.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, height, device=like.device, dtype=like.dtype),
            torch.linspace(-1, 1, width, device=like.device, dtype=like.dtype),
            indexing="ij",
        )
        return torch.stack((xx, yy), dim=-1).unsqueeze(0)

    @property
    def _active_warp_max_displacement(self) -> float:
        configured = self.warp_max_displacement
        return configured

    @property
    def _active_warp_total_max_displacement(self) -> float:
        """Resolution-aware total-flow cap for final single-audit alignment."""
        configured = float(self.warp_total_max_displacement)
        return configured

    @property
    def _active_warp_svf_residual_fraction(self) -> float:
        return self.warp_svf_residual_fraction

    @property
    def _active_warp_svf_residual_max_displacement(self) -> float:
        configured = float(self.warp_svf_residual_max_displacement)
        return configured

    def _warp(self, image: torch.Tensor, flow_pixels: torch.Tensor) -> torch.Tensor:
        height, width = image.shape[-2:]
        grid = self._base_grid(image)
        offsets = torch.stack(
            (
                2.0 * flow_pixels[:, 0] / max(width - 1, 1),
                2.0 * flow_pixels[:, 1] / max(height - 1, 1),
            ),
            dim=-1,
        )
        return F.grid_sample(
            image, grid + offsets, mode="bilinear", padding_mode="border", align_corners=True
        )

    def _warp_similarity_svf_joint_once(
        self,
        image: torch.Tensor,
        flow_pixels: torch.Tensor,
        translation_x: torch.Tensor,
        translation_y: torch.Tensor,
    ) -> torch.Tensor:
        return self._warp(image, flow_pixels)

    def _sampling_support_statistics(
        self, image: torch.Tensor, flow_pixels: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return a continuous missing-support cost and diagnostic fraction.

        ``padding_mode='border'`` is retained for numerical stability, but it
        must not be free: otherwise optimization can lower its structure loss
        by sampling outside the image and stretching the last valid column or
        row into a visible trail. The cost grows linearly for the first
        ``feather`` pixels outside the source domain and then saturates.
        """
        height, width = image.shape[-2:]
        grid = self._base_grid(image)
        offsets = torch.stack(
            (
                2.0 * flow_pixels[:, 0] / max(width - 1, 1),
                2.0 * flow_pixels[:, 1] / max(height - 1, 1),
            ),
            dim=-1,
        )
        sample_grid = grid + offsets
        overflow_x = F.relu(sample_grid[..., 0].abs() - 1.0) * max(width - 1, 1) / 2.0
        overflow_y = F.relu(sample_grid[..., 1].abs() - 1.0) * max(height - 1, 1) / 2.0
        overflow_pixels = torch.sqrt(overflow_x.square() + overflow_y.square() + 1e-12)
        support_cost = (
            (overflow_pixels / self.warp_sampling_support_feather_pixels).clamp(max=1.0).mean()
        )
        outside_fraction = (overflow_pixels > 1e-06).float().mean()
        return (support_cost, outside_fraction)

    @staticmethod
    def _flow_smoothness(flow: torch.Tensor) -> torch.Tensor:
        dy = flow[..., 1:, :] - flow[..., :-1, :]
        dx = flow[..., :, 1:] - flow[..., :, :-1]
        return 0.5 * (dy.abs().mean() + dx.abs().mean())

    @staticmethod
    def _flow_jacobian_determinant(flow: torch.Tensor) -> torch.Tensor:
        """Pixel-space determinant of p -> p + flow(p) on grid cells."""
        flow_x = flow[:, 0]
        flow_y = flow[:, 1]
        dux_dx = flow_x[:, :-1, 1:] - flow_x[:, :-1, :-1]
        dux_dy = flow_x[:, 1:, :-1] - flow_x[:, :-1, :-1]
        duy_dx = flow_y[:, :-1, 1:] - flow_y[:, :-1, :-1]
        duy_dy = flow_y[:, 1:, :-1] - flow_y[:, :-1, :-1]
        return (1.0 + dux_dx) * (1.0 + duy_dy) - dux_dy * duy_dx

    def _compose_sampling_flows(self, outer: torch.Tensor, inner: torch.Tensor) -> torch.Tensor:
        """Compose sampling maps ``outer(inner(p))`` in pixel coordinates."""
        return inner + self._warp(outer, inner)

    def _integrate_stationary_velocity(self, velocity: torch.Tensor) -> torch.Tensor:
        """Exponentiate a stationary velocity field by scaling-and-squaring."""
        displacement = velocity / float(2**self.warp_svf_integration_steps)
        for _ in range(self.warp_svf_integration_steps):
            displacement = self._compose_sampling_flows(displacement, displacement)
        return displacement

    def _similarity_svf_flow(
        self,
        raw_similarity: torch.Tensor,
        raw_velocity: torch.Tensor,
        like: torch.Tensor,
        amplitude: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Build global similarity plus a small diffeomorphic residual.

        The returned flow follows the ``grid_sample`` convention: it maps an
        output coordinate to the coordinate sampled from the current endpoint.
        A low-dimensional similarity transform handles global displacement;
        an exponentiated stationary velocity field can only model the residual.
        """
        height, width = like.shape[-2:]
        amplitude_tensor = raw_similarity.new_tensor(float(amplitude))
        translation_x = (
            amplitude_tensor * self._active_warp_max_displacement * torch.tanh(raw_similarity[0])
        )
        translation_y = (
            amplitude_tensor * self._active_warp_max_displacement * torch.tanh(raw_similarity[1])
        )
        rotation_radians = (
            amplitude_tensor
            * torch.deg2rad(raw_similarity.new_tensor(self.warp_similarity_max_rotation_degrees))
            * torch.tanh(raw_similarity[2])
        )
        log_scale = (
            amplitude_tensor * self.warp_similarity_max_log_scale * torch.tanh(raw_similarity[3])
        )
        scale = torch.exp(log_scale)
        cosine = torch.cos(rotation_radians)
        sine = torch.sin(rotation_radians)
        base = self._base_grid(like)
        x_coordinate = base[..., 0]
        y_coordinate = base[..., 1]
        translated_x = scale * (
            cosine * x_coordinate - sine * y_coordinate
        ) + 2.0 * translation_x / max(width - 1, 1)
        translated_y = scale * (
            sine * x_coordinate + cosine * y_coordinate
        ) + 2.0 * translation_y / max(height - 1, 1)
        global_flow = torch.stack(
            (
                (translated_x - x_coordinate) * max(width - 1, 1) / 2.0,
                (translated_y - y_coordinate) * max(height - 1, 1) / 2.0,
            ),
            dim=1,
        )
        residual_limit = (
            self._active_warp_max_displacement * self._active_warp_svf_residual_fraction
        )
        coarse_velocity = amplitude_tensor * residual_limit * torch.tanh(raw_velocity)
        dense_velocity = F.interpolate(
            coarse_velocity, size=(height, width), mode="bilinear", align_corners=True
        )
        residual_flow = self._integrate_stationary_velocity(dense_velocity)
        if self._active_warp_svf_residual_max_displacement > 0:
            residual_magnitude = torch.sqrt(residual_flow.square().sum(dim=1, keepdim=True) + 1e-08)
            residual_scale = torch.clamp(
                self._active_warp_svf_residual_max_displacement
                / residual_magnitude.clamp_min(1e-08),
                max=1.0,
            )
            residual_flow = residual_flow * residual_scale
        total_flow = self._compose_sampling_flows(global_flow, residual_flow)
        normalized_velocity = dense_velocity / max(residual_limit, 1e-12)
        velocity_kinetic = normalized_velocity.square().mean()
        velocity_kinetic = velocity_kinetic + self._flow_smoothness(normalized_velocity).square()
        global_kinetic = (
            torch.stack(
                (
                    translation_x / self._active_warp_max_displacement,
                    translation_y / self._active_warp_max_displacement,
                    rotation_radians
                    / torch.clamp_min(
                        torch.deg2rad(
                            raw_similarity.new_tensor(self.warp_similarity_max_rotation_degrees)
                        ),
                        1e-12,
                    ),
                    log_scale / max(self.warp_similarity_max_log_scale, 1e-12),
                )
            )
            .square()
            .mean()
        )
        statistics = {
            "translation_x": translation_x,
            "translation_y": translation_y,
            "rotation_radians": rotation_radians,
            "scale": scale,
            "velocity_rms": dense_velocity.square().mean().sqrt(),
            "kinetic_energy": velocity_kinetic + global_kinetic,
        }
        return (total_flow, dense_velocity, statistics)

    def _similarity_svf_score_epsilon(self, native_score: float) -> float:
        return float(
            self.similarity_svf_score_epsilon_absolute
            + self.similarity_svf_score_epsilon_relative * abs(float(native_score))
        )

    def _similarity_svf_acceptance_margin(self, native_score: float) -> float:
        numerical_margin = (
            self.similarity_svf_acceptance_margin_absolute
            + self.similarity_svf_acceptance_margin_relative * abs(float(native_score))
        )
        return float(max(self.minimum_improvement, numerical_margin))

    def _warp_acceptance_margin(
        self, record: StructureTransportRecord, native_score: float
    ) -> float:
        if record.warp_parameterization != "similarity_svf":
            return float(self.minimum_improvement)
        return float(
            max(
                self.minimum_improvement,
                record.warp_acceptance_margin,
                self._similarity_svf_acceptance_margin(native_score),
            )
        )

    def _optimize_similarity_svf_warp(
        self, current: torch.Tensor, record: StructureTransportRecord
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Minimum-deformation similarity+SVF correction.

        Adam only discovers candidate transformations.  Final selection is a
        constrained Pareto rule: retain a requested fraction of the largest
        observation gain, then choose the candidate with the smallest realized
        image-space deformation.  This replaces a stack of ARAP/Jacobian/
        bending weights with one interpretable criterion.
        """
        output_device = current.device
        output_dtype = current.dtype
        optimizer_device = output_device
        optimization_current = current.detach().to(device=optimizer_device, dtype=torch.float32)
        height, width = optimization_current.shape[-2:]
        if width >= height:
            grid_width = self.warp_grid_long_side
            grid_height = max(4, round(grid_width * height / width))
        else:
            grid_height = self.warp_grid_long_side
            grid_width = max(4, round(grid_height * width / height))
        with torch.no_grad():
            native_local = self.warp_energy.evaluate(optimization_current)
        native_score = float(native_local.score.item())
        score_epsilon = self._similarity_svf_score_epsilon(native_score)
        acceptance_margin = self._similarity_svf_acceptance_margin(native_score)
        candidate_gain_floor = 0.0
        record.warp_acceptance_margin = float(acceptance_margin)
        border_side_names = ("border_top", "border_bottom", "border_left", "border_right")
        native_side_scores = (
            torch.stack([native_local.terms[name].detach() for name in border_side_names])
            if all((name in native_local.terms for name in border_side_names))
            else None
        )
        border_balance_weight = float(getattr(self.warp_energy, "border_region_weight", 0.0))
        border_balance_temperature = float(
            getattr(self.warp_energy, "border_side_temperature", 0.05)
        )

        def border_regression_cost(result: CompatibilityResult) -> torch.Tensor:
            if native_side_scores is None or not all(
                (name in result.terms for name in border_side_names)
            ):
                return result.score.new_zeros(())
            candidate_sides = torch.stack([result.terms[name] for name in border_side_names])
            deltas = candidate_sides - native_side_scores.to(candidate_sides)
            values = torch.cat((deltas, deltas.new_zeros(1)))
            temperature = values.new_tensor(border_balance_temperature)
            return temperature * (
                torch.logsumexp(values / temperature, dim=0)
                - values.new_tensor(float(values.numel())).log()
            )

        parameter_snapshots: list[tuple[torch.Tensor, torch.Tensor]] = []
        with torch.inference_mode(False), torch.enable_grad():
            source = optimization_current.detach().clone()
            raw_similarity = torch.nn.Parameter(
                torch.zeros(4, device=optimizer_device, dtype=torch.float32)
            )
            raw_velocity = torch.nn.Parameter(
                torch.zeros(
                    1, 2, grid_height, grid_width, device=optimizer_device, dtype=torch.float32
                )
            )
            optimizer = torch.optim.Adam([raw_similarity, raw_velocity], lr=self.warp_lr)
            for iteration in range(1, self.warp_steps + 1):
                optimizer.zero_grad(set_to_none=True)
                active_velocity = raw_velocity
                flow, _, statistics = self._similarity_svf_flow(
                    raw_similarity, active_velocity, source
                )
                warped = self._warp_similarity_svf_joint_once(
                    source, flow, statistics["translation_x"], statistics["translation_y"]
                )
                compatibility = self.warp_energy(warped)
                support_cost, outside_fraction = self._sampling_support_statistics(source, flow)
                side_regression_cost = border_regression_cost(compatibility)
                loss = (
                    compatibility.score
                    + self.warp_svf_kinetic_weight * statistics["kinetic_energy"]
                    + self.warp_sampling_support_weight * support_cost
                    + border_balance_weight * side_regression_cost
                )
                loss.backward()
                parameter_snapshots.append(
                    (raw_similarity.detach().clone(), raw_velocity.detach().clone())
                )
                optimizer.step()
            parameter_snapshots.append(
                (raw_similarity.detach().clone(), raw_velocity.detach().clone())
            )
        candidates: list[dict] = []
        with torch.no_grad():
            source = optimization_current.detach().clone()

            def evaluate_candidate(
                similarity: torch.Tensor, velocity: torch.Tensor, amplitude: float
            ) -> dict:
                component_mode = "similarity_svf"
                flow, _, statistics = self._similarity_svf_flow(
                    similarity, velocity, source, amplitude=float(amplitude)
                )
                warped = self._warp_similarity_svf_joint_once(
                    source, flow, statistics["translation_x"], statistics["translation_y"]
                )
                candidate_result = self.warp_energy.evaluate(warped)
                score = float(candidate_result.score.item())
                jacobian = self._flow_jacobian_determinant(flow)
                fold_fraction = float((jacobian <= 0).float().mean().item())
                maximum_displacement = float(
                    torch.sqrt(flow.square().sum(dim=1) + 1e-08).max().item()
                )
                total_displacement_safe = bool(
                    self._active_warp_total_max_displacement <= 0
                    or maximum_displacement <= self._active_warp_total_max_displacement
                )
                jacobian_safe = True
                topology_safe = bool(
                    total_displacement_safe
                    and (fold_fraction <= self.warp_max_fold_fraction and jacobian_safe)
                )
                deformation_rms = float(flow.square().mean().sqrt().item())
                candidate = dict(
                    image=warped.detach().clone(),
                    flow=flow.detach().clone(),
                    score=score,
                    gain=native_score - score,
                    deformation_rms=deformation_rms,
                    topology_safe=topology_safe,
                    component_mode=component_mode,
                    translation_x=float(statistics["translation_x"].item()),
                    translation_y=float(statistics["translation_y"].item()),
                    velocity_rms=float(statistics["velocity_rms"].item()),
                )
                candidates.append(candidate)
                return candidate

            for similarity, velocity in parameter_snapshots:
                for amplitude in sorted(set(self.warp_line_search_scales)):
                    evaluate_candidate(similarity, velocity, amplitude)
        selected = None
        required_gain = None
        safe_improving = [
            candidate
            for candidate in candidates
            if candidate["topology_safe"] and candidate["gain"] > candidate_gain_floor
        ]
        if safe_improving:
            maximum_gain = max((candidate["gain"] for candidate in safe_improving))
            required_gain = self.warp_line_search_gain_retention * maximum_gain
        if safe_improving:
            sufficient = [
                candidate
                for candidate in safe_improving
                if candidate["gain"] + score_epsilon >= required_gain
            ]
            selection_pool = sufficient if sufficient else safe_improving
            selected = min(
                selection_pool,
                key=lambda candidate: (candidate["deformation_rms"], -candidate["gain"]),
            )
        record.warp_parameterization = "similarity_svf"
        if selected is None:
            record.warp_selected_identity = True
            record.warp_selected_component = "identity"
            return (
                current.detach().clone(),
                torch.zeros(1, 2, height, width, device=current.device),
                native_score,
            )
        best_flow = selected["flow"]
        best_flow_output = best_flow.to(device=output_device, dtype=torch.float32)
        if optimizer_device == output_device:
            selected_image_output = selected["image"]
        else:
            with torch.no_grad():
                selected_image_output = self._warp_similarity_svf_joint_once(
                    current.detach().to(dtype=torch.float32),
                    best_flow_output,
                    current.new_tensor(float(selected["translation_x"])),
                    current.new_tensor(float(selected["translation_y"])),
                )
        magnitude = torch.sqrt(best_flow.square().sum(dim=1) + 1e-08)
        record.warp_selected_identity = False
        record.warp_max_displacement_pixels = float(magnitude.max().item())
        record.warp_svf_velocity_rms_pixels = float(selected["velocity_rms"])
        record.warp_selected_component = str(selected["component_mode"])
        return (
            selected_image_output.to(dtype=output_dtype),
            best_flow_output,
            float(selected["score"]),
        )

    def _optimize_warp(
        self, current: torch.Tensor, record: StructureTransportRecord
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        return self._optimize_similarity_svf_warp(current, record)
