#!/usr/bin/env python3
"""Model-agnostic elastic-band search for steering strength ranges.

The elastic-band algorithm adaptively places control points along a 1-D strength
axis [a_min, 0] so that consecutive images are roughly equidistant in perceptual
space (DreamSim distance ≈ TARGET_GAP). It then reports the largest contiguous
interval where every image stays within MAX_DREAMSIM_DISTANCE of the unsteered
reference, giving a practical operating range for each concept vector.

Usage
-----
Each model implements a runner that satisfies the ``ElasticBandRunner`` protocol
(i.e. exposes ``generate_images``, ``reference_distance``, and ``pair_distance``).
Instantiate an ``ElasticBandConfig`` with model-specific hyperparameters and call
``find_effective_minimum`` followed by ``elastic_band_search``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol, runtime_checkable

import yaml


import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from elastic_band import (
    ElasticBandConfig,
    ElasticBandRunner,
    batched,
    canonical_strength,
    cosine_step,
)


# ---------------------------------------------------------------------------
# Hyperparameter config
# ---------------------------------------------------------------------------


@dataclass
class ElasticBandConfig:
    """All hyperparameters for one elastic-band run.

    Defaults match the Flux 2 setting; override per model as needed.
    """

    # Validity threshold: a strength is "valid" if its DreamSim distance to the
    # unsteered reference is below this value.
    max_dreamsim_distance: float = 0.2

    # How many times to double the initial minimum strength when probing for an
    # effective starting point.
    max_doubling_steps: int = 3

    # Initial and maximum number of control points on the strength axis.
    starting_number_of_points: int = 8
    maximum_number_of_points: int = 24

    # Stopping criteria.
    maximum_number_of_iterations: int = 25

    # A gap is "target-sized" when DreamSim(left, right) ≈ this value.
    target_gap: float = 0.01

    # Insert a midpoint when the largest gap exceeds target_gap * (1 + expand_threshold).
    expand_threshold: float = 0.05

    # Gap-imbalance amplification for step sizing.
    lam: float = 1.0

    # Minimum separation enforced between any two neighbouring control points.
    epsilon: float = 0.1

    # Fraction of epsilon used as a minimum meaningful move.
    move_fraction: float = 1.0

    # Step size = BASE_STEP_FRACTION * interval_width * cosine_decay.
    base_step_fraction: float = 0.02

    # A move is only accepted if it exceeds this absolute threshold.
    min_meaningful_move: float = 0.25

    # Skip moving a point if its max local gap is below this normalised value.
    min_normalized_gap_for_move: float = 0.08

    # Skip moving a point if its gap imbalance is below this value.
    min_gap_imbalance_for_move: float = 0.01

    # Images generated per forward-pass batch.
    inference_batch_size: int = 4

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ElasticBandConfig":
        """Load an ElasticBandConfig from the ``elastic_band`` section of a YAML file."""
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(**data["elastic_band"])

    def to_dict(self) -> dict:
        return {
            "starting_number_of_points": self.starting_number_of_points,
            "maximum_number_of_points": self.maximum_number_of_points,
            "maximum_number_of_iterations": self.maximum_number_of_iterations,
            "target_gap": self.target_gap,
            "expand_threshold": self.expand_threshold,
            "lam": self.lam,
            "epsilon": self.epsilon,
            "move_fraction": self.move_fraction,
            "base_step_fraction": self.base_step_fraction,
            "min_meaningful_move": self.min_meaningful_move,
            "min_normalized_gap_for_move": self.min_normalized_gap_for_move,
            "min_gap_imbalance_for_move": self.min_gap_imbalance_for_move,
            "inference_batch_size": self.inference_batch_size,
        }


# ---------------------------------------------------------------------------
# Runner protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class ElasticBandRunner(Protocol):
    """Interface that every model-specific runner must satisfy."""

    def generate_images(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        strengths: list[float],
    ) -> None:
        """Generate and cache images for each strength value."""
        ...

    def reference_distance(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        strength: float,
    ) -> float:
        """Return DreamSim distance between the image at *strength* and the unsteered reference."""
        ...

    def pair_distance(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        left: float,
        right: float,
    ) -> float:
        """Return DreamSim distance between images at *left* and *right* strengths."""
        ...


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def canonical_strength(value: float) -> float:
    """Round a strength value to 1 decimal place for stable cache keys."""
    return float(f"{value:.1f}")


def batched(items: list[float], batch_size: int) -> list[list[float]]:
    """Split *items* into successive chunks of at most *batch_size*."""
    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]


def cosine_step(
    iteration: int,
    max_iterations: int,
    interval_width: float,
    config: ElasticBandConfig,
) -> float:
    """Cosine-annealed step size, clamped to at least *config.epsilon*."""
    if max_iterations <= 1:
        cosine = 1.0
    else:
        cosine = 0.5 * (1.0 + math.cos(math.pi * (iteration - 1) / (max_iterations - 1)))
    return max(config.epsilon, config.base_step_fraction * interval_width * cosine)


def load_min_projection_value(concept_path: Path) -> float:
    """Load the stored minimum projection value and ensure it is negative."""
    value = -abs(float(np.load(concept_path / "min_projection_value.npy")))
    print(f"Loaded min_projection_value={value:+.4f} from {concept_path / 'min_projection_value.npy'}")
    if value == 0.0:
        raise ValueError(
            f"Minimum projection value must be non-zero: {concept_path / 'min_projection_value.npy'}"
        )
    return value


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------


def find_effective_minimum(
    runner: ElasticBandRunner,
    concept_dir: Path,
    concept_name: str,
    steering_vector: torch.Tensor,
    initial_min: float,
    config: ElasticBandConfig,
) -> dict:
    """Probe for the largest valid minimum strength by doubling from *initial_min*.

    Starting at ``initial_min`` (expected to be negative), the function checks
    whether the image at that strength is still within ``config.max_dreamsim_distance``
    of the reference. If so, it doubles the magnitude and tries again, up to
    ``config.max_doubling_steps`` times.

    Returns a dict with keys:
        - ``effective_minimum_value``: the accepted strength (0.0 if none passed)
        - ``search_minimum_value``: the value to use as ``a_min`` for the band search
        - ``doubling_attempts``: per-attempt trace list
    """
    attempts = []
    current = canonical_strength(initial_min)
    accepted = None

    for _ in range(config.max_doubling_steps + 1):
        distance = runner.reference_distance(concept_dir, concept_name, steering_vector, current)
        attempts.append({"strength": current, "dreamsim_to_reference": distance})
        print(f"Doubling probe: strength={current:+.4f}, dreamsim_distance={distance:.4f}, threshold = {config.max_dreamsim_distance:.4f}")
        if distance <= config.max_dreamsim_distance:
            accepted = current
            current = canonical_strength(current * 2.0)
        else:
            break

    search_minimum_value = accepted if accepted is not None else canonical_strength(initial_min)
    if accepted is None:
        accepted = 0.0

    return {
        "initial_min_projection_value": canonical_strength(initial_min),
        "effective_minimum_value": accepted,
        "search_minimum_value": search_minimum_value,
        "doubling_attempts": attempts,
    }


def elastic_band_search(
    runner: ElasticBandRunner,
    concept_dir: Path,
    concept_name: str,
    steering_vector: torch.Tensor,
    a_min: float,
    a_max: float,
    config: ElasticBandConfig,
) -> dict:
    """Adaptively redistribute control points on [a_min, a_max] for even perceptual spacing.

    Each iteration either:
    - **expands**: inserts a midpoint in the largest gap if it exceeds the target, or
    - **moves**: shifts interior points toward the larger of their two neighbouring gaps.

    Terminates when no point moves or ``config.maximum_number_of_iterations`` is reached.

    Returns a dict with keys:
        - ``stop_reason``: ``"no_point_moved"``, ``"max_iterations_reached"``, or
          ``"degenerate_interval"`` / ``"no_neighbor_gaps"``
        - ``final_control_points``: the last set of strength values
        - ``valid_control_points``: subset within ``config.max_dreamsim_distance``
        - ``reference_distances``: ``{strength_str: distance}`` for all final points
        - ``iterations``: per-iteration trace list
    """
    if math.isclose(a_min, a_max, abs_tol=config.epsilon):
        value = canonical_strength(a_max)
        distance = runner.reference_distance(concept_dir, concept_name, steering_vector, value)
        return {
            "stop_reason": "degenerate_interval",
            "iterations": [],
            "final_control_points": [value],
            "valid_control_points": [value],
            "reference_distances": {f"{value:+.6f}": distance},
        }
    if a_min >= a_max:
        raise ValueError(f"Expected a_min < a_max, got {a_min} >= {a_max}")

    control_points = [
        canonical_strength(v)
        for v in np.linspace(a_min, a_max, config.starting_number_of_points, dtype=np.float64).tolist()
    ]
    move_threshold = max(config.move_fraction * config.epsilon, config.min_meaningful_move)
    interval_width = abs(a_max - a_min)
    trace_iterations = []
    stop_reason = "max_iterations_reached"

    for iteration in range(1, config.maximum_number_of_iterations + 1):
        runner.generate_images(concept_dir, concept_name, steering_vector, control_points)

        reference_distances = [
            {
                "strength": value,
                "dreamsim_to_reference": runner.reference_distance(
                    concept_dir, concept_name, steering_vector, value
                ),
            }
            for value in control_points
        ]
        raw_gaps = []
        normalized_gaps = []
        for left, right in zip(control_points[:-1], control_points[1:]):
            gap = runner.pair_distance(concept_dir, concept_name, steering_vector, left, right)
            raw_gaps.append({"left": left, "right": right, "dreamsim_gap": gap})
            normalized_gaps.append(gap / config.target_gap)

        if not normalized_gaps:
            trace_iterations.append(
                {
                    "iteration": iteration,
                    "action": "stop",
                    "reason": "no_neighbor_gaps",
                    "control_points": list(control_points),
                    "reference_distances": reference_distances,
                    "neighbor_gaps": raw_gaps,
                    "normalized_neighbor_gaps": [],
                }
            )
            stop_reason = "no_neighbor_gaps"
            break

        largest_gap_index = int(np.argmax(normalized_gaps))
        if (
            normalized_gaps[largest_gap_index] > 1.0 + config.expand_threshold
            and len(control_points) < config.maximum_number_of_points
        ):
            midpoint = canonical_strength(
                0.5 * (control_points[largest_gap_index] + control_points[largest_gap_index + 1])
            )
            if midpoint not in control_points:
                trace_iterations.append(
                    {
                        "iteration": iteration,
                        "action": "expand",
                        "control_points_before": list(control_points),
                        "reference_distances": reference_distances,
                        "neighbor_gaps": raw_gaps,
                        "normalized_neighbor_gaps": normalized_gaps,
                        "largest_gap_index": largest_gap_index,
                        "inserted_midpoint": midpoint,
                    }
                )
                control_points = (
                    control_points[: largest_gap_index + 1]
                    + [midpoint]
                    + control_points[largest_gap_index + 1 :]
                )
                continue

        moved = False
        base_step = cosine_step(iteration, config.maximum_number_of_iterations, interval_width, config)
        updated_points = list(control_points)
        move_updates = []
        updated_from_left = [control_points[0]]

        for index in range(1, len(control_points) - 1):
            left_bound = updated_from_left[-1] + config.epsilon
            right_bound = control_points[index + 1] - config.epsilon
            if left_bound > right_bound:
                right_bound = left_bound

            left_gap = normalized_gaps[index - 1]
            right_gap = normalized_gaps[index]
            gap_imbalance = abs(left_gap - right_gap)
            max_local_gap = max(left_gap, right_gap)

            if (
                max_local_gap < config.min_normalized_gap_for_move
                or gap_imbalance < config.min_gap_imbalance_for_move
            ):
                current_value = canonical_strength(min(max(control_points[index], left_bound), right_bound))
                updated_points[index] = current_value
                updated_from_left.append(current_value)
                continue

            direction = -1.0 if left_gap > right_gap else 1.0
            step = base_step * (1.0 + config.lam * gap_imbalance)
            proposed_value = control_points[index] + direction * step
            new_value = canonical_strength(min(max(proposed_value, left_bound), right_bound))

            if abs(new_value - control_points[index]) >= move_threshold:
                move_updates.append(
                    {
                        "index": index,
                        "old_value": control_points[index],
                        "new_value": new_value,
                        "left_gap_normalized": left_gap,
                        "right_gap_normalized": right_gap,
                        "gap_imbalance": gap_imbalance,
                        "max_local_gap": max_local_gap,
                        "direction": "left" if direction < 0 else "right",
                        "step_size": step,
                    }
                )
                updated_points[index] = new_value
                moved = True
                updated_from_left.append(new_value)
            else:
                current_value = canonical_strength(min(max(control_points[index], left_bound), right_bound))
                updated_points[index] = current_value
                updated_from_left.append(current_value)

        updated_points[-1] = control_points[-1]
        trace_iterations.append(
            {
                "iteration": iteration,
                "action": "move" if moved else "stop",
                "reason": None if moved else "no_point_moved",
                "control_points_before": list(control_points),
                "control_points_after": list(updated_points),
                "reference_distances": reference_distances,
                "neighbor_gaps": raw_gaps,
                "normalized_neighbor_gaps": normalized_gaps,
                "base_step": base_step,
                "move_threshold": move_threshold,
                "updates": move_updates,
            }
        )
        control_points = updated_points
        if not moved:
            stop_reason = "no_point_moved"
            break

    valid_points = []
    final_reference_distances = {}
    for value in control_points:
        distance = runner.reference_distance(concept_dir, concept_name, steering_vector, value)
        final_reference_distances[f"{value:+.6f}"] = distance
        if distance <= config.max_dreamsim_distance:
            valid_points.append(canonical_strength(value))

    return {
        "stop_reason": stop_reason,
        "iterations": trace_iterations,
        "final_control_points": list(control_points),
        "valid_control_points": sorted(set(valid_points)),
        "reference_distances": final_reference_distances,
    }


"""
elastic_band_monotonic.py

Drop-in replacement for elastic_band_search that enforces perceptual
monotonicity in the final slider ordering.

Key insight
-----------
The original algorithm places control points by α value (raw strength)
and assumes DreamSim(α) is monotone in α.  It isn't.  Two separate
phenomena cause non-monotonicity:

  1. The diffusion model is stochastic / non-linear, so larger |α| does
     not always mean a larger perceptual change.
  2. DreamSim itself is not calibrated to be monotone in any single
     image-similarity axis.

The new algorithm:
  a) Still uses the elastic-band adaptive placement to get good coverage
     of the α range (unchanged).
  b) After placement, scores every control point with a *composite*
     perceptual metric (DreamSim + LPIPS + CLIP-dist + directional-sim).
  c) Sorts control points by that composite score rather than by α.
  d) Runs an isotonic regression pass to enforce strict monotonicity and
     flags / removes points that require a large correction.
  e) Optionally inserts *perceptual midpoints*: for any two consecutive
     slider positions whose perceptual gap is too large, binary-searches
     for an α that sits perceptually between them.
"""




# ---------------------------------------------------------------------------
# Extended config
# ---------------------------------------------------------------------------


@dataclass
class MonotonicBandConfig(ElasticBandConfig):
    """Extends ElasticBandConfig with monotonicity-enforcement parameters."""

    # ---- Composite metric weights (must sum to 1) ----
    w_dreamsim:    float = 0.35
    w_lpips:       float = 0.30
    w_clip:        float = 0.20
    w_dirsim:      float = 0.15

    # ---- Isotonic outlier removal ----
    # A control point is flagged as an outlier if the isotonic regression
    # must correct its score by more than this fraction of the total score range.
    isotonic_outlier_fraction: float = 0.15

    # ---- Perceptual gap filling ----
    # After sorting, if a consecutive pair has a composite-score gap larger
    # than this multiple of the median gap, try to fill it.
    gap_fill_threshold: float = 2.5

    # Maximum binary-search depth when filling a perceptual gap.
    gap_fill_max_depth: int = 6

    # ---- Minimum slider steps ----
    min_slider_steps: int = 4

    # ---- Score caching ----
    # Re-use scores already computed during elastic-band iterations.
    reuse_cached_scores: bool = True


# ---------------------------------------------------------------------------
# Composite scorer protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class CompositeScorer(Protocol):
    """Anything that can return a composite perceptual distance score."""

    def composite_distance(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        strength: float,
    ) -> float:
        """Return composite perceptual distance from the unsteered reference."""
        ...

    def pair_composite_distance(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        left: float,
        right: float,
    ) -> float:
        """Return composite perceptual distance between two steered images."""
        ...


# ---------------------------------------------------------------------------
# Default composite scorer that wraps an IntensityScorer + ElasticBandRunner
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Default composite scorer — complete rewrite fixing all signature/logic bugs
# ---------------------------------------------------------------------------


class DefaultCompositeScorer:
    """
    Wraps an IntensityScorer (from robust_intensity.py) and an
    ElasticBandRunner to expose the CompositeScorer protocol.

    Composite score for strength α (relative to the unsteered reference):

        score(α) = ( w_dreamsim * DreamSim(ref, img_α)
                   + w_lpips    * LPIPS(ref, img_α)
                   + w_clip     * CLIP_dist(ref, img_α)
                   + w_dirsim   * (1 - directional_sim(ref, img_α))
                   ) / (w_dreamsim + w_lpips + w_clip + w_dirsim)

    where ref = image generated at strength 0.
    """

    def __init__(
        self,
        runner,                     # ElasticBandRunner
        intensity_scorer,           # robust_intensity.IntensityScorer
        image_loader,               # Callable[[Path,str,Tensor,float], PIL.Image]
        config: "MonotonicBandConfig",
        text_direction=None,        # Optional[torch.Tensor]
        src_img_path: str = "models/flux2/vintage_car2.png",
    ):
        from PIL import Image as _Image

        self.runner           = runner
        self.scorer           = intensity_scorer
        self.image_loader     = image_loader
        self.config           = config
        self.text_direction   = text_direction
        self.src_img_path     = src_img_path
        self._cache: dict     = {}

        # Load source image once at construction time so every call
        # doesn't hit the filesystem.
        try:
            self._src_img = _Image.open(src_img_path).convert("RGB")
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"[DefaultCompositeScorer] src_img_path not found: {src_img_path!r}\n"
                f"  Pass the correct path to DefaultCompositeScorer(src_img_path=...)."
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _cache_key(self, *parts) -> tuple:
        return tuple(str(p) for p in parts)

    def _ref_img(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
    ):
        """Return (and cache) the unsteered reference image."""
        key = self._cache_key("ref", concept_dir, concept_name)
        if key not in self._cache:
            self._cache[key] = self.image_loader(
                concept_dir, concept_name, steering_vector, 0.0
            )
        return self._cache[key]

    def _img(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        strength: float,
    ):
        """Return (and cache) the steered image for *strength*."""
        key = self._cache_key("img", concept_dir, concept_name,
                              canonical_strength(strength))
        if key not in self._cache:
            self._cache[key] = self.image_loader(
                concept_dir, concept_name, steering_vector, strength
            )
        return self._cache[key]

    def _score_record(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        strength: float,
    ) -> dict:
        """Return (and cache) the full score dict comparing ref vs img_α."""
        key = self._cache_key("score", concept_dir, concept_name,
                              canonical_strength(strength))
        if key in self._cache:
            return self._cache[key]

        ref = self._ref_img(concept_dir, concept_name, steering_vector)
        img = self._img(concept_dir, concept_name, steering_vector, strength)
        rec = self.scorer.score_pair(
            ref_img    = ref,
            edited_img = img,
            src_img    = self._src_img,
            text_direction = self.text_direction,
        )
        self._cache[key] = rec
        return rec

    def _pair_score_record(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        left: float,
        right: float,
    ) -> dict:
        """Return (and cache) the full score dict comparing img_left vs img_right."""
        key = self._cache_key("pair_score", concept_dir, concept_name,
                              canonical_strength(left), canonical_strength(right))
        if key in self._cache:
            return self._cache[key]

        img_l = self._img(concept_dir, concept_name, steering_vector, left)
        img_r = self._img(concept_dir, concept_name, steering_vector, right)
        rec   = self.scorer.score_pair(
            ref_img    = img_l,
            edited_img = img_r,
            src_img    = self._src_img,
            text_direction = self.text_direction,
        )
        self._cache[key] = rec
        return rec

    def _composite_from_record(self, rec: dict) -> float:
        """Compute the normalised weighted composite from a score_pair record."""
        c  = self.config
        ds = rec.get("dreamsim_dist") or 0.0          # None-safe
        lp = rec.get("lpips_dist")    or 0.0
        cl = rec.get("clip_dist")     or 0.0
        dir_sim = rec.get("directional_sim")
        dr = (1.0 - dir_sim) if dir_sim is not None else cl

        total_w = c.w_dreamsim + c.w_lpips + c.w_clip + c.w_dirsim
        if total_w < 1e-8:
            raise ValueError(
                "[DefaultCompositeScorer] All metric weights are zero; "
                "check MonotonicBandConfig.w_* fields."
            )
        return (
            c.w_dreamsim * ds
            + c.w_lpips  * lp
            + c.w_clip   * cl
            + c.w_dirsim * dr
        ) / total_w

    # ------------------------------------------------------------------
    # Public CompositeScorer interface
    # ------------------------------------------------------------------

    def composite_distance(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        strength: float,
    ) -> float:
        """
        Composite perceptual distance between the reference (α=0) and
        the image at *strength*.

        Returns 0.0 when strength == 0 (by definition).
        """
        if math.isclose(strength, 0.0, abs_tol=1e-6):
            return 0.0
        rec = self._score_record(
            concept_dir, concept_name, steering_vector, strength
        )
        return self._composite_from_record(rec)

    def pair_composite_distance(
        self,
        concept_dir: Path,
        concept_name: str,
        steering_vector: torch.Tensor,
        left: float,
        right: float,
    ) -> float:
        """
        Composite perceptual distance between the images at *left* and
        *right* steering strengths.

        This is used by the elastic-band loop to measure gap size between
        neighbouring control points.
        """
        if math.isclose(left, right, abs_tol=1e-8):
            return 0.0

        rec = self._pair_score_record(
            concept_dir, concept_name, steering_vector, left, right
        )
        return self._composite_from_record(rec)


# ---------------------------------------------------------------------------
# Score table: strength → composite score
# ---------------------------------------------------------------------------


@dataclass
class ScoreTable:
    """Maps strength values to composite perceptual scores."""
    scores: dict[float, float] = field(default_factory=dict)   # canonical_strength → score

    def add(self, strength: float, score: float):
        self.scores[canonical_strength(strength)] = score

    def get(self, strength: float) -> Optional[float]:
        return self.scores.get(canonical_strength(strength))

    def sorted_by_score(self) -> list[tuple[float, float]]:
        """Return (strength, score) pairs sorted by ascending composite score."""
        return sorted(self.scores.items(), key=lambda kv: kv[1])


# ---------------------------------------------------------------------------
# Monotonicity enforcement via isotonic regression
# ---------------------------------------------------------------------------


def enforce_isotonic_monotonicity(
    strengths: list[float],
    scores: list[float],
    outlier_fraction: float = 0.15,
) -> tuple[list[float], list[float], list[float]]:
    """
    Given parallel lists of (strength, composite_score) already sorted by
    ascending score, fit an isotonic regression and remove points whose
    required correction exceeds `outlier_fraction` of the total score range.

    Returns
    -------
    clean_strengths : list[float]
    clean_scores    : list[float]   (isotonically fitted values)
    outlier_strengths : list[float]
    """
    if len(strengths) < 2:
        return list(strengths), list(scores), []

    arr_s = np.array(scores, dtype=np.float64)
    iso   = IsotonicRegression(increasing=True, out_of_bounds="clip")
    x     = np.arange(len(arr_s), dtype=np.float64)
    fitted = iso.fit_transform(x, arr_s)

    score_range   = arr_s.max() - arr_s.min() + 1e-8
    corrections   = np.abs(fitted - arr_s) / score_range
    outlier_mask  = corrections > outlier_fraction

    clean_s   = [s for s, m in zip(strengths, outlier_mask) if not m]
    clean_sc  = [float(fitted[i]) for i, m in enumerate(outlier_mask) if not m]
    outliers  = [s for s, m in zip(strengths, outlier_mask) if m]

    return clean_s, clean_sc, outliers


# ---------------------------------------------------------------------------
# Perceptual gap filling via binary search on composite score
# ---------------------------------------------------------------------------


def fill_perceptual_gap(
    left_strength:  float,
    right_strength: float,
    left_score:     float,
    right_score:    float,
    target_score:   float,
    runner:         ElasticBandRunner,
    scorer:         DefaultCompositeScorer,
    concept_dir:    Path,
    concept_name:   str,
    steering_vector: torch.Tensor,
    config:         MonotonicBandConfig,
    depth:          int = 0,
) -> Optional[tuple[float, float]]:
    """
    Binary-search for a strength whose composite score ≈ target_score,
    situated perceptually between left and right.

    The search is in *score space*: we want a strength α such that
        left_score < composite(α) < right_score
    and composite(α) ≈ target_score.

    Returns (strength, score) or None if no suitable point found.
    """
    if depth >= config.gap_fill_max_depth:
        return None

    # α midpoint in strength space
    mid_strength = canonical_strength(0.5 * (left_strength + right_strength))

    # Guard: avoid duplicating an existing point
    if math.isclose(mid_strength, left_strength,  abs_tol=config.epsilon) or \
       math.isclose(mid_strength, right_strength, abs_tol=config.epsilon):
        return None

    # Generate the image for mid_strength
    runner.generate_images(
        concept_dir, concept_name, steering_vector, [mid_strength]
    )
    mid_score = scorer.composite_distance(
        concept_dir, concept_name, steering_vector, mid_strength
    )

    # Accept if score is strictly between left and right scores
    if left_score < mid_score < right_score:
        return (mid_strength, mid_score)

    # Score is outside the bracket — recurse into the appropriate half
    if mid_score <= left_score:
        # mid is perceptually too close to left; search right half
        return fill_perceptual_gap(
            mid_strength, right_strength, mid_score, right_score,
            target_score, runner, scorer, concept_dir, concept_name,
            steering_vector, config, depth + 1,
        )
    else:
        # mid is perceptually too close to right; search left half
        return fill_perceptual_gap(
            left_strength, mid_strength, left_score, mid_score,
            target_score, runner, scorer, concept_dir, concept_name,
            steering_vector, config, depth + 1,
        )




def elastic_band_search_monotonic(
    runner:          ElasticBandRunner,
    scorer:          DefaultCompositeScorer,
    concept_dir:     Path,
    concept_name:    str,
    steering_vector: torch.Tensor,
    a_min:           float,
    a_max:           float,
    config:          MonotonicBandConfig,
) -> dict:
    """
    Full monotonic elastic-band search.

    Phase 1 — Adaptive placement (same as original elastic_band_search)
    -------------------------------------------------------------------
    Place control points on [a_min, a_max] so that consecutive images
    are roughly equidistant in composite-score space.

    Phase 2 — Score every control point
    ------------------------------------
    Compute composite perceptual score for every control point.

    Phase 3 — Sort by score, enforce isotonic monotonicity
    -------------------------------------------------------
    Re-order control points by ascending composite score (not by α).
    Remove isotonic outliers.

    Phase 4 — Fill perceptual gaps
    --------------------------------
    For any consecutive slider pair whose perceptual gap is anomalously
    large, binary-search for an α that sits perceptually between them.

    Phase 5 — Validity filter
    -------------------------
    Keep only points within config.max_dreamsim_distance of the reference.

    Returns
    -------
    dict with keys:
        stop_reason             : str
        final_control_points    : list[float]   raw α values (Phase 1 output)
        scored_points           : list[dict]    {strength, composite_score, ...}
        sorted_slider_strengths : list[float]   Phase-3+4 output (use this!)
        sorted_slider_scores    : list[float]   corresponding composite scores
        valid_control_points    : list[float]   within dreamsim threshold
        outliers_removed        : list[float]   strengths dropped in Phase 3
        reference_distances     : dict
        iterations              : list[dict]    elastic-band trace
    """
    # ------------------------------------------------------------------
    # Degenerate case
    # ------------------------------------------------------------------
    print(scorer.pair_composite_distance)
    print(scorer.__class__)
    import inspect
    print(inspect.signature(scorer.pair_composite_distance))

    print(config)
    if math.isclose(a_min, a_max, abs_tol=config.epsilon):
        value    = canonical_strength(a_max)
        distance = runner.reference_distance(concept_dir, concept_name, steering_vector, value)
        score    = scorer.composite_distance(concept_dir, concept_name, steering_vector, value)
        return {
            "stop_reason":             "degenerate_interval",
            "iterations":              [],
            "final_control_points":    [value],
            "scored_points":           [{"strength": value, "composite_score": score}],
            "sorted_slider_strengths": [value],
            "sorted_slider_scores":    [score],
            "valid_control_points":    [value],
            "outliers_removed":        [],
            "reference_distances":     {f"{value:+.6f}": distance},
        }

    if a_min >= a_max:
        raise ValueError(f"Expected a_min < a_max, got {a_min=} >= {a_max=}")

    # ------------------------------------------------------------------
    # Phase 1: Adaptive elastic-band placement
    # ------------------------------------------------------------------
    print(f"\n[Phase 1] Adaptive placement on [{a_min}, {a_max}]")

    control_points = [
        canonical_strength(v)
        for v in np.linspace(
            a_min, a_max, config.starting_number_of_points, dtype=np.float64
        ).tolist()
    ]
    move_threshold = max(config.move_fraction * config.epsilon, config.min_meaningful_move)
    interval_width = abs(a_max - a_min)
    trace_iterations = []
    stop_reason = "max_iterations_reached"

    for iteration in range(1, config.maximum_number_of_iterations + 1):
        runner.generate_images(concept_dir, concept_name, steering_vector, control_points)

        # ---- Reference distances (for validity, not for ordering) ----
        reference_distances_iter = [
            {
                "strength": v,
                "dreamsim_to_reference": runner.reference_distance(
                    concept_dir, concept_name, steering_vector, v
                ),
            }
            for v in control_points
        ]

        # ---- Composite pair gaps (replaces raw DreamSim pair gaps) ----
        raw_gaps        = []
        normalized_gaps = []
        for left, right in zip(control_points[:-1], control_points[1:]):
            # Use composite pair distance so elastic band works in composite space

            gap = scorer.pair_composite_distance(
                concept_dir, concept_name, steering_vector, left, right)
            raw_gaps.append({"left": left, "right": right, "composite_gap": gap})
            normalized_gaps.append(gap / max(config.target_gap, 1e-8))

        if not normalized_gaps:
            trace_iterations.append({
                "iteration": iteration, "action": "stop",
                "reason": "no_neighbor_gaps",
                "control_points": list(control_points),
            })
            stop_reason = "no_neighbor_gaps"
            break

        largest_gap_index = int(np.argmax(normalized_gaps))

        # ---- Expand ----
        if (
            normalized_gaps[largest_gap_index] > 1.0 + config.expand_threshold
            and len(control_points) < config.maximum_number_of_points
        ):
            midpoint = canonical_strength(
                0.5 * (control_points[largest_gap_index]
                       + control_points[largest_gap_index + 1])
            )
            if midpoint not in control_points:
                trace_iterations.append({
                    "iteration":             iteration,
                    "action":                "expand",
                    "control_points_before": list(control_points),
                    "neighbor_gaps":         raw_gaps,
                    "normalized_gaps":       normalized_gaps,
                    "inserted_midpoint":     midpoint,
                })
                control_points = (
                    control_points[: largest_gap_index + 1]
                    + [midpoint]
                    + control_points[largest_gap_index + 1:]
                )
                continue

        # ---- Move ----
        moved          = False
        base_step      = cosine_step(
            iteration, config.maximum_number_of_iterations, interval_width, config
        )
        updated_points = list(control_points)
        move_updates   = []
        updated_from_left = [control_points[0]]

        for index in range(1, len(control_points) - 1):
            left_bound  = updated_from_left[-1] + config.epsilon
            right_bound = control_points[index + 1] - config.epsilon
            if left_bound > right_bound:
                right_bound = left_bound

            left_gap      = normalized_gaps[index - 1]
            right_gap     = normalized_gaps[index]
            gap_imbalance = abs(left_gap - right_gap)
            max_local_gap = max(left_gap, right_gap)

            if (
                max_local_gap  < config.min_normalized_gap_for_move
                or gap_imbalance < config.min_gap_imbalance_for_move
            ):
                current_value = canonical_strength(
                    min(max(control_points[index], left_bound), right_bound)
                )
                updated_points[index] = current_value
                updated_from_left.append(current_value)
                continue

            direction    = -1.0 if left_gap > right_gap else 1.0
            step         = base_step * (1.0 + config.lam * gap_imbalance)
            proposed     = control_points[index] + direction * step
            new_value    = canonical_strength(
                min(max(proposed, left_bound), right_bound)
            )

            if abs(new_value - control_points[index]) >= move_threshold:
                move_updates.append({
                    "index":              index,
                    "old_value":          control_points[index],
                    "new_value":          new_value,
                    "left_gap_norm":      left_gap,
                    "right_gap_norm":     right_gap,
                    "gap_imbalance":      gap_imbalance,
                    "direction":          "left" if direction < 0 else "right",
                })
                updated_points[index] = new_value
                moved = True
                updated_from_left.append(new_value)
            else:
                current_value = canonical_strength(
                    min(max(control_points[index], left_bound), right_bound)
                )
                updated_points[index] = current_value
                updated_from_left.append(current_value)

        updated_points[-1] = control_points[-1]
        trace_iterations.append({
            "iteration":             iteration,
            "action":                "move" if moved else "stop",
            "reason":                None if moved else "no_point_moved",
            "control_points_before": list(control_points),
            "control_points_after":  list(updated_points),
            "neighbor_gaps":         raw_gaps,
            "normalized_gaps":       normalized_gaps,
            "base_step":             base_step,
            "updates":               move_updates,
        })
        control_points = updated_points

        if not moved:
            stop_reason = "no_point_moved"
            break

    final_control_points = list(control_points)
    print(f"[Phase 1] Done. {len(final_control_points)} control points. "
          f"stop_reason={stop_reason}")

    # ------------------------------------------------------------------
    # Phase 2: Score every control point
    # ------------------------------------------------------------------
    print(f"\n[Phase 2] Scoring {len(final_control_points)} control points …")

    runner.generate_images(
        concept_dir, concept_name, steering_vector, final_control_points
    )

    score_table = ScoreTable()
    final_reference_distances: dict[str, float] = {}
    scored_points: list[dict] = []

    for strength in final_control_points:
        ref_dist = runner.reference_distance(
            concept_dir, concept_name, steering_vector, strength
        )
        comp_score = scorer.composite_distance(
            concept_dir, concept_name, steering_vector, strength
        )
        score_table.add(strength, comp_score)
        final_reference_distances[f"{strength:+.6f}"] = ref_dist

        # Grab individual sub-scores for the record
        sub_rec = scorer._score_record(
            concept_dir, concept_name, steering_vector, strength
        ) if not math.isclose(strength, 0.0, abs_tol=1e-6) else {}

        scored_points.append({
            "strength":         strength,
            "composite_score":  comp_score,
            "dreamsim_dist":    sub_rec.get("dreamsim_dist"),
            "lpips_dist":       sub_rec.get("lpips_dist"),
            "clip_dist":        sub_rec.get("clip_dist"),
            "directional_sim":  sub_rec.get("directional_sim"),
            "dreamsim_ref":     ref_dist,
        })
        print(f"  α={strength:+.4f}  composite={comp_score:.4f}  "
              f"dreamsim_ref={ref_dist:.4f}")

    # ------------------------------------------------------------------
    # Phase 3: Sort by composite score + isotonic monotonicity
    # ------------------------------------------------------------------
    print(f"\n[Phase 3] Sorting by composite score and enforcing monotonicity …")

    sorted_pairs = score_table.sorted_by_score()           # (strength, score)
    sorted_strengths_raw = [p[0] for p in sorted_pairs]
    sorted_scores_raw    = [p[1] for p in sorted_pairs]

    print(f"  Score-sorted strengths: {sorted_strengths_raw}")
    print(f"  Score-sorted scores   : {[f'{s:.4f}' for s in sorted_scores_raw]}")

    clean_strengths, clean_scores, outliers = enforce_isotonic_monotonicity(
        sorted_strengths_raw,
        sorted_scores_raw,
        outlier_fraction=config.isotonic_outlier_fraction,
    )

    print(f"  After isotonic filter : {clean_strengths}")
    print(f"  Outliers removed      : {outliers}")

    # ------------------------------------------------------------------
    # Phase 4: Fill large perceptual gaps
    # ------------------------------------------------------------------
    print(f"\n[Phase 4] Checking for large perceptual gaps to fill …")

    if len(clean_scores) >= 2:
        gaps    = np.diff(clean_scores)
        median_gap = float(np.median(gaps)) if len(gaps) > 0 else 0.0
        threshold  = config.gap_fill_threshold * max(median_gap, 1e-6)

        filled_strengths = [clean_strengths[0]]
        filled_scores    = [clean_scores[0]]

        for i in range(len(clean_strengths) - 1):
            gap = clean_scores[i + 1] - clean_scores[i]
            if gap > threshold:
                target_score = 0.5 * (clean_scores[i] + clean_scores[i + 1])
                print(f"  Gap {gap:.4f} > threshold {threshold:.4f} between "
                      f"α={clean_strengths[i]:+.4f} and α={clean_strengths[i+1]:+.4f}. "
                      f"Searching for fill point …")

                result = fill_perceptual_gap(
                    left_strength  = clean_strengths[i],
                    right_strength = clean_strengths[i + 1],
                    left_score     = clean_scores[i],
                    right_score    = clean_scores[i + 1],
                    target_score   = target_score,
                    runner         = runner,
                    scorer         = scorer,
                    concept_dir    = concept_dir,
                    concept_name   = concept_name,
                    steering_vector = steering_vector,
                    config         = config,
                )
                if result is not None:
                    fill_strength, fill_score = result
                    print(f"    → Inserted fill point α={fill_strength:+.4f}, "
                          f"score={fill_score:.4f}")
                    filled_strengths.append(fill_strength)
                    filled_scores.append(fill_score)
                    # Update reference distances
                    ref_dist = runner.reference_distance(
                        concept_dir, concept_name, steering_vector, fill_strength
                    )
                    final_reference_distances[f"{fill_strength:+.6f}"] = ref_dist
                else:
                    print(f"    → No suitable fill point found.")

            filled_strengths.append(clean_strengths[i + 1])
            filled_scores.append(clean_scores[i + 1])

        clean_strengths = filled_strengths
        clean_scores    = filled_scores

    # ------------------------------------------------------------------
    # Phase 5: Validity filter (dreamsim to reference)
    # ------------------------------------------------------------------
    print(f"\n[Phase 5] Validity filter (max_dreamsim_distance="
          f"{config.max_dreamsim_distance}) …")

    valid_slider_strengths = []
    valid_slider_scores    = []

    for strength, score in zip(clean_strengths, clean_scores):
        key = f"{strength:+.6f}"
        ref_dist = final_reference_distances.get(key)
        if ref_dist is None:
            ref_dist = runner.reference_distance(
                concept_dir, concept_name, steering_vector, strength
            )
            final_reference_distances[key] = ref_dist

        if ref_dist <= config.max_dreamsim_distance:
            valid_slider_strengths.append(strength)
            valid_slider_scores.append(score)
        else:
            print(f"  Dropped α={strength:+.4f}: dreamsim_ref={ref_dist:.4f} "
                  f"> {config.max_dreamsim_distance}")

    print(f"\n[Done] Final slider has {len(valid_slider_strengths)} steps.")
    print(f"  Slider strengths (ordered by composite score): {valid_slider_strengths}")
    print(f"  Slider scores                                : "
          f"{[f'{s:.4f}' for s in valid_slider_scores]}")

    return {
        "stop_reason":             stop_reason,
        "iterations":              trace_iterations,
        "final_control_points":    final_control_points,
        "scored_points":           scored_points,
        "sorted_slider_strengths": valid_slider_strengths,
        "sorted_slider_scores":    valid_slider_scores,
        "valid_control_points":    sorted(set(
            canonical_strength(s) for s in valid_slider_strengths
        )),
        "outliers_removed":        outliers,
        "reference_distances":     final_reference_distances,
    }


def summarize_valid_range(valid_control_points: list[float]) -> dict:
    """Extract the ``[minimum, 0.0]`` valid range from the search result.

    Raises ``RuntimeError`` if the result is degenerate (no valid range found or
    parameters were too strict).
    """
    unique = sorted(set(canonical_strength(v) for v in valid_control_points))
    if 0.0 not in unique:
        raise RuntimeError("Expected 0.0 to remain a valid control point, but it was not valid.")
    if unique == [0.0]:
        raise RuntimeError(
            "No valid steering range found — parameters may be too strict. "
            "Try increasing max_dreamsim_distance or max_doubling_steps."
        )
    return {
        "minimum_valid_value": unique[0],
        "maximum_valid_value": 0.0,
    }
