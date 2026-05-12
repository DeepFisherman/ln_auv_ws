import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


Vec3 = Tuple[float, float, float]


class WaypointPathGenerator:
    """Generate constrained waypoints and smooth spline path samples.

    Path modes:
        - spline10: constrained 10-waypoint generation + cubic B-spline samples
        - line/circle: legacy placeholders kept for compatibility
    """

    def __init__(
        self,
        path_type: str = 'spline10',
        depth: float = -60.0,
        num_points: int = 10,
        line_step: float = 2.0,
        circle_radius: float = 6.0,
        min_depth: float = -65.0,
        max_depth: float = -55.0,
        min_horizontal_step: float = 5.0,
        max_horizontal_step: float = 8.0,
        max_climb_angle_deg: float = 15.0,
        max_heading_delta_deg: float = 55.0,
        min_waypoint_spacing: float = 3.5,
        spline_samples_per_segment: int = 10,
        default_seed: Optional[int] = None,
    ) -> None:
        self.path_type = path_type
        self.depth = float(depth)
        self.num_points = max(2, int(num_points))
        self.line_step = max(0.2, float(line_step))
        self.circle_radius = max(0.5, float(circle_radius))

        self.min_depth = float(min(min_depth, max_depth))
        self.max_depth = float(max(min_depth, max_depth))
        self.min_horizontal_step = max(0.2, float(min_horizontal_step))
        self.max_horizontal_step = max(self.min_horizontal_step, float(max_horizontal_step))
        self.max_climb_angle_deg = max(0.1, float(max_climb_angle_deg))
        self.max_heading_delta_deg = max(1.0, float(max_heading_delta_deg))
        self.min_waypoint_spacing = max(0.0, float(min_waypoint_spacing))
        self.spline_samples_per_segment = max(2, int(spline_samples_per_segment))

        self._default_seed = default_seed
        self._rng = random.Random(default_seed)

        self._waypoints: List[Vec3] = []
        self._spline_points: List[Vec3] = []
        self._targets: List[Vec3] = []
        self._index = 0
        self._completed = False

    @property
    def index(self) -> int:
        return self._index

    @property
    def size(self) -> int:
        return len(self._targets)

    @property
    def waypoint_count(self) -> int:
        return len(self._waypoints)

    @property
    def spline_size(self) -> int:
        return len(self._spline_points)

    @property
    def completed(self) -> bool:
        return self._completed

    def reset(self, start_position: Sequence[float], seed: Optional[int] = None) -> None:
        rng = self._rng if seed is None else random.Random(int(seed))

        sx, sy, sz = start_position
        if self.path_type == 'spline10':
            self._waypoints = self._build_constrained_waypoints(rng, (float(sx), float(sy), float(sz)))
            self._spline_points = self._build_cubic_bspline_samples(self._waypoints)
        elif self.path_type == 'circle':
            self._waypoints = self._build_circle(sx, sy)
            self._spline_points = list(self._waypoints)
        else:
            self._waypoints = self._build_line(sx, sy)
            self._spline_points = list(self._waypoints)

        self._targets = list(self._spline_points or self._waypoints)
        self._index = 0
        self._completed = False

    def set_waypoints(self, waypoints: List[Sequence[float]]) -> None:
        if not waypoints:
            return
        self._waypoints = [
            (float(p[0]), float(p[1]), float(p[2])) for p in waypoints
        ]
        self._spline_points = self._build_cubic_bspline_samples(self._waypoints)
        self._targets = list(self._spline_points or self._waypoints)
        self._index = 0
        self._completed = False

    def get_waypoints(self) -> List[Vec3]:
        return list(self._waypoints)

    def get_spline_points(self) -> List[Vec3]:
        return list(self._spline_points)

    def get_path_payload(self) -> Dict[str, Any]:
        return {
            'path_type': self.path_type,
            'waypoints': [[float(x), float(y), float(z)] for x, y, z in self._waypoints],
            'spline_points': [[float(x), float(y), float(z)] for x, y, z in self._spline_points],
            'tracking_points': [[float(x), float(y), float(z)] for x, y, z in self._targets],
        }

    def build_dispatch_payload(self, target: str) -> Dict[str, Any]:
        return {
            'target': str(target),
            'ready': True,
            'deployed': False,
            'data': self.get_path_payload(),
        }

    def current_target(self) -> Vec3:
        if not self._targets:
            return (0.0, 0.0, self.depth)
        return self._targets[self._index]

    def maybe_advance(self, position: Sequence[float], tolerance: float) -> bool:
        if not self._targets or self._completed:
            return False
        tol = max(0.0, float(tolerance))
        px = float(position[0])
        py = float(position[1])
        pz = float(position[2])

        furthest_reached = -1
        for idx in range(self._index, len(self._targets)):
            tx, ty, tz = self._targets[idx]
            dx = tx - px
            dy = ty - py
            dz = tz - pz
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist <= tol:
                furthest_reached = idx

        if furthest_reached < self._index:
            return False

        last_idx = len(self._targets) - 1
        if furthest_reached >= last_idx:
            self._index = last_idx
            self._completed = True
            return True

        # Move target to the first unreached point after the furthest point in tolerance.
        self._index = furthest_reached + 1
        return True

    def complete_if_close_to_last(self, position: Sequence[float], tolerance: float) -> bool:
        """Mark path as completed when vehicle is close to final tracking point.

        This provides a robust terminal condition when the controller reaches
        the end region without stepping through every intermediate sample.
        """
        if not self._targets or self._completed:
            return False

        last_idx = len(self._targets) - 1
        tx, ty, tz = self._targets[last_idx]
        dx = tx - float(position[0])
        dy = ty - float(position[1])
        dz = tz - float(position[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        if dist > max(0.0, float(tolerance)):
            return False

        self._index = last_idx
        self._completed = True
        return True

    def _clamp_depth(self, z: float) -> float:
        return max(self.min_depth, min(self.max_depth, float(z)))

    def _build_constrained_waypoints(self, rng: random.Random, start_position: Vec3) -> List[Vec3]:
        sx, sy, sz = start_position
        points: List[Vec3] = [
            (sx, sy, self._clamp_depth(sz)),
            (sx + self.min_horizontal_step, sy, self._clamp_depth(sz)),
        ]

        # Only the first two points are fixed to align the initial path with the
        # robot heading. Point 2 and all later waypoints use the normal random
        # constrained generation below.
        heading = 0.0
        max_pitch_tan = math.tan(math.radians(self.max_climb_angle_deg))

        while len(points) < self.num_points:
            prev = points[-1]
            accepted = False

            for _ in range(120):
                heading_try = heading + math.radians(rng.uniform(-self.max_heading_delta_deg, self.max_heading_delta_deg))
                horiz = rng.uniform(self.min_horizontal_step, self.max_horizontal_step)

                dx = horiz * math.cos(heading_try)
                dy = horiz * math.sin(heading_try)

                dz_abs_max = max_pitch_tan * horiz
                dz = rng.uniform(-dz_abs_max, dz_abs_max)

                candidate = (
                    prev[0] + dx,
                    prev[1] + dy,
                    self._clamp_depth(prev[2] + dz),
                )

                if self._is_well_spaced(candidate, points):
                    points.append(candidate)
                    heading = heading_try
                    accepted = True
                    break

            if accepted:
                continue

            # Deterministic fallback to avoid generation failure in tight scenes.
            heading += math.radians(30.0)
            fallback_step = 0.5 * (self.min_horizontal_step + self.max_horizontal_step)
            fx = prev[0] + fallback_step * math.cos(heading)
            fy = prev[1] + fallback_step * math.sin(heading)
            fz = self._clamp_depth(prev[2])
            points.append((fx, fy, fz))

        return points

    def _is_well_spaced(self, candidate: Vec3, existing: Sequence[Vec3]) -> bool:
        if self.min_waypoint_spacing <= 0.0:
            return True
        cx, cy, cz = candidate
        for px, py, pz in existing:
            if math.dist((cx, cy, cz), (px, py, pz)) < self.min_waypoint_spacing:
                return False
        return True

    def _build_cubic_bspline_samples(self, waypoints: Sequence[Vec3]) -> List[Vec3]:
        if len(waypoints) <= 1:
            return list(waypoints)
        if len(waypoints) < 4:
            return list(waypoints)

        controls: List[Vec3] = [waypoints[0], waypoints[0]] + list(waypoints) + [waypoints[-1], waypoints[-1]]
        samples: List[Vec3] = [waypoints[0]]

        for i in range(len(waypoints) - 1):
            p0 = controls[i]
            p1 = controls[i + 1]
            p2 = controls[i + 2]
            p3 = controls[i + 3]

            # Sample t in (0, 1] so each segment endpoint comes from spline evaluation.
            # This avoids appending a final straight segment to force the last waypoint.
            for k in range(1, self.spline_samples_per_segment + 1):
                t = float(k) / float(self.spline_samples_per_segment)
                q = self._eval_cubic_bspline_point(p0, p1, p2, p3, t)
                if math.dist(samples[-1], q) > 1e-6:
                    samples.append(q)

        return samples

    def _eval_cubic_bspline_point(self, p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: float) -> Vec3:
        t = max(0.0, min(1.0, float(t)))
        t2 = t * t
        t3 = t2 * t

        b0 = (-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0
        b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
        b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
        b3 = t3 / 6.0

        x = b0 * p0[0] + b1 * p1[0] + b2 * p2[0] + b3 * p3[0]
        y = b0 * p0[1] + b1 * p1[1] + b2 * p2[1] + b3 * p3[1]
        z = b0 * p0[2] + b1 * p1[2] + b2 * p2[2] + b3 * p3[2]
        return (float(x), float(y), float(z))

    def _build_line(self, sx: float, sy: float) -> List[Vec3]:
        points: List[Vec3] = []
        for i in range(self.num_points):
            points.append((sx + i * self.line_step, sy, self._clamp_depth(self.depth)))
        return points

    def _build_circle(self, sx: float, sy: float) -> List[Vec3]:
        points: List[Vec3] = []
        for i in range(self.num_points):
            theta = 2.0 * math.pi * i / float(self.num_points)
            x = sx + self.circle_radius * math.cos(theta)
            y = sy + self.circle_radius * math.sin(theta)
            points.append((x, y, self._clamp_depth(self.depth)))
        return points
