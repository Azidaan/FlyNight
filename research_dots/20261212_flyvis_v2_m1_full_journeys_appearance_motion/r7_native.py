"""Object memory and assignment for the independent M1 tracker."""
from dataclasses import dataclass, replace
from math import hypot, isfinite, log
from typing import Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Detection:
    raw: int
    box: Box
    confidence: float
    category: int


@dataclass(frozen=True)
class Settings:
    birth_confidence: float = 0.35
    observation_confidence: float = 0.10
    confirmation_hits: int = 2
    age_without_appearance: float = 0.30
    lost_timeout: float = 1.0
    appearance_limit: float = 0.22
    appearance_margin: float = 0.07
    visual_weight: float = 0.12
    miss_cost: float = 0.80


@dataclass(frozen=True)
class ObjectMemory:
    number: int
    category: int
    box: Box
    last_seen: float
    hits: int
    phase: str
    appearance: tuple[float, ...] | None = None


@dataclass(frozen=True)
class Motion:
    reason: str
    direction: tuple[float, float] | None = None
    background_px: tuple[float, float] | None = None
    cells: int = 0


class Vision(Protocol):
    origin: str

    def reset(self) -> None: ...
    def advance(self, image: np.ndarray, seconds: float, active_boxes: tuple[Box, ...]) -> object | None: ...
    def region(self, snapshot: object, prior: Box, current: Box,
               active_boxes: tuple[Box, ...]) -> Motion: ...


def box_shape(box: Box) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def iou(a: Box, b: Box) -> float:
    area = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    area *= max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return area / (area_a + area_b - area)


def descriptor(image: np.ndarray, box: Box) -> tuple[float, ...] | None:
    cx, cy, width, height = box_shape(box)
    h, w = image.shape[:2]
    x0, x1 = max(0, int(cx - width / 4)), min(w, int(cx + width / 4))
    y0, y1 = max(0, int(cy - height / 4)), min(h, int(cy + height / 4))
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    patch = image[y0:y1, x0:x1]
    result = []
    for channel in range(3):
        hist = np.bincount((patch[:, :, channel] >> 5).ravel(), minlength=8)
        result.extend(hist / (3 * patch.shape[0] * patch.shape[1]))
    return tuple(result)


def appearance_distance(a, b) -> float | None:
    if a is None or b is None:
        return None
    return sum(abs(x - y) for x, y in zip(a, b)) / 2


def geometry(track: ObjectMemory, detection: Detection, t: float) -> float | None:
    if track.category != detection.category:
        return None
    x, y, w, h = box_shape(track.box)
    nx, ny, nw, nh = box_shape(detection.box)
    size = abs(log(nw / w)) + abs(log(nh / h))
    age = t - track.last_seen
    scale = max(8.0, hypot(w, h)) * (0.50 + min(age, 1.0) * 0.80)
    center = hypot(nx - x, ny - y) / scale
    if center > 1.0 or size > 1.05:
        return None
    return 0.43 * center + 0.20 * size + 0.20 * (1.0 - iou(track.box, detection.box))


def unique_appearance(distances, row: int, column: int, settings: Settings) -> bool:
    selected = distances[row, column]
    if selected > settings.appearance_limit:
        return False
    competitors = np.concatenate((np.delete(distances[row, :], column),
                                  np.delete(distances[:, column], row)))
    return competitors.size == 0 or np.min(competitors) - selected >= settings.appearance_margin


def motion_term(motion: Motion, prior: Box, current: Box,
                weight: float) -> tuple[float, str]:
    if motion.direction is None or motion.background_px is None:
        return 0.0, motion.reason
    if motion.cells < 8:
        return 0.0, "insufficient_support"
    if not all(map(isfinite, (*motion.direction, *motion.background_px))):
        raise ValueError("Vision supplied a nonfinite calibrated vector")
    px, py, _, _ = box_shape(prior)
    cx, cy, _, _ = box_shape(current)
    dx = cx - px - motion.background_px[0]
    dy = cy - py - motion.background_px[1]
    norm = hypot(dx, dy)
    flow_norm = hypot(*motion.direction)
    if norm < 1.0 or flow_norm < 1e-8:
        return 0.0, "no_comparable_displacement"
    alignment = (dx * motion.direction[0] + dy * motion.direction[1]) / (norm * flow_norm)
    return -weight * max(-1.0, min(1.0, alignment)), "admitted"


class M1:
    def __init__(self, vision: Vision | None = None, settings: Settings = Settings()):
        self.vision = vision
        self.settings = settings
        self.reset()

    def reset(self) -> None:
        self.objects: dict[int, ObjectMemory] = {}
        self.next_number = 1
        self.last_time: float | None = None
        if self.vision is not None:
            self.vision.reset()

    def step(self, image: np.ndarray, seconds: float, detections: list[Detection]) -> dict:
        if not isfinite(seconds) or (self.last_time is not None and seconds <= self.last_time):
            raise ValueError("Frame times must be finite and strictly increasing")
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError("Expected a nonempty uint8 BGR image")
        if len({d.raw for d in detections}) != len(detections):
            raise ValueError("Raw observation keys must be unique within a frame")
        for d in detections:
            if (not all(map(isfinite, (*d.box, d.confidence)))
                    or d.box[2] <= d.box[0] or d.box[3] <= d.box[1]
                    or not 0 <= d.confidence <= 1):
                raise ValueError(f"Invalid observation at raw key {d.raw}")

        settings = self.settings
        prior_time = self.last_time
        active_boxes = tuple(d.box for d in detections if d.confidence >= settings.observation_confidence)
        snapshot = None if self.vision is None else self.vision.advance(image, seconds, active_boxes)
        self.last_time = seconds
        phase_changes = []
        for number, track in tuple(self.objects.items()):
            age = seconds - track.last_seen
            if age > settings.lost_timeout:
                phase_changes.append((number, track.phase, "closed", "expired"))
                del self.objects[number]
            elif track.phase == "tentative" and age > settings.age_without_appearance:
                phase_changes.append((number, track.phase, "closed", "unconfirmed_gap"))
                del self.objects[number]

        candidates = sorted((d for d in detections if d.confidence >= settings.observation_confidence),
                            key=lambda d: d.raw)
        tracks = sorted(self.objects.values(), key=lambda track: track.number)
        patches = [descriptor(image, d.box) for d in candidates]
        cost = np.full((len(tracks), len(candidates) + len(tracks)), np.inf)
        distances = np.full((len(tracks), len(candidates)), np.inf)
        base_costs = {}
        for i, track in enumerate(tracks):
            cost[i, len(candidates) + i] = settings.miss_cost
            for j, d in enumerate(candidates):
                base = geometry(track, d, seconds)
                if base is None or (track.phase == "tentative"
                                     and d.confidence < settings.birth_confidence):
                    continue
                base_costs[i, j] = base
                distance = appearance_distance(track.appearance, patches[j])
                if distance is not None:
                    distances[i, j] = distance

        edges = {}
        for (i, j), base in base_costs.items():
            track, d = tracks[i], candidates[j]
            age = seconds - track.last_seen
            if age > settings.age_without_appearance and not unique_appearance(
                    distances, i, j, settings):
                continue
            distance = distances[i, j]
            memory = 0.30 * distance if isfinite(distance) else 0.0
            correction = 0.0
            if self.vision is None:
                reason = "control_without_core"
            elif snapshot is None:
                reason = "no_field"
            elif track.last_seen != prior_time:
                reason = "no_previous_observation"
            else:
                motion = self.vision.region(snapshot, track.box, d.box, active_boxes)
                correction, reason = motion_term(motion, track.box, d.box, settings.visual_weight)
            value = max(0.0, base + memory + correction)
            cost[i, j] = value
            edges[i, j] = {"id": track.number, "raw": d.raw, "base": base,
                           "appearance_cost": memory, "visual_cost": correction,
                           "visual_status": reason, "total": value, "selected": False}

        rows, columns = linear_sum_assignment(cost)
        used = set()
        published = []
        matches = []
        for i, j in zip(rows, columns):
            track = tracks[i]
            if j >= len(candidates):
                if track.phase == "tentative":
                    del self.objects[track.number]
                    phase_changes.append((track.number, "tentative", "closed", "unconfirmed"))
                elif track.phase != "lost":
                    self.objects[track.number] = replace(track, phase="lost")
                    phase_changes.append((track.number, track.phase, "lost", "unobserved"))
                continue

            d = candidates[j]
            used.add(j)
            edge = edges[i, j]
            edge["selected"] = True
            hits = track.hits + 1
            phase = "visible" if hits >= settings.confirmation_hits else "tentative"
            current = replace(track, box=d.box, last_seen=seconds, hits=hits, phase=phase)
            appearance = self._reliable_descriptor(d, candidates, patches[j])
            if appearance is not None:
                memory_distance = appearance_distance(track.appearance, appearance)
                if track.appearance is None or (
                        track.phase != "lost" and memory_distance <= settings.appearance_limit):
                    current = replace(current, appearance=appearance)
            self.objects[track.number] = current
            matches.append({"id": track.number, "raw": d.raw})
            if phase != track.phase:
                phase_changes.append((track.number, track.phase, phase, "matched"))
            if current.phase == "visible":
                published.append(self._publication(current, d))

        for j, d in enumerate(candidates):
            if j in used or d.confidence < settings.birth_confidence:
                continue
            number = self.next_number
            self.next_number += 1
            appearance = self._reliable_descriptor(d, candidates, patches[j])
            self.objects[number] = ObjectMemory(number, d.category, d.box, seconds, 1,
                                                "tentative", appearance)
            phase_changes.append((number, "absent", "tentative", "unmatched_detection"))
            matches.append({"id": number, "raw": d.raw})

        return {"time": seconds, "published": published, "matches": matches,
                "transitions": phase_changes, "field": snapshot is not None,
                "origin": None if self.vision is None else self.vision.origin,
                "edges": list(edges.values())}

    def _reliable_descriptor(self, d: Detection, candidates, patch):
        if d.confidence < self.settings.birth_confidence:
            return None
        if any(other.raw != d.raw and iou(d.box, other.box) >= 0.30 for other in candidates):
            return None
        return patch

    @staticmethod
    def _publication(track: ObjectMemory, d: Detection) -> dict:
        return {"id": track.number, "raw": d.raw, "box": d.box,
                "confidence": d.confidence, "class_id": d.category}

