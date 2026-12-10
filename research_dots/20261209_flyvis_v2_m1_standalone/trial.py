"""Deterministic engineering examples, with no claims about real vision quality."""
import numpy as np

from tracker import Detection, M1, Motion, box_shape


def detection(raw, x, y, width=24, height=20, confidence=0.9):
    return Detection(raw, (x-width/2, y-height/2, x+width/2, y+height/2), confidence, 0)


rng = np.random.default_rng(7630)
texture = rng.integers(30, 180, size=(72, 96, 3), dtype=np.uint8)


def picture(detections, shift=0, colors=True):
    image = np.roll(texture, shift, axis=1)
    for d in detections:
        x0, y0, x1, y1 = map(int, d.box)
        image[y0:y1, x0:x1] = ((20, 90, 220) if d.raw % 2 == 0 else
                                 (220, 100, 20)) if colors else (128, 128, 128)
    return image


def tick(frame, seconds, detections, shift=0, colors=True):
    return frame, seconds, picture(detections, shift, colors), detections


class ArtificialDirection:
    origin = "synthetic_fixture_NOT_FLYVIS"

    def __init__(self, shift=0, trusted=True, crash=False):
        self.shift = shift
        self.trusted = trusted
        self.crash = crash

    def reset(self):
        self.calls = 0

    def advance(self, image, seconds, active_boxes):
        if self.crash:
            raise RuntimeError("artificial core failure")
        self.calls += 1
        return image if self.calls >= 3 else None

    def region(self, snapshot, prior, current, active_boxes):
        if not self.trusted:
            return Motion("unverified_background", cells=15)
        x, _, _, _ = box_shape(prior)
        direction = (12.0, 5.0) if x < 32 else (-12.0, -5.0)
        return Motion("synthetic_direction", direction, (self.shift, 0.0), 15)


def public(event):
    return {row["id"]: row["raw"] for row in event["published"]}


def synthetic(run):
    a0, b0 = detection(0, 20, 32), detection(1, 44, 32)
    a1, b1 = detection(2, 20, 32), detection(3, 44, 32)
    upper, lower = detection(4, 32, 27), detection(5, 32, 37)
    prefix = [tick(0, 0.0, [a0, b0], colors=False), tick(1, 0.05, [a1, b1], colors=False)]
    crossing = [*prefix, tick(2, 0.10, [upper, lower], colors=False)]
    plain = run(crossing)
    fixture = ArtificialDirection()
    assisted = run(crossing, vision=fixture)
    assert fixture.calls == 3 and not assisted[0]["published"]
    assert plain[0]["matches"] == assisted[0]["matches"]
    assert public(plain[1]) == public(assisted[1]) == {1: 2, 2: 3}
    assert [row["transitions"] for row in plain[:2]] == [row["transitions"] for row in assisted[:2]]
    assert public(plain[2]) != public(assisted[2]) == {1: 5, 2: 4}
    chosen = [edge for edge in assisted[2]["edges"] if edge["selected"]]
    assert len(chosen) == 2 and all(edge["visual_status"] == "admitted" for edge in chosen)

    shifting = [*prefix, tick(2, 0.10, [detection(4, 36, 27), detection(5, 36, 37)],
                              shift=4, colors=False)]
    moving = run(shifting, vision=ArtificialDirection(shift=4))
    moving_neutral = run(shifting, vision=ArtificialDirection(shift=4, trusted=False))
    assert public(moving[2]) == {1: 5, 2: 4}
    assert public(moving_neutral[2]) == public(run(shifting)[2])
    assert {edge["visual_status"] for edge in moving_neutral[2]["edges"]} == {"unverified_background"}
    costs = lambda event: {(edge["id"], edge["raw"]): edge["visual_cost"] for edge in event["edges"]}
    assert costs(moving[2]) == costs(assisted[2])

    a2, b2 = detection(4, 21, 32), detection(5, 43, 32)
    a3, b3 = detection(8, 22, 32), detection(9, 42, 32)
    false_color = detection(9, 16, 32)
    life = [
        tick(0, 0.0, [a0, b0]), tick(1, 0.05, [a1, b1]),
        tick(2, 0.15, [b2]), tick(3, 0.49, [a2, b2]),
        tick(4, 0.55, []), tick(5, 0.90, [false_color]),
        tick(6, 1.56, [a3, b3]), tick(7, 1.61, [detection(10, 22, 32), detection(11, 42, 32)]),
    ]
    tracker = M1()
    states = run(life, tracker=tracker)
    assert public(states[2]) == {2: 5} and public(states[3]) == {1: 4, 2: 5}
    assert not states[4]["published"] and not states[5]["published"]
    assert not states[6]["published"] and set(public(states[7])) == {4, 5}
    assert [change[:3] for change in states[6]["transitions"] if change[2] == "closed"] == [
        (1, "lost", "closed"), (2, "lost", "closed"), (3, "tentative", "closed")]
    for event in [*states, *plain, *assisted, *moving]:
        for group in (event["matches"], event["published"]):
            assert len(group) == len({row["id"] for row in group}) == len({row["raw"] for row in group})

    reset_probe = ArtificialDirection()
    with_reset = M1(reset_probe)
    assert run(crossing, tracker=with_reset) == assisted
    with_reset.reset()
    assert reset_probe.calls == 0 and run(crossing, tracker=with_reset) == assisted
    alternate_future = [*prefix, tick(2, 0.10, [])]
    assert run(alternate_future, vision=ArtificialDirection())[:2] == assisted[:2]
    for tracker, frame, expected in ((with_reset, crossing[-1], "strictly increasing"),
                                      (M1(ArtificialDirection(crash=True)), crossing[0], "artificial core failure")):
        try:
            run([frame], tracker=tracker)
        except (ValueError, RuntimeError) as error:
            assert expected in str(error)
        else:
            raise AssertionError("Expected an explicit error")

    return {"scenario": "synthetic", "status": "pass", "artificial_source": fixture.origin,
            "crossing_without_core": public(plain[2]), "crossing_with_fixture": public(assisted[2]),
            "moving_background_with_fixture": public(moving[2]),
            "moving_background_unverified": public(moving_neutral[2]),
            "life_publications": [public(event) for event in states],
            "checks": ["confirmation", "crossing", "short_loss", "appearance_return", "wrong_appearance_rejected",
                       "expiry_and_new_number", "reset", "stationary_and_moving_background",
                       "unverified_background_is_neutral", "no_duplicate_assignment", "same_prefix",
                       "timestamp_rejection", "provider_failure_is_visible"],
            "events": {"geometry": plain, "synthetic_motion": assisted, "life": states,
                       "moving_camera": moving, "unverified_camera": moving_neutral}}

