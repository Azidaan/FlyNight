"""Run the public M1 checks with synthetic frames only."""
from tracker import M1
from trial import synthetic


def run_frames(frames, vision=None, tracker=None):
    if tracker is None:
        tracker = M1(vision)
    events = []
    for frame, timestamp, image, detections in frames:
        event = tracker.step(image, timestamp, detections)
        event.update(frame=frame, observation_count=len(detections))
        events.append(event)
    return events


if __name__ == "__main__":
    result = synthetic(run_frames)
    assert result["status"] == "pass"
    print(f"PASS: {len(result['checks'])} synthetic checks")
