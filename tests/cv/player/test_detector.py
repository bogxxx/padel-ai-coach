import numpy as np

from padel_ai_coach.cv.player.detector import PersonDetection, PersonDetector


class FakeDetector:
    """Offline stand-in for MediaPipePersonDetector: returns scripted boxes."""

    def __init__(self, boxes):
        self._boxes = boxes

    def detect(self, frame_bgr):
        return [PersonDetection(bbox=b, score=s) for b, s in self._boxes]


def test_person_detection_shape_and_frozen():
    det = PersonDetection(bbox=(10, 20, 30, 40), score=0.9)
    assert det.bbox == (10, 20, 30, 40)
    assert det.score == 0.9
    # frozen dataclass -> immutable
    try:
        det.score = 0.1  # type: ignore[misc]
    except Exception as exc:  # FrozenInstanceError
        assert "cannot assign" in str(exc) or exc.__class__.__name__ == "FrozenInstanceError"
    else:
        raise AssertionError("PersonDetection must be frozen")


def test_fake_detector_satisfies_protocol_and_contract():
    fake: PersonDetector = FakeDetector([((0, 0, 50, 120), 0.8), ((100, 10, 40, 130), 0.6)])
    frame = np.zeros((200, 200, 3), dtype=np.uint8)
    out = fake.detect(frame)
    assert isinstance(out, list)
    assert all(isinstance(d, PersonDetection) for d in out)
    assert [d.score for d in out] == [0.8, 0.6]
    assert out[0].bbox == (0, 0, 50, 120)
