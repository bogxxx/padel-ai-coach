import cv2
import numpy as np

from padel_ai_coach.cv.player.overlay_video import build_overlay_video


def test_build_overlay_video_writes_mp4(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    results = []
    for i in range(3):
        path = frames_dir / f"f{i:04d}.jpg"
        img = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.rectangle(img, (20, 20), (80, 100), (0, 0, 255), -1)
        cv2.imwrite(str(path), img)
        results.append(
            {
                "frame_index": i,
                "video_index": 0,
                "path": str(path),
                "bbox": {"x": 20, "y": 20, "w": 60, "h": 80},
                "confidence": 0.8,
                "candidate_count": 1,
            }
        )

    out = build_overlay_video(results, tmp_path, sample_fps=2.0)
    assert out is not None
    assert out.name == "overlay_preview.mp4"
    assert out.stat().st_size > 0


def test_build_overlay_video_square_canvas(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    path = frames_dir / "f0000.jpg"
    img = np.zeros((200, 320, 3), dtype=np.uint8)
    cv2.imwrite(str(path), img)
    results = [
        {
            "frame_index": 0,
            "video_index": 0,
            "path": str(path),
            "bbox": None,
            "confidence": 0.0,
            "candidate_count": 0,
        }
    ]

    out = build_overlay_video(
        results,
        tmp_path,
        sample_fps=2.0,
        output_name="overlay_preview_square.mp4",
        square_canvas=True,
    )
    assert out is not None
    assert out.name == "overlay_preview_square.mp4"
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) == 200
    assert int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 200
    cap.release()
