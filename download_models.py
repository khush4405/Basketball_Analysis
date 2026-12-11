"""Download the three original weights linked by the tutorial's README."""
from pathlib import Path

import gdown

MODELS = {
    "ball_detector_model.pt": "1KejdrcEnto2AKjdgdo1U1syr5gODp6EL",
    "court_keypoint_detector.pt": "1nGoG-pUkSg4bWAUIeQ8aN6n7O1fOkXU0",
    "player_detector.pt": "1fVBLZtPy9Yu6Tf186oS4siotkioHBLHy",
}


def main():
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    for name, file_id in MODELS.items():
        destination = folder / name
        if destination.is_file():
            print(f"Already downloaded: {name}")
            continue
        partial = destination.with_suffix(".pt.part")
        result = gdown.download(id=file_id, output=str(partial), resume=True)
        if not result:
            raise RuntimeError(f"Download failed: {name}. See the original README for its Drive link.")
        partial.replace(destination)
        print(f"Ready: {name}")


if __name__ == "__main__":
    main()
