import argparse
import time
from pathlib import Path
import cv2


def load_cascade(filename: str) -> cv2.CascadeClassifier:
    """Load a pre-trained Haar Cascade XML file shipped with OpenCV."""
    cascade_path = Path(cv2.data.haarcascades) / filename
    classifier = cv2.CascadeClassifier(str(cascade_path))
    if classifier.empty():
        raise FileNotFoundError(f"Failed to load cascade XML: {cascade_path}")
    return classifier


def detect_faces_on_frame(
    frame,
    face_cascade: cv2.CascadeClassifier,
    eye_cascade: cv2.CascadeClassifier | None = None,
    scale_factor: float = 1.15,
    min_neighbors: int = 5,
    min_size: tuple[int, int] = (60, 60),
):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=scale_factor,
        minNeighbors=min_neighbors,
        minSize=min_size,
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (56, 189, 248), 2)
        cv2.putText(
            frame,
            "Face",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (56, 189, 248),
            2,
        )

        if eye_cascade is not None:
            roi_gray = gray[y : y + h, x : x + w]
            roi_color = frame[y : y + h, x : x + w]
            eyes = eye_cascade.detectMultiScale(
                roi_gray,
                scaleFactor=1.1,
                minNeighbors=6,
                minSize=(20, 20),
            )
            for (ex, ey, ew, eh) in eyes:
                cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (34, 197, 94), 2)

    return frame, len(faces)


def run_image(image_path: str, face_cascade, eye_cascade, output_path: str | None):
    frame = cv2.imread(image_path)
    if frame is None:
        raise ValueError(f"Unable to read image: {image_path}")

    annotated, count = detect_faces_on_frame(frame, face_cascade, eye_cascade)
    print(f"Detected {count} face(s) in {image_path}")

    if output_path:
        cv2.imwrite(output_path, annotated)
        print(f"Saved output to {output_path}")

    cv2.imshow("Haar Cascade Face Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam(camera_index: int, face_cascade, eye_cascade):
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")

    prev_time = time.time()
    snap_count = 0

    print("Press 'q' to quit | Press 's' to save a snapshot")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        annotated, count = detect_faces_on_frame(frame, face_cascade, eye_cascade)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        cv2.putText(
            annotated,
            f"Faces: {count} | FPS: {fps:.1f}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (34, 197, 94),
            2,
        )

        cv2.imshow("Haar Cascade Face Detection", annotated)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            snap_count += 1
            filename = f"snapshot_{snap_count}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"Saved {filename}")

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Face Detection using OpenCV Haar Cascade")
    parser.add_argument("--image", type=str, default=None, help="Path to an input image")
    parser.add_argument("--output", type=str, default="detected_output.jpg", help="Output path for image mode")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--eyes", action="store_true", help="Also detect eyes inside each face ROI")
    args = parser.parse_args()

    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    eye_cascade = load_cascade("haarcascade_eye.xml") if args.eyes else None

    if args.image:
        run_image(args.image, face_cascade, eye_cascade, args.output)
    else:
        run_webcam(args.camera, face_cascade, eye_cascade)


if __name__ == "__main__":
    main()
