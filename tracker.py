
import cv2
from ultralytics import YOLO

# 1. Load pretrained YOLO model
model = YOLO("yolo11n.pt")


def track_people(input_video, output_video):

    # 2. Open input video
    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise ValueError("Cannot open input video")

    # 3. Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video properties")

    # 4. Create output video
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        output_video,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    frame_count = 0

    # 5. Process video frame by frame
    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            # 6. Detect and track people
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=0.35,
                verbose=False
            )

            result = results[0]

            # 7. Get tracking information
            boxes = result.boxes

            if boxes is not None and boxes.id is not None:

                track_ids = boxes.id.int().cpu().tolist()

                coordinates = boxes.xyxy.int().cpu().tolist()

                confidences = boxes.conf.cpu().tolist()

                # 8. Draw bounding boxes and IDs
                for track_id, box, confidence in zip(
                    track_ids,
                    coordinates,
                    confidences
                ):

                    x1, y1, x2, y2 = box

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    label = f"Person ID: {track_id}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            # 9. Display frame number
            frame_count += 1

            cv2.putText(
                frame,
                f"Frame: {frame_count}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )

            # 10. Save annotated frame
            writer.write(frame)

            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames")

    finally:
        cap.release()
        writer.release()

    print("Tracking completed!")
    print(f"Total frames: {frame_count}")
    print(f"Output: {output_video}")


# Run tracking
if __name__ == "__main__":

    track_people(
        "test_videos/input.mp4",
        "test_videos/tracked_output.mp4"
    )
