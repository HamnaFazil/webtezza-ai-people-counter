
import cv2
from ultralytics import YOLO

# 1. Load pretrained YOLO model
model = YOLO("yolo11n.pt")


def detect_people(input_video, output_video):

    # 2. Open input video
    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise ValueError("Could not open input video.")

    # 3. Get video information
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video information.")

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
        raise RuntimeError("Could not create output video.")

    frame_count = 0

    print("Starting person detection...")

    try:
        while True:

            # 5. Read one frame
            success, frame = cap.read()

            if not success:
                break

            # 6. Detect only people (class 0)
            results = model(
                frame,
                classes=[0],
                conf=0.35,
                verbose=False
            )

            detections = results[0].boxes

            # 7. Draw bounding boxes
            if detections is not None:

                for box in detections:

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].tolist()
                    )

                    confidence = float(box.conf[0])

                    # Draw rectangle
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # Display label
                    label = f"Person {confidence:.2f}"

                    cv2.putText(
                        frame,
                        label,
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            # 8. Save annotated frame
            writer.write(frame)

            frame_count += 1

            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames")

    finally:
        # 9. Release resources
        cap.release()
        writer.release()

    print("Detection completed!")
    print(f"Total frames processed: {frame_count}")
    print(f"Output saved to: {output_video}")


# Run detection
if __name__ == "__main__":

    detect_people(
        "test_videos/input.mp4",
        "test_videos/detected_output.mp4"
    )
