
import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolo11n.pt")


def count_people(input_video, output_video):

    cap = cv2.VideoCapture(input_video)

    if not cap.isOpened():
        raise ValueError("Cannot open input video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise ValueError("Invalid video properties")

    writer = cv2.VideoWriter(
        output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    # Counting line configuration
    line_y = height // 2
    margin = 15

    # Counting direction:
    # Top to bottom = IN
    # Bottom to top = OUT
    in_count = 0
    out_count = 0

    # Store each person's last stable side
    track_positions = {}

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            # Detect and track people
            results = model.track(
                frame,
                persist=True,
                tracker="bytetrack.yaml",
                classes=[0],
                conf=0.35,
                verbose=False
            )

            boxes = results[0].boxes

            if boxes is not None and boxes.id is not None:

                track_ids = boxes.id.int().cpu().tolist()
                coordinates = boxes.xyxy.int().cpu().tolist()

                for track_id, box in zip(track_ids, coordinates):

                    x1, y1, x2, y2 = box

                    # Calculate bounding box centre
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2

                    # Determine stable side of counting line
                    if center_y < line_y - margin:
                        current_side = -1

                    elif center_y > line_y + margin:
                        current_side = 1

                    else:
                        current_side = 0

                    # Initialize a person's position
                    if track_id not in track_positions:
                        if current_side != 0:
                            track_positions[track_id] = current_side

                    # Check for a completed crossing
                    elif current_side != 0:

                        previous_side = track_positions[track_id]

                        if previous_side != current_side:

                            # Top to bottom = IN
                            if previous_side == -1 and current_side == 1:
                                in_count += 1

                            # Bottom to top = OUT
                            elif previous_side == 1 and current_side == -1:
                                out_count += 1

                            # Update person's stable position
                            track_positions[track_id] = current_side

                    # Draw bounding box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    # Draw tracking ID
                    cv2.putText(
                        frame,
                        f"ID: {track_id}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

                    # Draw centre point
                    cv2.circle(
                        frame,
                        (center_x, center_y),
                        4,
                        (0, 0, 255),
                        -1
                    )

            # Draw counting line
            cv2.line(
                frame,
                (0, line_y),
                (width, line_y),
                (255, 0, 0),
                2
            )

            # Display counters
            cv2.putText(
                frame,
                f"IN: {in_count}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"OUT: {out_count}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            # Save annotated frame
            writer.write(frame)

    finally:
        cap.release()
        writer.release()

    print("Counting completed!")
    print("Final IN count:", in_count)
    print("Final OUT count:", out_count)


if __name__ == "__main__":

    count_people(
        "test_videos/input.mp4",
        "test_videos/counting_output.mp4"
    )
