
import gradio as gr
import cv2
import os
import tempfile
from ultralytics import YOLO


def process_video(
    video_path,
    line_position,
    entry_direction,
    progress=gr.Progress()
):
    if not video_path:
        raise gr.Error("Please upload a video first.")

    if isinstance(video_path, dict):
        video_path = video_path.get("path") or video_path.get("video")

    if not video_path or not os.path.isfile(video_path):
        raise gr.Error("Uploaded video could not be found.")

    if os.path.getsize(video_path) > 25 * 1024 * 1024:
        raise gr.Error("Video must not exceed 25 MB.")

    if not video_path.lower().endswith(".mp4"):
        raise gr.Error("Please upload an MP4 video.")

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise gr.Error("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise gr.Error("Invalid video properties.")

    if total_frames <= 0 or total_frames / fps > 15:
        cap.release()
        raise gr.Error("Video must be between 1 frame and 15 seconds.")

    line_y = int(height * line_position / 100)
    margin = max(5, int(height * 0.01))

    in_count = 0
    out_count = 0

    # Independent state for each tracked person
    track_states = {}

    # Require 3 consecutive frames on the new side
    confirmation_frames = 3

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    )
    output_path = temp_file.name
    temp_file.close()

    writer = None
    frame_number = 0

    try:
        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise gr.Error("Could not create output video.")

        model = YOLO("yolo11n.pt")

        while True:
            success, frame = cap.read()

            if not success:
                break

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
                ids = boxes.id.int().cpu().tolist()
                coordinates = boxes.xyxy.int().cpu().tolist()

                for track_id, box in zip(ids, coordinates):
                    x1, y1, x2, y2 = box

                    center_y = (y1 + y2) // 2

                    if center_y < line_y - margin:
                        current_side = -1
                    elif center_y > line_y + margin:
                        current_side = 1
                    else:
                        current_side = 0

                    if track_id not in track_states:
                        if current_side != 0:
                            track_states[track_id] = {
                                "stable_side": current_side,
                                "candidate_side": 0,
                                "candidate_frames": 0
                            }

                    elif current_side != 0:
                        state = track_states[track_id]

                        if current_side == state["stable_side"]:
                            state["candidate_side"] = 0
                            state["candidate_frames"] = 0

                        else:
                            if current_side == state["candidate_side"]:
                                state["candidate_frames"] += 1
                            else:
                                state["candidate_side"] = current_side
                                state["candidate_frames"] = 1

                            if state["candidate_frames"] >= confirmation_frames:
                                previous_side = state["stable_side"]

                                top_to_bottom = (
                                    previous_side == -1
                                    and current_side == 1
                                )

                                bottom_to_top = (
                                    previous_side == 1
                                    and current_side == -1
                                )

                                if entry_direction == "Top to Bottom = IN":
                                    if top_to_bottom:
                                        in_count += 1
                                    elif bottom_to_top:
                                        out_count += 1
                                else:
                                    if bottom_to_top:
                                        in_count += 1
                                    elif top_to_bottom:
                                        out_count += 1

                                state["stable_side"] = current_side
                                state["candidate_side"] = 0
                                state["candidate_frames"] = 0

                    # Draw bounding box
                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Person ID: {track_id}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            # Draw counting line
            cv2.line(
                frame,
                (0, line_y),
                (width, line_y),
                (255, 0, 0),
                2
            )

            # Draw counts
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

            writer.write(frame)
            frame_number += 1

            if total_frames > 0:
                progress(
                    frame_number / total_frames,
                    desc=f"Processing frame {frame_number}/{total_frames}"
                )

            # Update displayed counts periodically
            if frame_number % 5 == 0:
                yield (
                    None,
                    in_count,
                    out_count,
                    f"Processing... {frame_number}/{total_frames} frames"
                )

        writer.release()
        writer = None
        cap.release()

        yield (
            output_path,
            in_count,
            out_count,
            f"Completed successfully! Frames processed: {frame_number}"
        )

    except Exception as error:
        if isinstance(error, gr.Error):
            raise

        raise gr.Error(f"Processing failed: {str(error)}")

    finally:
        cap.release()

        if writer is not None:
            writer.release()


with gr.Blocks(title="Webtezza People Counter") as demo:

    gr.Markdown(
        """
        # Webtezza AI People Counter

        ### People Detection, Tracking & Bidirectional Counting

        Upload an MP4 video, configure the counting line,
        and detect people entering and exiting.
        """
    )

    with gr.Row():

        with gr.Column():

            video_input = gr.Video(
                label="Upload MP4 Video",
                sources=["upload"],
                format="mp4"
            )

            line_position = gr.Slider(
                minimum=10,
                maximum=90,
                value=50,
                step=1,
                label="Counting Line Position (%)"
            )

            entry_direction = gr.Radio(
                choices=[
                    "Top to Bottom = IN",
                    "Bottom to Top = IN"
                ],
                value="Top to Bottom = IN",
                label="Select Entry Direction"
            )

            process_button = gr.Button(
                "Process Video",
                variant="primary"
            )

        with gr.Column():

            video_output = gr.Video(
                label="Annotated Output Video"
            )

            in_output = gr.Number(
                label="Total IN",
                precision=0
            )

            out_output = gr.Number(
                label="Total OUT",
                precision=0
            )

            status_output = gr.Textbox(
                label="Processing Status"
            )

    process_button.click(
        fn=process_video,
        inputs=[
            video_input,
            line_position,
            entry_direction
        ],
        outputs=[
            video_output,
            in_output,
            out_output,
            status_output
        ]
    )

    clear_button = gr.ClearButton(
        components=[
            video_input,
            video_output,
            in_output,
            out_output,
            status_output
        ],
        value="Reset / Upload New Video"
    )


if __name__ == "__main__":
    demo.queue().launch(
    server_name="0.0.0.0",
    server_port=int(os.environ.get("PORT", 7860))
)
