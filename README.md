
# Webtezza AI People Detection and Bidirectional Counting

## Project Overview
An AI-powered people detection, tracking and bidirectional counting application.

## Technologies
- Python
- YOLO11n
- ByteTrack
- OpenCV
- Gradio

## Features
- Person detection
- Multiple-person tracking
- Unique tracking IDs
- Configurable horizontal counting line
- Configurable entry direction
- IN and OUT counting
- Annotated video output

## Installation
pip install -r requirements.txt

## Run
python app.py

## AI Disclosure
YOLO11n pretrained model is used for person detection.
ByteTrack is used for object tracking.
AI assistance was used during development.

## Testing
The application was tested using two reference videos.
Expected and actual IN/OUT counts were compared.

## Limitations
Tracking may be affected by occlusion, crowded scenes,
and temporary loss of tracking IDs.
