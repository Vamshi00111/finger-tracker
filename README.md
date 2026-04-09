# 🦾 Neural Trace: Real-Time Hand Articulation Tracker

![Neural Trace Banner](./banner.png)

A high-performance, real-time Python application that uses **OpenCV** and **MediaPipe** to track human hand articulation and render it with a cyberpunk-inspired neon aesthetic. The tracker connects your skeletal joints, draws a glowing core and aura for each hand, and dynamically wires vibrant magenta connection lines between the fingertips of both hands. 

## ✨ Features

- **Real-Time Skeleton Tracking**: Instantaneous mapping of nodes and connecting "bones".
- **Cyberpunk / Neon UI**: Custom, multi-layered drawing using OpenCV to achieve a glowing neon artifact effect.
- **Inter-Hand Connection Mapping**: When two hands are on-screen, the application projects kinetic links between the fingertips (thumb, index, middle, ring, pinky) to simulate complex interface interactions.
- **Optimized Compute**: Uses MediaPipe optimizations (like reference passing rather than memory copying) for consistently smooth high-framerate rendering.
- **Responsive Terminal HUD**: Live on-screen data displaying the application state.

## 🛠 Prerequisites

Ensure you have Python 3.9+ installed. You also need a working webcam attached to your machine.

> **Important**: This project depends on `mediapipe` and `opencv-python`. Due to recent binary incompatibility issues between `numpy 2.x` and the C-extensions inside `mediapipe`/`matplotlib`, we strongly recommend constraining the NumPy version as shown below or your script may crash on launch! Furthermore, certain builds of MediaPipe on Apple Silicon are missing the legacy solutions module if you run version `0.10.x` directly, thus we clamp the mediapipe installation to `0.10.9`.

## 🚀 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/neural-trace.git
   cd neural-trace
   ```

2. **Create a virtual environment (Optional but Recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   First install the base requirements:
   ```bash
   pip install -r requirements.txt
   ```
   *Then, run this critical fix to ensure package compatibility:*
   ```bash
   pip install "mediapipe==0.10.9" "numpy<2"
   ```

## 🎮 Usage

Simply run the main Python script from your terminal:

```bash
python tracker.py
```

- Position yourself in front of your camera and hold your hands up.
- You'll see the system trace your hands and establish connections between your digits.
- To exit the tracker, with the window in focus, press **`q`**.

## 🧠 Under The Hood

The tracker intercepts real-time RGB video from the webcam using `cv2.VideoCapture(0)`. We flip the frame matrix to create a "mirror" effect and pipe it to MediaPipe's underlying deep learning pipeline.

The rendering algorithm loops through detected landmarks:
1. It draws an "outer glow" layer on a blank canvas by drawing thick cyan lines spanning the connections, applying a heavy Gaussian Blur to spread the pixels.
2. It draws a stark "inner core" layer composed of thin, solid white lines mapping to the same coordinates.
3. Both layers are then sequentially added back to the original camera feed using `cv2.add()` to avoid pixel data overflow.

---
*Built entirely through AI prompting using Antigravity. Powered by Python, OpenCV, and MediaPipe.*
