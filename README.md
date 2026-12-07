# 🤖 Owner-Following Robot — AI Vision & Tracking Pipeline

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8n-ByteTrack-00FFFF?logo=ultralytics&logoColor=black)](https://docs.ultralytics.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-OSNet%20Re--ID-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-Pose-0097A7?logo=google&logoColor=white)](https://developers.google.com/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.10%2B-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Firebase](https://img.shields.io/badge/Firebase-Realtime%20DB-FFCA28?logo=firebase&logoColor=black)](https://firebase.google.com/)
[![Platform](https://img.shields.io/badge/Platform-Raspberry%20Pi%205%20%7C%20PC-C51A4A?logo=raspberrypi&logoColor=white)](https://www.raspberrypi.com/)

A real-time **Computer Vision & Person Re-Identification (Re-ID)** system designed for an autonomous owner-following robot (targeting **Raspberry Pi 5** and **PC webcam simulation**). The application detects and tracks people in a live video stream, learns a multi-angle visual profile of a designated owner, continuously re-identifies the owner among other individuals, estimates distance and body pose, computes navigation commands, and publishes them asynchronously to **Firebase Realtime Database** for an ESP32/robotic controller.

---

## 📑 Table of Contents

- [1. Project Overview](#-1-project-overview)
- [2. Visual Interface & Screenshots](#-2-visual-interface--screenshots)
- [3. Features](#-3-features)
- [4. Architecture](#-4-architecture)
- [5. Project Structure](#-5-project-structure)
- [6. Installation & Setup](#-6-installation--setup)
- [7. Configuration](#-7-configuration)
- [8. Firebase Integration & Data Schema](#-8-firebase-integration--data-schema)
- [9. Best Practices](#-9-best-practices)
- [10. Testing & Verification](#-10-testing--verification)
- [11. Usage Guide](#-11-usage-guide)
- [12. Future Improvements](#-12-future-improvements)

---

## 🎯 1. Project Overview

### Purpose
Enable a mobile robot to reliably **identify and follow a single designated owner** in dynamic, multi-person environments using lightweight CPU-friendly AI models suitable for edge deployment on a Raspberry Pi 5.

### Problems Solved
- **Identity Persistence Across Occlusions:** Standard object trackers lose or swap IDs when people cross paths or leave the frame. Combining **ByteTrack** with **OSNet Re-ID embeddings**, **clothing color histograms**, and **body height ratios** allows the system to re-acquire the owner reliably.
- **Registration Quality Control:** Automatic blur rejection (Laplacian variance) and minimum crop size filtering ensure the owner's reference profile is built only from sharp, usable frames across 8 viewpoints.
- **Non-Blocking Real-Time Execution:** Camera capture and Firebase network I/O run in dedicated background threads so the main vision pipeline stays responsive.
- **Hardware-Agnostic Development:** Automatically uses `picamera2` on Raspberry Pi hardware and falls back to OpenCV `VideoCapture` on Windows/Linux/macOS, plus a Firebase simulation mode when credentials are absent.

### Core Technologies
| Component | Technology | Role |
| :--- | :--- | :--- |
| **Person Detection & Tracking** | `ultralytics` (YOLOv8n + ByteTrack) | Detects class `person` (COCO ID `0`) and assigns persistent track IDs |
| **Person Re-Identification** | `onnxruntime` (`osnet_ain_x0_25.onnx`) | Extracts L2-normalized 1D appearance embeddings for cosine similarity |
| **Pose & Movement Analysis** | `mediapipe` Pose (`model_complexity=0`) | Estimates body orientation (`Facing`, `Turning`, `Away`), movement direction, and draws skeleton |
| **Image Processing & HUD** | `opencv-python`, `numpy`, `Pillow` | Video I/O, HSV color histograms, Laplacian blur filter, OpenCV HUD & mosaic gallery |
| **Raspberry Pi Camera** | `picamera2` (auto-detected) | Native CSI camera capture on Raspberry Pi OS |
| **Telemetry & Robot Control** | `firebase-admin` (Realtime Database) | Publishes `identification`, `distance`, and `status` packets for ESP32 |

---

## 📸 2. Visual Interface & Screenshots

> [!NOTE]
> This project uses an **OpenCV desktop HUD** rather than a web frontend, and no screenshot images are currently committed to the repository.

When running `python main.py`, the application renders two OpenCV windows:
1. **`Robot Suiveur — Vue Caméra`** (Main Window):
   - Live video feed with bounding boxes (**green** for the confirmed `OWNER` with similarity score, track ID, distance in `cm`, orientation, and movement direction; **orange** for other detected `Person ID#`).
   - Overlaid **MediaPipe Pose skeleton** on the identified owner.
   - Bottom-left **Command Panel** displaying the active command (`▲ FORWARD`, `■ STOP`, `◄ LEFT`, `RIGHT ►`), identification state (`Registered` / `Searching`), and distance.
   - Top-right **Stats Panel** displaying rolling FPS, detected person count, and owner lock status.
   - Top **Registration Progress Overlay** during enrollment (current viewpoint `1/8`, captured count `X / 80`, progress bar).
2. **`Galerie du Propriétaire`** (Gallery Window, toggled with `G`):
   - A dynamically sized thumbnail mosaic (`96×128 px` per tile, up to 10 columns) of all captured owner crops stored in `data/owner/`.

---

## ✨ 3. Features

### Owner Registration & Profile Management
- **Guided 8-Viewpoint Capture:** Captures **80** images (`REGISTRATION_TARGET_COUNT = 80`) as the owner rotates slowly across 8 angles (`Front`, `Front-Right`, `Right`, `Back-Right`, `Back`, `Back-Left`, `Left`, `Front-Left`).
- **Quality Filtering:** Rejects frames below `BLUR_THRESHOLD = 80.0` (Laplacian variance) and crops smaller than `MIN_CROP_SIZE = 64` px, enforcing a `300 ms` minimum interval between captures.
- **Disk Persistence & Reset:** Saves JPEG crops (`quality=92`) in `data/owner/`, automatically reloads the profile on startup, displays a mosaic gallery (`G`), and supports full deletion/reset (`R`).

### Real-Time Tracking & Multi-Criteria Identification
- **YOLOv8n + ByteTrack:** Tracks all visible people (`classes=[0]`, `persist=True`) every frame.
- **Weighted Fusion Scoring (`OwnerTracker`):**
  $$\text{Score} = 0.70 \times S_{\text{Re-ID}} + 0.20 \times S_{\text{Color}} + 0.10 \times S_{\text{Height}}$$
  - **Re-ID (`0.70`):** Cosine similarity between the candidate's OSNet embedding and the owner's averaged L2-normalized reference embedding.
  - **Clothing Color (`0.20`):** HSV histogram correlation (`16` Hue bins + `8` Saturation bins) computed on the lower 75% of the bounding box (excluding the head).
  - **Body Height (`0.10`):** Relative bounding-box height consistency against the owner's median reference height ratio.
- **Confirmation & Occlusion Handling:** Confirms the owner when `reid_score >= 0.5` and tracks frames since last seen up to `NAVIGATION_LOST_TIMEOUT_FRAMES = 30`.

### Pose Estimation, Distance & Navigation
- **Pose Analysis (`PoseAnalyzer`):** Computes shoulder Z-depth difference (`Facing`, `Turning`, `Away`) and hip-center displacement history (`Forward`, `Toward`, `Left`, `Right`, `Stop`).
- **Pinhole Distance Estimation (`Navigator`):**
  $$\text{distance\_cm} = \frac{\text{REAL\_PERSON\_HEIGHT\_CM} \times \text{CAMERA\_FOCAL\_LENGTH\_PX}}{\text{bbox\_height\_px}}$$
- **Navigation Logic (`Navigator.compute_command`):**
  1. Owner not detected $\rightarrow$ `STOP` (`identification = "Searching"`)
  2. `distance_cm <= 300` $\rightarrow$ `STOP` (`identification = "Registered"`)
  3. Horizontal offset outside dead zone (`±20%` of frame width) $\rightarrow$ `LEFT` or `RIGHT`
  4. Owner centered and beyond stop distance $\rightarrow$ `FORWARD`

---

## 🏗 4. Architecture

The system follows a **modular, single-responsibility pipeline** orchestrated by `main.py`, with two asynchronous background threads (`CameraCaptureThread` and `FirebasePublishThread`) decoupling I/O from frame processing.

```mermaid
flowchart TD
    Cam["CameraService\n(picamera2 / OpenCV Thread)"] -->|Latest BGR Frame| Main["main.py\nReal-Time Loop"]

    Main -->|Space Pressed| Reg["RegistrationManager\n80 Sharp Crops / 8 Views"]
    Reg -->|Saves JPEGs| Disk[("data/owner/*.jpg")]
    Reg -->|Captured Crops| Tracker

    Main -->|Tracking Mode| Det["PersonDetector\nYOLOv8n + ByteTrack"]
    Det -->|TrackResult List| Tracker["OwnerTracker\nFusion: 0.70 Re-ID + 0.20 Color + 0.10 Height"]

    ReID["ReIdEngine\nOSNet ONNX Runtime"] --> Tracker
    Pose["PoseAnalyzer\nMediaPipe Pose"] --> Tracker

    Tracker -->|OwnerMatch / None| Nav["Navigator\nPinhole Distance & Dead-Zone Logic"]
    Nav -->|CommandPacket| FB["FirebasePublisher\nAsync Thread + Heartbeat"]
    FB -->|Realtime DB /robot| ESP32["ESP32 / Robot Controller"]

    Nav -->|CommandPacket| UI["UIRenderer\nOpenCV HUD & Skeleton"]
    Tracker -->|OwnerMatch| UI
    Pose -->|Landmarks| UI
```

### Module Responsibilities
- **`main.py`**: Initializes all services, loads any existing `data/owner/` profile, runs the real-time loop, computes rolling FPS, handles keyboard shortcuts (`SPACE`, `G`, `R`, `ESC`), and coordinates graceful shutdown.
- **`src/camera_service.py`**: Auto-detects Raspberry Pi (`/proc/device-tree/model`) vs. PC webcam and continuously captures frames in a daemon thread.
- **`src/detector.py`**: Wraps `ultralytics.YOLO` with `bytetrack.yaml` to return structured `TrackResult` objects.
- **`src/reid_engine.py`**: Runs `osnet_ain_x0_25.onnx` via `onnxruntime` (`CPUExecutionProvider`, `intra_op_num_threads=2`) to produce L2-normalized embeddings.
- **`src/pose_analyzer.py`**: Runs MediaPipe Pose on the owner's bounding-box crop and renders the skeleton back into full-frame coordinates.
- **`src/owner_tracker.py`**: Manages owner profile enrollment and multi-criteria candidate scoring.
- **`src/registration.py`**: State machine (`IDLE` $\rightarrow$ `CAPTURING` $\rightarrow$ `COMPLETE`) with Laplacian blur filtering and JPEG persistence.
- **`src/navigator.py`**: Estimates distance in centimeters and produces `CommandPacket` payloads.
- **`src/firebase_publisher.py`**: Pushes command changes immediately and sends periodic heartbeats to Firebase Realtime Database (or logs in simulation mode if unavailable).
- **`src/ui.py`**: Renders bounding boxes, labels, HUD panels, registration progress bar, and the owner gallery mosaic.

---

## 📁 5. Project Structure

```text
owner_following_robot/
├── config/
│   ├── __init__.py
│   └── settings.py               # Centralized configuration constants
├── data/
│   └── owner/                    # Captured owner JPEG crops (gitignored)
├── models/
│   └── osnet_ain_x0_25.onnx      # Exported OSNet Re-ID ONNX model (gitignored)
├── src/
│   ├── __init__.py
│   ├── camera_service.py         # Multi-platform threaded camera capture
│   ├── detector.py               # YOLOv8n + ByteTrack person detector
│   ├── firebase_publisher.py     # Async Firebase Realtime DB publisher
│   ├── navigator.py              # Pinhole distance & navigation commands
│   ├── owner_tracker.py          # Re-ID + HSV color + height fusion tracker
│   ├── pose_analyzer.py          # MediaPipe Pose orientation & skeleton overlay
│   ├── registration.py           # 8-viewpoint sharp-crop owner registration
│   ├── reid_engine.py            # ONNX Runtime embedding extractor
│   └── ui.py                     # OpenCV HUD, progress overlay, & gallery
├── tools/
│   └── export_reid_model.py      # One-time OSNet AIN x0.25 -> ONNX export script
├── .gitignore                    # Excludes venv, models, data/, serviceAccountKey.json
├── main.py                       # Application entry point & main loop
├── requirements.txt              # Python dependencies
├── serviceAccountKey.json        # Firebase Admin service account key (gitignored, user-provided)
└── yolov8n.pt                    # YOLOv8 nano weights (auto-downloaded by ultralytics)
```

---

## 🚀 6. Installation & Setup

### Prerequisites
- **Python 3.12+** (or Python 3.10+ supporting `X | Y` union type syntax)
- **Webcam** (USB/integrated) or **Raspberry Pi Camera Module** (`picamera2` on Raspberry Pi 5)
- **Firebase Project** with Realtime Database enabled (optional — runs in simulation mode without it)

### 1. Clone the Repository
```bash
git clone <your-repository-url>
cd owner_following_robot
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**Raspberry Pi 5 (to access system `picamera2`):**
```bash
python3 -m venv venv --system-site-packages
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Export the OSNet Re-ID ONNX Model
If `models/osnet_ain_x0_25.onnx` is not already present, generate it once on a machine with `torch` and `torchreid` installed:
```bash
pip install torch torchreid
python tools/export_reid_model.py
```
This exports `models/osnet_ain_x0_25.onnx` (dynamic batch size, `128×256` input, opset 12). On a Raspberry Pi, you can copy the generated `.onnx` file into `models/` without installing PyTorch.

> [!NOTE]
> `yolov8n.pt` is downloaded automatically by `ultralytics` on first launch if not already in the project root.

### 5. Configure Firebase Credentials (Optional)
1. In the Firebase Console, generate a **Service Account** private key JSON file.
2. Save it at the repository root as `serviceAccountKey.json` (already excluded by `.gitignore`).
3. Update `FIREBASE_DB_URL` in `config/settings.py` to match your Realtime Database URL.

If `serviceAccountKey.json` is missing or unreachable, `FirebasePublisher` automatically falls back to **simulation mode** and logs a warning without crashing.

### 6. Run the Application
```bash
python main.py
```

---

## ⚙️ 7. Configuration

All tunable parameters are centralized in [`config/settings.py`](config/settings.py). There is no `.env` file used by the codebase; instead, sensitive credentials live in `serviceAccountKey.json` (gitignored).

| Category | Constant | Default | Description |
| :--- | :--- | :--- | :--- |
| **Camera** | `CAMERA_INDEX` | `0` | OpenCV camera device index |
| | `FRAME_WIDTH` / `FRAME_HEIGHT` | `640` / `480` | Capture resolution in pixels |
| | `TARGET_FPS` | `30` | Target camera frame rate |
| **YOLOv8** | `YOLO_MODEL_NAME` | `"yolov8n.pt"` | Ultralytics model weights |
| | `YOLO_CONFIDENCE_THRESHOLD` | `0.4` | Minimum detection confidence |
| | `YOLO_IOU_THRESHOLD` | `0.5` | NMS IoU threshold |
| **Re-ID** | `REID_MODEL_PATH` | `models/osnet_ain_x0_25.onnx` | Path to OSNet ONNX model |
| | `REID_INPUT_WIDTH` / `HEIGHT` | `128` / `256` | OSNet input tensor dimensions |
| | `REID_SIMILARITY_THRESHOLD` | `0.5` | Minimum cosine similarity to confirm owner |
| **Pose** | `POSE_MIN_DETECTION_CONFIDENCE` | `0.5` | MediaPipe detection threshold |
| | `POSE_MIN_TRACKING_CONFIDENCE` | `0.5` | MediaPipe tracking threshold |
| | `POSE_HISTORY_SIZE` | `5` | Hip-center frames used for direction |
| **Registration** | `REGISTRATION_TARGET_COUNT` | `80` | Number of sharp crops to capture |
| | `BLUR_THRESHOLD` | `80.0` | Minimum Laplacian variance |
| | `MIN_CROP_SIZE` | `64` | Minimum crop width/height in pixels |
| **Navigation** | `NAVIGATION_CENTER_TOLERANCE` | `0.20` | Central dead-zone fraction of frame width |
| | `NAVIGATION_LOST_TIMEOUT_FRAMES` | `30` | Frames before clearing last track ID |
| | `NAVIGATION_STOP_DISTANCE_CM` | `300` | Stop threshold distance in cm |
| | `REAL_PERSON_HEIGHT_CM` | `170` | Reference height for pinhole model |
| | `CAMERA_FOCAL_LENGTH_PX` | `600` | Camera focal length in pixels |
| **Firebase** | `FIREBASE_CREDENTIALS` | `serviceAccountKey.json` | Path to Firebase service account key |
| | `FIREBASE_DB_URL` | `https://...firebaseio.com/` | Firebase Realtime Database URL |
| | `FIREBASE_ROBOT_PATH` | `"robot"` | Database node path |
| | `FIREBASE_PUBLISH_INTERVAL_MS` | `150` | Heartbeat interval in milliseconds |

---

## 🔌 8. Firebase Integration & Data Schema

This project does not expose a REST API; instead, it **publishes** real-time robot control packets to **Firebase Realtime Database** at the configured `FIREBASE_ROBOT_PATH` (`"robot"`).

### Payload Schema (`CommandPacket.to_dict()`)
```json
{
  "identification": "Registered",
  "distance": 342.5,
  "status": "Forward"
}
```

| Field | Type | Values / Format | Description |
| :--- | :--- | :--- | :--- |
| `identification` | `string` | `"Registered"` \| `"Searching"` | Whether the owner is currently confirmed in frame |
| `distance` | `float` | Rounded to 1 decimal place (cm) | Pinhole distance estimate (`0.0` when searching) |
| `status` | `string` | `"Forward"` \| `"Left"` \| `"Right"` \| `"Stop"` | Movement command for the ESP32/robot |

### Publishing Policy
- **Immediate on State Change:** Whenever `command` changes, `FirebasePublisher.publish()` flags high priority and writes to Firebase on the next `20 ms` worker tick while logging `[NAVIGATION]` to the console.
- **Periodic Heartbeat:** Even when the command is unchanged, the worker refreshes Firebase every `150 ms` (`FIREBASE_PUBLISH_INTERVAL_MS`) so downstream hardware never reads stale state.

---

## 🛡️ 9. Best Practices

Practices observed directly in the codebase:
- **Centralized Configuration:** All thresholds, paths, and hyperparameters are defined in `config/settings.py`.
- **Thread-Safe Decoupling:** `CameraService` and `FirebasePublisher` isolate blocking I/O in daemon threads protected by `threading.Lock` and `threading.Event`.
- **Graceful Degradation:**
  - Falls back from `picamera2` to OpenCV `VideoCapture` if not running on Raspberry Pi.
  - Logs clear instructions and disables tracking if `osnet_ain_x0_25.onnx` is missing.
  - Disables pose analysis cleanly if `mediapipe` is unavailable.
  - Enters Firebase simulation mode if `serviceAccountKey.json` is missing or invalid.
- **Strong Typing & Structured Models:** Uses Python `@dataclass` (`TrackResult`, `OwnerMatch`, `PoseResult`, `CommandPacket`, `RegistrationStatus`) and `Enum` (`NavigationCommand`, `BodyOrientation`, `MovementDirection`, `RegistrationState`).
- **Input & Quality Validation:** Guards against empty frames, tiny crops (`< 16 px` / `< MIN_CROP_SIZE`), zero-norm embeddings (`< 1e-6`), and motion-blurred registration frames.
- **Resource Lifecycle Management:** Uses context manager (`with camera:`) and explicit cleanup (`firebase_publisher.stop()`, `pose_analyzer.close()`, `ui.destroy_all()`).
- **Secret Protection:** `.gitignore` excludes `serviceAccountKey.json`, `config/firebase_config.json`, `.env`, `data/`, and large model binaries (`models/*.onnx`, `models/*.pt`).

---

## 🧪 10. Testing & Verification

There are currently **no automated unit or integration test files** in the repository. You can verify the system manually on a fresh machine:

1. **Syntax & Import Check:**
   ```bash
   python -m py_compile main.py config/settings.py src/*.py tools/export_reid_model.py
   ```
2. **Simulation Smoke Test (No Firebase Required):**
   - Run `python main.py` with a connected webcam (without `serviceAccountKey.json` if testing locally).
   - Confirm in console logs that `CameraService`, `PersonDetector`, `ReIdEngine`, `PoseAnalyzer`, and `Navigator` initialize, and `FirebasePublisher` reports simulation mode.
3. **Interactive Functional Verification:**
   - Press `SPACE`, rotate slowly in front of the camera until `80 / 80` images are captured, and verify `data/owner/` is populated.
   - Verify `[ÉTAT ROBOT]` / `[NAVIGATION]` console logs update as you move left, right, closer (`<= 300 cm` $\rightarrow$ `Stop`), and farther (`> 300 cm` $\rightarrow$ `Forward`).
   - Press `G` to inspect the owner gallery mosaic, `R` to verify profile deletion, and `ESC` to confirm clean shutdown.

---

## 📖 11. Usage Guide

1. **Start the Application:**
   ```bash
   python main.py
   ```
   If `data/owner/` already contains images from a previous session, the owner profile is loaded automatically and tracking begins immediately.

2. **Register the Owner:**
   - Press **`SPACE`** to start (or restart) registration.
   - Stand in front of the camera and **rotate slowly** through all 8 guided viewpoints (`Front` $\rightarrow$ `Front-Left`) until **80** sharp images are captured.

3. **Live Following & Telemetry:**
   - Once registration completes, the HUD highlights the owner in **green** with Re-ID similarity, track ID, estimated distance (`cm`), body orientation, movement direction, and MediaPipe skeleton.
   - Other people in the frame are boxed in **orange** and ignored by navigation.

4. **Keyboard Controls:**
   | Key | Action |
   | :--- | :--- |
   | `SPACE` | Start or restart 80-image owner registration |
   | `G` | Toggle the `Galerie du Propriétaire` thumbnail mosaic |
   | `R` | Delete the saved owner profile (`data/owner/`) and reset tracking |
   | `ESC` | Gracefully stop all threads and close the application |

---

## 🔮 12. Future Improvements

- **Automated Test Suite:** Add `pytest` unit tests for `Navigator` distance/command logic, `OwnerTracker` fusion scoring, `ReIdEngine` normalization, and `RegistrationManager` blur filtering.
- **Environment Variable Support:** Load `FIREBASE_DB_URL` and `FIREBASE_CREDENTIALS` from `.env` / environment variables rather than hardcoding the URL in `config/settings.py`.
- **Camera Focal Length Calibration:** Add a calibration utility in `tools/` to measure `CAMERA_FOCAL_LENGTH_PX` accurately for different webcams and Raspberry Pi camera lenses.
- **Direct Hardware Actuation:** Add an optional local motor-driver backend (GPIO/PWM or serial UART) alongside Firebase for offline robot operation without internet connectivity.
- **Web Monitoring Dashboard:** Expose an optional lightweight MJPEG stream or telemetry endpoint for remote headless debugging on Raspberry Pi.
