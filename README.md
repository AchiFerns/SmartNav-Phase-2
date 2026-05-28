# SmartNav Phase 2

> AI-powered real-time navigation assistant for assistive and robotic applications.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20FP16-orange)
![YOLOv8](https://img.shields.io/badge/Detection-YOLOv8n-green)
![Status](https://img.shields.io/badge/Status-Active%20Development-brightgreen)

SmartNav combines object detection, monocular depth estimation, semantic segmentation, and text-to-speech into a single real-time pipeline — telling users what's around them and where to go.

---

## How It Works

```
Camera Feed
    ↓
YOLOv8 Object Detection
    ↓
Depth Estimation (Depth Anything V2)
    ↓
Semantic Segmentation (DeepLabV3+)
    ↓
Path Analysis (Left / Center / Right)
    ↓
Text-To-Speech Navigation Output
```

---

## Features

### Object Detection
Uses YOLOv8n to detect people, furniture, vehicles, and more from COCO labels in real time. Bounding boxes include distance estimates.

### Monocular Depth Estimation
Depth Anything V2 generates a dense depth map from a single RGB camera — no stereo hardware required. Calibration logic converts relative depth to approximate metric distance.

### Semantic Segmentation
DeepLabV3+ (with FCN ResNet50 fallback) classifies each pixel as walkable or obstacle. CLAHE preprocessing improves robustness under variable lighting.

### Smart Path Analysis
The scene is divided into left, center, and right zones. The system picks the safest direction based on obstacle density, path width, and a confidence score.

### Voice Guidance
pyttsx3 TTS announces obstacles and navigation directions with cooldown logic to avoid repeated alerts.

**Example outputs:**
- `"Continue straight"`
- `"Move left"`
- `"Person ahead — 1.2 meters"`
- `"Path blocked"`

### Real-Time Dashboard
Multi-panel OpenCV interface showing the camera feed, depth map, segmentation visualization, and current navigation instruction simultaneously.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/SmartNav.git
cd SmartNav

# Install dependencies
pip install -r requirements.txt
```

### Run

```bash
python smart_nav_phase2_robust_segmentation.py
```

---

## Hardware Requirements

| | Minimum | Recommended |
|---|---|---|
| **GPU** | NVIDIA GTX 1650 | RTX 3060 or above |
| **VRAM** | 4 GB | 8 GB+ |
| **Runtime** | Python 3.11 | Python 3.11 + CUDA |

---

## Technologies

| Category | Tools |
|---|---|
| **Language** | Python 3.11 |
| **AI Models** | YOLOv8n, Depth Anything V2, DeepLabV3+, FCN ResNet50 |
| **Frameworks** | PyTorch, Transformers (Hugging Face), Ultralytics |
| **Vision** | OpenCV, Torchvision |
| **Audio** | pyttsx3, win32com |
| **Utilities** | NumPy |

---

## Performance Optimizations

- Multithreaded depth and segmentation workers
- FP16 inference on CUDA
- Queue-based asynchronous processing
- Temporal smoothing for stable navigation output
- Frame skipping to maintain target FPS
- CLAHE preprocessing to handle varying lighting conditions

---

## Challenges & Solutions

**Depth calibration** — Monocular depth models output relative values. Custom calibration logic was implemented to approximate metric distances.

**Real-time latency** — Running multiple large models simultaneously introduced bottlenecks. Addressed with multithreading, reduced input resolutions, and frame skipping.

**Segmentation robustness** — Performance degraded in low or uneven lighting. CLAHE preprocessing and a CV-based fallback segmentation were added.

---

## Roadmap

- [ ] Deploy SmartNav on Azure GPU Cloud
- [ ] Mobile phone camera streaming support
- [ ] Integrate Apple Depth Pro for true metric depth estimation
- [ ] TensorRT optimization for faster inference
- [ ] Android application deployment
- [ ] Wearable assistive navigation device integration

---

## Use Cases

- Assistive navigation for visually impaired users
- Indoor robot navigation
- Autonomous navigation research
- Smart wearable devices
- Obstacle avoidance systems

---

## License

This project is intended for educational and research purposes.

---

## Author

**Achilles**