<div align="center">

# 🎭 MyCamera - Real-Time Face Recognition System

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.12-green.svg)](https://opencv.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Poetry](https://img.shields.io/badge/Poetry-Managed-blueviolet.svg)](https://python-poetry.org/)

*A powerful, real-time face recognition system with voice announcements and FPS tracking*

[Features](#-features) • [Installation](#-installation) • [Quick Start](#-quick-start) • [Usage](#-usage) • [Architecture](#-architecture)

</div>

---

## 🌟 Features

- **🎯 Real-Time Face Recognition** - Detect and recognize faces from webcam feed with high accuracy
- **🗣️ Voice Announcements** - German text-to-speech announces recognized individuals
- **   Performance Tracking** - Built-in FPS counter for monitoring system performance
- **🎨 Visual Feedback** - Bounding boxes and labels overlay on video stream
- **🔧 Flexible Configuration** - Support for multiple camera sources (built-in, USB, Raspberry Pi Camera)
- **🧠 CNN-Based Detection** - Powered by dlib's state-of-the-art face detection models
- **📦 Modular Architecture** - Clean separation of concerns with dedicated modules

## 📋 Prerequisites

### System Requirements

- **OS**: Linux (Fedora/RHEL-based recommended)
- **Python**: 3.10 or higher
- **Camera**: Webcam or Raspberry Pi Camera Module
- **RAM**: 4GB minimum (8GB recommended for CNN model)

### System Dependencies

To ensure proper functionality, particularly GUI windows for OpenCV and camera support, install the following dependencies for your distribution:

#### 🐧 Debian / Ubuntu
```bash
sudo apt-get update
sudo apt-get install build-essential cmake python3-dev \
                     libopenblas-dev liblapack-dev \
                     libgtk2.0-dev pkg-config \
                     libx11-dev libatlas-base-dev
```

#### 🎩 RHEL / Fedora / CentOS
```bash
sudo dnf install python3-devel cmake gcc gcc-c++ make \
                 gtk2-devel pkgconfig \
                 libX11-devel libXext-devel
```

#### 🍓 Raspberry Pi OS
```bash
sudo apt-get update
sudo apt-get install build-essential cmake python3-dev \
                     libopenblas-dev liblapack-dev \
                     libgtk2.0-dev pkg-config \
                     libatlas-base-dev \
                     libcamera-dev  # Required for libcamera/Picamera2
```

> [!IMPORTANT]
> **OpenCV GUI Support:** The `gtk2-devel` (RHEL) or `libgtk2.0-dev` (Debian) packages are essential. Without them, you will encounter the `cv2.error: The function is not implemented` when trying to view the video stream.


## 🚀 Installation

### Option 1: Using Poetry (Recommended)

```bash
# Install dependencies with Poetry
poetry install

# Activate the virtual environment
poetry shell
```

### Option 2: Using pip

```bash
# Install dependencies
pip install opencv-python==4.12.0.88 imutils==0.5.4 face-recognition==1.3.0 \
            pyttsx3==2.99 pulsectl==24.12.0 pillow==11.3.0

# Or use requirements file
pip install -r requirements.txt
```

## 🎯 Quick Start

### 1. Prepare Training Data

Organize your face images in the training directory:

```
src/mycamera/training/dataset/
├── persona/
│   └── persona_01.jpg
├── personb/
│   └── personb_01.jpg
├── personc/
│   └── personc_01.jpg
└── persond/
    └── persond_01.jpg
```

> **💡 Tip**: Use multiple images per person (5-10) for better accuracy

### 2. Train the Model

```bash
# Run training script
python3 -m mycamera.training.train_model
```

This creates `output/encodings.pkl` with facial encodings.

### 3. Run Face Recognition

```bash
# Start the face recognition system
python3 -m mycamera.facial_req
```

**Controls:**
- Press `q` to quit the application

## 📈 Accuracy & Validation

The training script includes a built-in validation phase that provides detailed performance metrics:

- **Overall Accuracy**: Total percentage of correct identifications.
- **Per-Person Stats**: Accuracy breakdown for each individual in the dataset.
- **Confusion Matrix**: Visualizes exactly which faces are being confused with others.

### 🔍 Visual Dataset Validation (FiftyOne)

Use [FiftyOne](https://visualize.fiftyone.ai/) to visually inspect your training and validation datasets for mislabeled images or quality issues:

```bash
# Launch FiftyOne to load both datasets
python3 -m mycamera.training.fiftyone_view
```

> [!TIP]
> This command creates two separate datasets in FiftyOne: `mycamera_training` and `mycamera_validation`. Use the **Dataset Selector** in the top-left of the FiftyOne App to switch between them.

Validation results are automatically saved to `src/mycamera/output/validation_results.json` after each training session.

```bash
# View detailed results
cat src/mycamera/output/validation_results.json
```

## 📖 Usage

### Basic Face Recognition

```python
from mycamera import facial_req

# Run the main recognition loop
facial_req.main()
```

### Recognize Faces in Static Images

```python
from mycamera.detector import recognize_faces

# Recognize faces in a single image
recognize_faces("path/to/image.jpg", model="cnn")
```

### Encode New Faces

```python
from mycamera.detector import encode_known_faces
from pathlib import Path

# Encode faces from training directory
encode_known_faces(
    model="cnn",  # or "hog" for faster but less accurate
    encodings_location=Path("output/encodings.pkl")
)
```

### Text-to-Speech

```python
from mycamera import audio

# Initialize audio (optional - adjusts volume)
audio.initialize_audio()

# Speak a message
audio.speak("Hallo, willkommen!")
```

## 🏗️ Architecture

### Project Structure

```
mycamera/
├── src/mycamera/
│   ├── __init__.py
│   ├── facial_req.py      # Main face recognition script
│   ├── detector.py         # Face encoding/recognition functions
│   ├── audio.py            # Text-to-speech module
│   ├── training/
│   │   ├── train_model.py  # Training script
│   │   └── dataset/        # Training images
│   ├── output/
│   │   └── encodings.pkl   # Trained face encodings
│   └── validation/         # Test images
├── pyproject.toml          # Poetry configuration
├── requirements.txt        # Pip dependencies
└── README.md
```

### Core Modules

| Module | Purpose |
|--------|---------|
| `facial_req.py` | Main application - real-time face recognition from webcam |
| `detector.py` | Face detection, encoding, and recognition utilities |
| `audio.py` | Text-to-speech functionality with volume control |
| `train_model.py` | Training script for creating face encodings |

## ⚙️ Configuration

### Camera Selection

Edit `facial_req.py` to change camera source:

```python
# Built-in webcam
vs = VideoStream(src=0, framerate=10).start()

# USB webcam (usually src=1 or src=2)
vs = VideoStream(src=2, framerate=10).start()

# Raspberry Pi Camera
vs = VideoStream(usePiCamera=True).start()
```

### Detection Model

Choose between speed and accuracy:

```python
# Fast but less accurate (HOG)
encode_known_faces(model="hog")

# Slower but more accurate (CNN) - requires GPU for real-time
encode_known_faces(model="cnn")
```

### Voice Settings

Adjust speech rate in `audio.py`:

```python
newVoiceRate = 150  # Words per minute (default: 150)
```

## 🔍 How It Works

1. **Training Phase**
   - Load images from `training/dataset/`
   - Detect faces using dlib's face detector
   - Generate 128-dimensional face encodings
   - Save encodings to `output/encodings.pkl`

2. **Recognition Phase**
   - Capture frames from webcam
   - Detect faces in each frame
   - Generate encodings for detected faces
   - Compare against known encodings
   - Display results with bounding boxes
   - Announce recognized names via TTS

3. **Matching Algorithm**
   - Uses Euclidean distance between face encodings
   - Voting system for multiple matches
   - Configurable tolerance threshold

## 🐛 Troubleshooting

### Common Issues

**ImportError: No module named 'face_recognition'**
```bash
pip install face-recognition
# or
poetry install
```

**Camera not found**
```python
# Try different camera indices
vs = VideoStream(src=1, framerate=10).start()  # or src=2
```

**Low FPS / Performance Issues**
- Use HOG model instead of CNN
- Reduce frame resolution in `facial_req.py`
- Close other applications using the camera

**Encodings file not found**
```bash
# Run training first
python3 -m mycamera.training.train_model
```

**Audio not working**
```bash
# Check PulseAudio is running
pulseaudio --check
pulseaudio --start
```

## 📊 Performance

Typical performance on modern hardware:

| Hardware | Model | FPS | Accuracy |
|----------|-------|-----|----------|
| Intel i7 (CPU) | HOG | 15-20 | Good |
| Intel i7 (CPU) | CNN | 3-5 | Excellent |
| NVIDIA GPU | CNN | 25-30 | Excellent |
| Raspberry Pi 4 | HOG | 5-8 | Good |

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- [face_recognition](https://github.com/ageitgey/face_recognition) - The world's simplest face recognition library
- [dlib](http://dlib.net/) - Modern C++ toolkit with machine learning algorithms
- [OpenCV](https://opencv.org/) - Open Source Computer Vision Library
- [imutils](https://github.com/PyImageSearch/imutils) - Convenience functions for OpenCV

---

<div align="center">

**⭐ Star this repo if you find it useful! ⭐**

Made with ❤️ using Python and OpenCV

</div>