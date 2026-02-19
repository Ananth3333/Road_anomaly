# Coral TPU Road Anomaly Detection

Real-time road anomaly detection using Raspberry Pi 4 (4GB) and Coral USB TPU.

## Features

- 20–30 FPS real-time detection
- Coral Edge TPU accelerated inference
- Dashcam compatible
- Snapshot saving
- CSV logging
- Modular architecture

## Hardware Requirements

- Raspberry Pi 4 (4GB)
- Coral USB Accelerator
- USB or CSI Camera
- Raspberry Pi OS 64-bit

## Installation

### 1. Install Coral TPU runtime

```bash
sudo apt update
sudo apt install libedgetpu1-std
