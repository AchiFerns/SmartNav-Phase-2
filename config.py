#!/usr/bin/env python3
import torch

# ==================== CONFIGURATION ====================
class Config:
    YOLO_MODEL = "yolov8n.pt"
    DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
    TARGET_WIDTH = 640
    TARGET_HEIGHT = 480
    DEPTH_INPUT_WIDTH = 224
    SEG_INPUT_WIDTH = 320
    PROCESS_EVERY_N = 4
    DEPTH_EVERY_N = 15
    SEG_EVERY_N = 6
    CONF_THRESH = 0.35
    NEAR_THRESHOLD_M = 2.0
    EMA_ALPHA = 0.35
    ALERT_COOLDOWN = 3.0
    DISPLAY_WIDTH = 1920
    DISPLAY_HEIGHT = 960

CONFIG = Config()

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True