#!/usr/bin/env python3
"""
SmartNav Phase 2 - STABLE & ACCURATE SEGMENTATION
Complete working version with fixed jelly wobbling and better accuracy
"""

import os
import time
import threading
import queue
import traceback
from typing import Optional, Tuple, Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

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

# ==================== TTS - ENHANCED ====================
class WindowsTTS:
    def __init__(self):
        self.voice = None
        self.lock = threading.Lock()
        self.is_speaking = False
        self.last_alert_time = 0.0
        self.last_nav_announcement = 0.0
        self.nav_announcement_interval = 8.0
        self.min_alert_gap = 3.0
        self._initialize_voice()
    
    def _initialize_voice(self):
        try:
            import win32com.client
            self.voice = win32com.client.Dispatch("SAPI.SpVoice")
            self.voice.Rate = 2
            self.voice.Volume = 100
            self.voice.Speak("SmartNav Phase 2 initialized", 0)
            print("[TTS] ✓ Windows SAPI Ready")
            return True
        except Exception as e:
            print(f"[TTS] SAPI failed: {e}")
        
        try:
            import pyttsx3
            self.voice = pyttsx3.init('sapi5')
            self.voice.setProperty('rate', 180)
            self.voice.setProperty('volume', 1.0)
            self.voice.say("SmartNav initialized")
            self.voice.runAndWait()
            print("[TTS] ✓ pyttsx3 Ready")
            return True
        except Exception as e:
            print(f"[TTS] pyttsx3 failed: {e}")
        
        print("[TTS] ⚠ No TTS available - Silent mode")
        return False
    
    def speak(self, message: str, priority: bool = False) -> bool:
        """Speak message with priority handling"""
        if self.voice is None:
            return False
        
        with self.lock:
            current_time = time.time()
            
            if not priority and (current_time - self.last_alert_time) < self.min_alert_gap:
                return False
            
            try:
                if priority or not self.is_speaking:
                    self.is_speaking = True
                    
                    if hasattr(self.voice, 'Speak'):
                        self.voice.Speak(message, 1)
                        time.sleep(0.1)
                    else:
                        if priority:
                            self.voice.stop()
                        self.voice.say(message)
                        self.voice.runAndWait()
                    
                    self.last_alert_time = current_time
                    self.is_speaking = False
                    return True
                return False
            except Exception as e:
                print(f"[TTS] Error: {e}")
                self.is_speaking = False
                return False
    
    def announce_navigation(self, path_info: Dict, force: bool = False) -> bool:
        """Announce navigation guidance periodically"""
        current_time = time.time()
        
        if not force and (current_time - self.last_nav_announcement) < self.nav_announcement_interval:
            return False
        
        if path_info is None:
            return False
        
        best_dir = path_info.get('best_direction', 'unknown')
        free_space = path_info.get('free_space', 0.0)
        
        if best_dir == 'straight':
            if free_space > 0.4:
                message = "Path clear ahead, continue straight"
            else:
                message = "Narrow path ahead, continue carefully"
        elif best_dir == 'left':
            message = "Turn left for clear path"
        elif best_dir == 'right':
            message = "Turn right for clear path"
        elif best_dir == 'blocked':
            message = "Path blocked, stop and reassess"
        else:
            message = "Proceed with caution"
        
        self.last_nav_announcement = current_time
        return self.speak(message, priority=False)
    
    def announce_obstacle(self, label: str, distance: float, side: str) -> bool:
        """Announce obstacle with urgency based on distance"""
        current_time = time.time()
        
        if (current_time - self.last_alert_time) < 3.0:
            return False
        
        if distance < 1.0:
            message = f"Warning! {label} {side} at {distance:.1f} meters"
            return self.speak(message, priority=True)
        elif distance < 2.0:
            message = f"{label} {side} at {distance:.1f} meters"
            return self.speak(message, priority=False)
        return False

tts = WindowsTTS()

# ==================== DEPTH WORKER ====================
class DepthWorker(threading.Thread):
    def __init__(self, model_id: str, device: str, input_width: int):
        super().__init__(daemon=True, name="DepthWorker")
        self.device = torch.device(device)
        self.input_width = input_width
        self.fp16 = self.device.type == 'cuda'
        self.frame_queue = queue.Queue(maxsize=1)
        self.latest_depth = None
        self.depth_lock = threading.Lock()
        self._stop_event = threading.Event()
        self.model = None
        self.processor = None
        self._load_model(model_id)
    
    def _load_model(self, model_id: str):
        try:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            print(f"[Depth] Loading...")
            self.processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
            self.model.to(self.device).eval()
            if self.fp16:
                self.model = self.model.half()
            print(f"[Depth] ✓ Ready")
        except Exception as e:
            print(f"[Depth] ✗ Failed: {e}")
    
    def submit_frame(self, frame: np.ndarray):
        if self.model is None:
            return
        try:
            h, w = frame.shape[:2]
            new_h = int(h * self.input_width / w)
            resized = cv2.resize(frame, (self.input_width, new_h))
            self.frame_queue.put_nowait(resized)
        except queue.Full:
            pass
    
    def run(self):
        print("[Depth] Worker started")
        frame_count = 0
        while not self._stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=1.0)
                if self.model is None:
                    continue
                
                frame_count += 1
                
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                inputs = self.processor(images=rgb, return_tensors="pt")
                pixel_values = inputs.pixel_values.to(self.device)
                if self.fp16:
                    pixel_values = pixel_values.half()
                
                with torch.no_grad():
                    outputs = self.model(pixel_values=pixel_values)
                    pred = outputs.predicted_depth
                    if pred.dim() == 3:
                        pred = pred.unsqueeze(1)
                    
                    H, W = frame.shape[:2]
                    upsampled = F.interpolate(pred, size=(H, W), mode="bilinear", align_corners=False)
                    depth_map = upsampled[0, 0].cpu().float().numpy()
                
                with self.depth_lock:
                    self.latest_depth = (depth_map, (W, H))
                
                if frame_count % 10 == 0:
                    print(f"[Depth] Processed frame {frame_count} - Min: {depth_map.min():.3f}, Max: {depth_map.max():.3f}")
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[Depth] Error: {e}")
                traceback.print_exc()
        print("[Depth] Worker stopped")
    
    def get_latest_depth(self):
        with self.depth_lock:
            return self.latest_depth
    
    def stop(self):
        self._stop_event.set()

# ==================== STABLE SEGMENTATION WORKER ====================
class StableSegmentationWorker(threading.Thread):
    """
    STABLE & ACCURATE SEGMENTATION SYSTEM
    Fixes jelly wobbling and improves ground detection accuracy
    """
    def __init__(self, device: str):
        super().__init__(daemon=True, name="StableSegmentationWorker")
        self.device = torch.device(device)
        self.fp16 = self.device.type == 'cuda'
        self.frame_queue = queue.Queue(maxsize=1)
        self.seg_lock = threading.Lock()
        
        # Results storage
        self.latest_segmentation = np.zeros((CONFIG.TARGET_HEIGHT, CONFIG.TARGET_WIDTH), dtype=np.uint8)
        self.latest_walkable_prob = np.zeros((CONFIG.TARGET_HEIGHT, CONFIG.TARGET_WIDTH), dtype=np.float32)
        self.latest_obstacle_prob = np.zeros((CONFIG.TARGET_HEIGHT, CONFIG.TARGET_WIDTH), dtype=np.float32)
        
        # STRONG temporal smoothing to prevent jelly effect
        self.temporal_window = 8  # Larger window = more stable
        self.walkable_history = []
        self.obstacle_history = []
        
        # Fixed thresholds (no adaptation to prevent wobbling)
        self.walkable_threshold = 0.40  # Higher = more strict
        self.obstacle_threshold = 0.45  # Higher = less false positives
        
        self._stop_event = threading.Event()
        self.model = None
        self.frame_count = 0
        
        # Previous frame for motion compensation
        self.prev_walkable = None
        self.prev_obstacle = None
        
        # Stable ground color profiles (tested values)
        self.ground_colors = {
            'dark_floor': ([0, 0, 10], [180, 80, 110]),
            'gray_floor': ([0, 0, 60], [180, 40, 180]),
            'light_floor': ([0, 0, 130], [180, 30, 250]),
            'brown_floor': ([8, 30, 50], [25, 200, 200]),
        }
        
        self._load_model()
    
    def _load_model(self):
        """Load best single model for stability"""
        print(f"[StableSeg] Loading model on {self.device}...")
        
        try:
            # Use ResNet50 - most accurate
            self.model = torch.hub.load(
                'pytorch/vision:v0.15.2',
                'deeplabv3_resnet50',
                weights='DEFAULT',
                verbose=False
            )
            self.model.to(self.device).eval()
            if self.fp16:
                self.model = self.model.half()
            print("[StableSeg] ✓ DeepLabV3 ResNet50 loaded")
        except Exception as e:
            print(f"[StableSeg] ML loading failed: {e}")
            print("[StableSeg] Using Stable CV mode")
    
    def _stable_preprocessing(self, frame: np.ndarray) -> dict:
        """Minimal preprocessing to avoid introducing noise"""
        # Gentle CLAHE
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        # Gentle bilateral filter
        enhanced = cv2.bilateralFilter(enhanced, 7, 50, 50)
        
        return {
            'enhanced': enhanced,
            'hsv': cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV),
            'gray': cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        }
    
    def _detect_ground_stable(self, frame_dict: dict) -> np.ndarray:
        """Highly stable ground detection"""
        h, w = frame_dict['gray'].shape
        hsv = frame_dict['hsv']
        gray = frame_dict['gray']
        
        # === COLOR DETECTION ===
        color_mask = np.zeros((h, w), dtype=np.uint8)
        
        for name, (lower, upper) in self.ground_colors.items():
            mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
            color_mask = cv2.bitwise_or(color_mask, mask)
        
        # === TEXTURE DETECTION (stable version) ===
        # Ground = low texture variance
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        texture_diff = cv2.absdiff(gray, blur)
        _, low_texture = cv2.threshold(texture_diff, 12, 255, cv2.THRESH_BINARY_INV)
        
        # === GEOMETRIC PRIOR ===
        # Ground is in lower 60% of frame
        ground_region = np.zeros((h, w), dtype=np.uint8)
        start_y = int(h * 0.40)
        
        # Strong vertical gradient
        for y in range(start_y, h):
            strength = int(255 * ((y - start_y) / (h - start_y)) ** 0.5)
            ground_region[y, :] = strength
        
        # === FUSION ===
        # Combine with fixed weights
        walkable = np.zeros((h, w), dtype=np.float32)
        walkable += color_mask.astype(np.float32) / 255.0 * 0.35
        walkable += low_texture.astype(np.float32) / 255.0 * 0.30
        walkable += ground_region.astype(np.float32) / 255.0 * 0.35
        
        walkable = np.clip(walkable, 0, 1)
        
        # STRONG morphological smoothing for stability
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        walkable_uint8 = (walkable * 255).astype(np.uint8)
        walkable_uint8 = cv2.morphologyEx(walkable_uint8, cv2.MORPH_CLOSE, kernel, iterations=2)
        walkable_uint8 = cv2.morphologyEx(walkable_uint8, cv2.MORPH_OPEN, kernel)
        
        # Heavy Gaussian blur for smooth boundaries
        walkable_uint8 = cv2.GaussianBlur(walkable_uint8, (15, 15), 3)
        
        return walkable_uint8.astype(np.float32) / 255.0
    
    def _detect_obstacles_stable(self, frame_dict: dict, walkable_mask: np.ndarray) -> np.ndarray:
        """Stable obstacle detection"""
        h, w = frame_dict['gray'].shape
        gray = frame_dict['gray']
        hsv = frame_dict['hsv']
        
        obstacle = np.zeros((h, w), dtype=np.float32)
        
        # === EDGE DETECTION (single scale for stability) ===
        edges = cv2.Canny(gray, 60, 180)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edges = cv2.dilate(edges, kernel, iterations=2)
        
        obstacle += edges.astype(np.float32) / 255.0 * 0.30
        
        # === VERTICAL GRADIENTS ===
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
        sobel_y_abs = np.abs(sobel_y)
        sobel_y_norm = np.clip(sobel_y_abs / 100.0, 0, 1)
        
        obstacle += sobel_y_norm * 0.25
        
        # === COLOR CUES ===
        s_channel = hsv[:, :, 1]
        v_channel = hsv[:, :, 2]
        
        # High saturation (colorful objects)
        _, high_sat = cv2.threshold(s_channel, 70, 255, cv2.THRESH_BINARY)
        obstacle += high_sat.astype(np.float32) / 255.0 * 0.20
        
        # Brightness extremes
        _, very_bright = cv2.threshold(v_channel, 230, 255, cv2.THRESH_BINARY)
        _, very_dark = cv2.threshold(v_channel, 30, 255, cv2.THRESH_BINARY_INV)
        extreme = cv2.bitwise_or(very_bright, very_dark)
        obstacle += extreme.astype(np.float32) / 255.0 * 0.15
        
        # === GEOMETRIC PRIOR ===
        # Obstacles in upper portion
        upper_region = int(h * 0.60)
        y_weight = np.ones((h, w), dtype=np.float32)
        for y in range(h):
            if y < upper_region:
                y_weight[y, :] = 1.2
            else:
                y_weight[y, :] = 0.3 * (h - y) / (h - upper_region)
        
        obstacle *= y_weight
        
        # === REMOVE WHERE GROUND DETECTED ===
        # This is KEY to prevent red jelly on ground
        obstacle *= (1.0 - walkable_mask * 0.85)
        
        obstacle = np.clip(obstacle, 0, 1)
        
        # STRONG smoothing for stability
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
        obstacle_uint8 = (obstacle * 255).astype(np.uint8)
        obstacle_uint8 = cv2.morphologyEx(obstacle_uint8, cv2.MORPH_CLOSE, kernel)
        
        # Heavy blur for smooth stable boundaries
        obstacle_uint8 = cv2.GaussianBlur(obstacle_uint8, (13, 13), 2.5)
        
        # Remove small noise
        _, obstacle_uint8 = cv2.threshold(obstacle_uint8, 30, 255, cv2.THRESH_TOZERO)
        
        return obstacle_uint8.astype(np.float32) / 255.0
    
    def _ml_inference(self, frame_dict: dict) -> tuple:
        """ML inference with stability focus"""
        if self.model is None:
            return None, None
        
        try:
            enhanced = frame_dict['enhanced']
            rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
            
            # Prepare tensor
            rgb_tensor = torch.from_numpy(rgb).float() / 255.0
            rgb_tensor = rgb_tensor.permute(2, 0, 1).unsqueeze(0)
            
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            rgb_tensor = (rgb_tensor - mean) / std
            
            rgb_tensor = rgb_tensor.to(self.device)
            if self.fp16:
                rgb_tensor = rgb_tensor.half()
            
            with torch.no_grad():
                output = self.model(rgb_tensor)['out']
                probs = F.softmax(output, dim=1)[0]
                
                # Road, sidewalk, floor
                walkable_classes = [0, 1, 3]
                walk_prob = torch.zeros_like(probs[0])
                for cls in walkable_classes:
                    if cls < probs.shape[0]:
                        walk_prob = torch.maximum(walk_prob, probs[cls])
                
                # Person, car, furniture, wall, fence, etc
                obstacle_classes = [15, 7, 2, 6, 11, 13, 14, 19, 20]
                obst_prob = torch.zeros_like(probs[0])
                for cls in obstacle_classes:
                    if cls < probs.shape[0]:
                        obst_prob = torch.maximum(obst_prob, probs[cls])
                
                walk_np = walk_prob.cpu().float().numpy()
                obst_np = obst_prob.cpu().float().numpy()
                
                # Heavy smoothing on ML output
                walk_np = cv2.GaussianBlur(walk_np, (11, 11), 2)
                obst_np = cv2.GaussianBlur(obst_np, (11, 11), 2)
                
                return walk_np, obst_np
        
        except Exception as e:
            print(f"[StableSeg] ML inference error: {e}")
            return None, None
    
    def _apply_temporal_smoothing(self, walkable: np.ndarray, obstacle: np.ndarray) -> tuple:
        """STRONG temporal smoothing to eliminate jelly effect"""
        
        # Add to history
        self.walkable_history.append(walkable.copy())
        self.obstacle_history.append(obstacle.copy())
        
        # Maintain window size
        if len(self.walkable_history) > self.temporal_window:
            self.walkable_history.pop(0)
            self.obstacle_history.pop(0)
        
        # Need at least 3 frames for smoothing
        if len(self.walkable_history) < 3:
            return walkable, obstacle
        
        # EXPONENTIAL WEIGHTED AVERAGE (recent frames matter more but all contribute)
        n = len(self.walkable_history)
        weights = np.exp(np.linspace(-2, 0, n))  # Exponential growth
        weights = weights / weights.sum()
        
        # Weighted average
        walkable_smooth = np.zeros_like(walkable)
        obstacle_smooth = np.zeros_like(obstacle)
        
        for i, w in enumerate(weights):
            walkable_smooth += self.walkable_history[i] * w
            obstacle_smooth += self.obstacle_history[i] * w
        
        # ADDITIONAL: Blend with previous frame for ultra-stability
        if self.prev_walkable is not None:
            alpha = 0.3  # 30% current, 70% previous
            walkable_smooth = alpha * walkable_smooth + (1 - alpha) * self.prev_walkable
            obstacle_smooth = alpha * obstacle_smooth + (1 - alpha) * self.prev_obstacle
        
        # Store for next frame
        self.prev_walkable = walkable_smooth.copy()
        self.prev_obstacle = obstacle_smooth.copy()
        
        return walkable_smooth, obstacle_smooth
    
    def _run_inference(self, frame: np.ndarray) -> tuple:
        """Complete stable inference pipeline"""
        h, w = frame.shape[:2]
        
        # Preprocess
        frame_dict = self._stable_preprocessing(frame)
        
        # CV detection
        walkable_cv = self._detect_ground_stable(frame_dict)
        obstacle_cv = self._detect_obstacles_stable(frame_dict, walkable_cv)
        
        # ML detection
        walkable_ml, obstacle_ml = self._ml_inference(frame_dict)
        
        # Fusion
        if walkable_ml is not None:
            # 60% ML, 40% CV (ML is more accurate when available)
            walkable_prob = walkable_ml * 0.60 + walkable_cv * 0.40
            obstacle_prob = obstacle_ml * 0.60 + obstacle_cv * 0.40
        else:
            walkable_prob = walkable_cv
            obstacle_prob = obstacle_cv
        
        # CRITICAL: Temporal smoothing to prevent jelly wobbling
        walkable_prob, obstacle_prob = self._apply_temporal_smoothing(walkable_prob, obstacle_prob)
        
        # Create segmentation map with FIXED thresholds
        seg_map = np.zeros((h, w), dtype=np.uint8)
        seg_map[walkable_prob > self.walkable_threshold] = 1
        seg_map[obstacle_prob > self.obstacle_threshold] = 2
        
        # Final morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        seg_map = cv2.morphologyEx(seg_map, cv2.MORPH_OPEN, kernel)
        seg_map = cv2.morphologyEx(seg_map, cv2.MORPH_CLOSE, kernel)
        
        return seg_map, walkable_prob, obstacle_prob
    
    def submit_frame(self, frame: np.ndarray):
        try:
            h, w = frame.shape[:2]
            new_h = int(h * CONFIG.SEG_INPUT_WIDTH / w)
            resized = cv2.resize(frame, (CONFIG.SEG_INPUT_WIDTH, new_h))
            self.frame_queue.put_nowait(resized)
        except queue.Full:
            pass
    
    def run(self):
        print(f"[StableSeg] Worker started - Optimized for stability")
        
        while not self._stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=0.5)
                self.frame_count += 1
                
                # Run inference
                seg_map, walkable_prob, obstacle_prob = self._run_inference(frame)
                
                # Resize to target
                seg_map = cv2.resize(seg_map, (CONFIG.TARGET_WIDTH, CONFIG.TARGET_HEIGHT),
                                    interpolation=cv2.INTER_NEAREST)
                walkable_prob = cv2.resize(walkable_prob, (CONFIG.TARGET_WIDTH, CONFIG.TARGET_HEIGHT),
                                          interpolation=cv2.INTER_LINEAR)
                obstacle_prob = cv2.resize(obstacle_prob, (CONFIG.TARGET_WIDTH, CONFIG.TARGET_HEIGHT),
                                          interpolation=cv2.INTER_LINEAR)
                
                # Update results
                with self.seg_lock:
                    self.latest_segmentation = seg_map
                    self.latest_walkable_prob = walkable_prob
                    self.latest_obstacle_prob = obstacle_prob
                
                # Logging
                if self.frame_count % 30 == 0:
                    walk_pct = np.mean(seg_map == 1) * 100
                    obst_pct = np.mean(seg_map == 2) * 100
                    unknown_pct = np.mean(seg_map == 0) * 100
                    print(f"[StableSeg] Frame {self.frame_count} | " +
                          f"Walkable: {walk_pct:.1f}% | Obstacle: {obst_pct:.1f}% | Unknown: {unknown_pct:.1f}%")
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"[StableSeg] Error: {e}")
                traceback.print_exc()
        
        print("[StableSeg] Worker stopped")
    
    def get_latest_results(self) -> tuple:
        with self.seg_lock:
            return (
                self.latest_segmentation.copy(),
                self.latest_walkable_prob.copy(),
                self.latest_obstacle_prob.copy()
            )
    
    def stop(self):
        self._stop_event.set()

# ==================== ALERT MANAGER ====================
class SmartAlertManager:
    """Manages alerts with 3-second cooldown"""
    def __init__(self):
        self.tracked_objects = {}
        self.global_last_alert = 0.0
        self.alert_count = 0
        self.lock = threading.Lock()
        self.cooldown = 3.0
    
    def should_alert(self, label: str, x1: int, y1: int, x2: int, y2: int, distance: float) -> bool:
        """Check if object should trigger an alert"""
        with self.lock:
            now = time.time()
            
            if (now - self.global_last_alert) < self.cooldown:
                return False
            
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            obj_key = f"{label}_{cx//100}_{cy//100}"
            
            if obj_key not in self.tracked_objects:
                self.tracked_objects[obj_key] = {
                    'first_seen': now,
                    'last_alert': now,
                    'distance': distance
                }
                self.global_last_alert = now
                self.alert_count += 1
                return True
            
            obj_data = self.tracked_objects[obj_key]
            time_since_alert = now - obj_data['last_alert']
            distance_change = abs(distance - obj_data['distance'])
            
            if time_since_alert > self.cooldown and distance_change > 0.3:
                obj_data['last_alert'] = now
                obj_data['distance'] = distance
                self.global_last_alert = now
                self.alert_count += 1
                return True
            
            return False
    
    def cleanup_old(self):
        """Remove old tracked objects"""
        with self.lock:
            now = time.time()
            old_keys = [k for k, v in self.tracked_objects.items() 
                       if (now - v['first_seen']) > 10.0]
            for k in old_keys:
                del self.tracked_objects[k]

# ==================== PATH ANALYZER ====================
class PathAnalyzer:
    def __init__(self):
        self.temporal_buffer = []
        self.buffer_size = 5
    
    def analyze(self, seg_map, walkable_prob, obstacle_prob, depth_map=None):
        if walkable_prob is None:
            return None
        
        h, w = CONFIG.TARGET_HEIGHT, CONFIG.TARGET_WIDTH
        
        result = {
            'walkable_mask': None,
            'obstacle_mask': None,
            'left_clear': False,
            'center_clear': False,
            'right_clear': False,
            'best_direction': 'unknown',
            'confidence': 0.5,
            'path_width': 0,
            'free_space': 0.0
        }
        
        try:
            walkable_mask = (walkable_prob > 0.3).astype(np.uint8) * 255
            obstacle_mask = (obstacle_prob > 0.3).astype(np.uint8) * 255
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            walkable_mask = cv2.morphologyEx(walkable_mask, cv2.MORPH_CLOSE, kernel)
            
            walkable_mask[obstacle_mask > 128] = 0
            
            start_y = int(h * 0.4)
            path_region = walkable_mask[start_y:, :]
            
            w_third = w // 3
            left = path_region[:, :w_third]
            center = path_region[:, w_third:2*w_third]
            right = path_region[:, 2*w_third:]
            
            threshold = 0.15
            left_pct = np.sum(left > 128) / max(left.size, 1)
            center_pct = np.sum(center > 128) / max(center.size, 1)
            right_pct = np.sum(right > 128) / max(right.size, 1)
            
            result['left_clear'] = left_pct > threshold
            result['center_clear'] = center_pct > threshold
            result['right_clear'] = right_pct > threshold
            
            if center_pct > 0.25:
                result['best_direction'] = 'straight'
            elif left_pct > right_pct and left_pct > 0.15:
                result['best_direction'] = 'left'
            elif right_pct > left_pct and right_pct > 0.15:
                result['best_direction'] = 'right'
            else:
                result['best_direction'] = 'blocked'
            
            result['free_space'] = np.sum(walkable_mask > 128) / max(walkable_mask.size, 1)
            result['confidence'] = max(left_pct, center_pct, right_pct)
            
            result['walkable_mask'] = walkable_mask
            result['obstacle_mask'] = obstacle_mask
            
        except Exception as e:
            print(f"[PathAnalyzer] Error: {e}")
        
        return result
    
    def generate_instruction(self, path_info, detections):
        if path_info is None:
            return "🔄 Initializing..."
        
        parts = []
        best_dir = path_info.get('best_direction', 'unknown')
        free_space = path_info.get('free_space', 0.0)
        
        if best_dir == 'straight':
            parts.append("✅ CLEAR PATH")
        elif best_dir == 'left':
            parts.append("⬅️ GO LEFT")
        elif best_dir == 'right':
            parts.append("➡️ GO RIGHT")
        elif best_dir == 'blocked':
            parts.append("🛑 BLOCKED")
        
        if free_space > 0.3:
            parts.append("[Wide]")
        elif free_space > 0.15:
            parts.append("[Clear]")
        else:
            parts.append("[Tight]")
        
        if detections:
            dangerous = [d for d in detections if d.get('dangerous')]
            if dangerous:
                closest = min(dangerous, key=lambda x: x['distance'])
                parts.append(f"⚠️ {closest['label']} {closest['distance']:.1f}m")
        
        return " | ".join(parts)

# ==================== UI MANAGER ====================
class UIManager:
    def __init__(self):
        self.current_detections = []
        self.current_stats = {}
        self.path_instruction = ""
        self.system_uptime = time.time()
        self.colors = {
            'bg_dark': (20, 20, 20),
            'bg_panel': (35, 35, 35),
            'border': (100, 100, 100),
            'text_primary': (255, 255, 255),
            'text_secondary': (180, 180, 180),
            'green': (0, 255, 100),
            'yellow': (255, 200, 0),
            'red': (255, 60, 60),
            'cyan': (0, 200, 255),
            'orange': (255, 150, 0),
        }
        self.display_buffer = np.zeros((CONFIG.DISPLAY_HEIGHT, CONFIG.DISPLAY_WIDTH, 3), dtype=np.uint8)
    
    def update(self, detections, stats, instruction):
        self.current_detections = detections
        self.current_stats = stats
        self.path_instruction = instruction
    
    def _draw_panel(self, x, y, w, h, title=""):
        cv2.rectangle(self.display_buffer, (x, y), (x + w, y + h), self.colors['bg_panel'], -1)
        cv2.rectangle(self.display_buffer, (x, y), (x + w, y + h), self.colors['border'], 2)
        
        if title:
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(title, font, 0.6, 1)
            title_x, title_y = x + 10, y - 15
            cv2.rectangle(self.display_buffer, (title_x, title_y), (title_x + tw + 20, title_y + th + 10), self.colors['bg_dark'], -1)
            cv2.putText(self.display_buffer, title, (title_x + 10, y - 5), font, 0.6, self.colors['text_primary'], 1)
    
    def _draw_detection_box(self, x1, y1, x2, y2, label, distance, is_dangerous):
        color = self.colors['red'] if is_dangerous else self.colors['cyan']
        thickness = 3 if is_dangerous else 2
        cv2.rectangle(self.display_buffer, (x1, y1), (x2, y2), color, thickness)
        
        label_text = f"{label.upper()} {distance:.1f}m"
        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw, th), _ = cv2.getTextSize(label_text, font, 0.5, 1)
        label_y = y1 - 5 if y1 > 30 else y2 + 20
        cv2.rectangle(self.display_buffer, (x1, label_y - th - 4), (x1 + tw + 8, label_y + 4), (0, 0, 0), -1)
        cv2.putText(self.display_buffer, label_text, (x1 + 4, label_y), font, 0.5, color, 1)
    
    def _create_seg_viz(self, path_info, walkable_prob, obstacle_prob):
        """CREATE CLEAN SEGMENTATION VISUALIZATION"""
        viz = np.zeros((CONFIG.TARGET_HEIGHT, CONFIG.TARGET_WIDTH, 3), dtype=np.uint8)
        
        if walkable_prob is None or obstacle_prob is None:
            cv2.putText(viz, "INITIALIZING...", (180, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)
            return viz
        
        try:
            viz[:, :] = (20, 20, 20)
            
            walkable_mask = (walkable_prob > 0.40).astype(np.uint8) * 255
            viz[:, :, 1] = np.maximum(viz[:, :, 1], walkable_mask)
            
            obstacle_mask = (obstacle_prob > 0.45).astype(np.uint8) * 255
            viz[obstacle_mask > 128] = (0, 0, 255)
            
            h, w = viz.shape[:2]
            
            cv2.line(viz, (0, int(h * 0.4)), (w, int(h * 0.4)), (100, 100, 100), 1)
            
            if path_info:
                walkable_mask_full = path_info.get('walkable_mask')
                obstacle_mask_full = path_info.get('obstacle_mask')
                
                if walkable_mask_full is not None:
                    contours, _ = cv2.findContours(walkable_mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(viz, contours, -1, self.colors['green'], 2)
                
                if obstacle_mask_full is not None:
                    contours, _ = cv2.findContours(obstacle_mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(viz, contours, -1, (0, 0, 200), 2)
                
                confidence = path_info.get('confidence', 0.0)
                conf_text = f"Confidence: {int(confidence * 100)}%"
                conf_color = self.colors['green'] if confidence > 0.5 else self.colors['yellow']
                cv2.putText(viz, conf_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)
        
        except Exception as e:
            print(f"[UI] Seg viz error: {e}")
            cv2.putText(viz, "ERROR", (250, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        return viz
    
    def draw(self, camera_frame, depth_map, path_info, walkable_prob, obstacle_prob):
        self.display_buffer.fill(30)
        
        margin, spacing = 15, 15
        top_bar_h, bottom_bar_h = 70, 50
        
        available_width = CONFIG.DISPLAY_WIDTH - (2 * margin) - (2 * spacing)
        panel_width = available_width // 3
        available_height = CONFIG.DISPLAY_HEIGHT - top_bar_h - bottom_bar_h - (2 * margin)
        
        panel_y = top_bar_h + margin
        left_x = margin
        center_x = margin + panel_width + spacing
        right_x = margin + (2 * (panel_width + spacing))
        
        self._draw_panel(left_x, panel_y, panel_width, available_height, "CAMERA FEED")
        self._draw_panel(center_x, panel_y, panel_width, available_height, "DEPTH MAP")
        self._draw_panel(right_x, panel_y, panel_width, available_height, "PATH ANALYSIS")
        
        padding = 10
        content_w = panel_width - (2 * padding)
        content_h = available_height - (2 * padding)
        
        cam_resized = cv2.resize(camera_frame, (content_w, content_h))
        cam_x = left_x + padding
        cam_y = panel_y + padding
        self.display_buffer[cam_y:cam_y + content_h, cam_x:cam_x + content_w] = cam_resized
        
        scale_x = content_w / CONFIG.TARGET_WIDTH
        scale_y = content_h / CONFIG.TARGET_HEIGHT
        for det in self.current_detections:
            x1, y1, x2, y2 = det['box']
            x1_s = int(cam_x + x1 * scale_x)
            y1_s = int(cam_y + y1 * scale_y)
            x2_s = int(cam_x + x2 * scale_x)
            y2_s = int(cam_y + y2 * scale_y)
            self._draw_detection_box(x1_s, y1_s, x2_s, y2_s, det['label'], det['distance'], det['dangerous'])
        
        if depth_map is not None:
            depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8UC1)
            depth_colored = cv2.applyColorMap(depth_norm, cv2.COLORMAP_JET)
            depth_resized = cv2.resize(depth_colored, (content_w, content_h))
            depth_x = center_x + padding
            depth_y = panel_y + padding
            self.display_buffer[depth_y:depth_y + content_h, depth_x:depth_x + content_w] = depth_resized
        else:
            depth_x = center_x + padding
            depth_y = panel_y + padding
            cv2.putText(self.display_buffer, "Depth Loading...", (depth_x + content_w // 2 - 80, depth_y + content_h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (100, 100, 100), 2)
        
        seg_viz = self._create_seg_viz(path_info, walkable_prob, obstacle_prob)
        seg_resized = cv2.resize(seg_viz, (content_w, content_h))
        seg_x = right_x + padding
        seg_y = panel_y + padding
        self.display_buffer[seg_y:seg_y + content_h, seg_x:seg_x + content_w] = seg_resized
        
        self._draw_status_bars(top_bar_h, bottom_bar_h)
        
        return self.display_buffer
    
    def _draw_status_bars(self, top_h, bottom_h):
        # Top bar
        cv2.rectangle(self.display_buffer, (10, 10), (CONFIG.DISPLAY_WIDTH - 10, top_h - 5), self.colors['bg_panel'], -1)
        cv2.rectangle(self.display_buffer, (10, 10), (CONFIG.DISPLAY_WIDTH - 10, top_h - 5), self.colors['border'], 2)
        cv2.putText(self.display_buffer, "SMARTNAV PHASE 2 - STABLE SEGMENTATION", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors['text_primary'], 2)
        
        stats_text = f"Objects: {self.current_stats.get('Objects', 0)} | Dangerous: {self.current_stats.get('Dangerous', 0)} | FPS: {self.current_stats.get('FPS', '0')}"
        cv2.putText(self.display_buffer, stats_text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['text_secondary'], 1)
        
        runtime = int(time.time() - self.system_uptime)
        runtime_text = f"Runtime: {runtime // 60:02d}:{runtime % 60:02d}"
        cv2.putText(self.display_buffer, runtime_text, (CONFIG.DISPLAY_WIDTH - 180, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.colors['cyan'], 1)
        
        # Bottom bar
        bottom_y = CONFIG.DISPLAY_HEIGHT - bottom_h
        cv2.rectangle(self.display_buffer, (10, bottom_y), (CONFIG.DISPLAY_WIDTH - 10, CONFIG.DISPLAY_HEIGHT - 10), self.colors['bg_panel'], -1)
        cv2.rectangle(self.display_buffer, (10, bottom_y), (CONFIG.DISPLAY_WIDTH - 10, CONFIG.DISPLAY_HEIGHT - 10), self.colors['border'], 2)

# ==================== HELPER FUNCTIONS ====================
def ema(prev, new, alpha=CONFIG.EMA_ALPHA):
    return new if prev is None else (alpha * new + (1 - alpha) * prev)

def robust_depth_stat(roi):
    if roi is None or roi.size == 0:
        return None
    vals = roi[np.isfinite(roi)]
    return float(np.percentile(vals, 20)) if vals.size > 0 else None

# ==================== MAIN ====================
def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("=" * 80)
    print("SMARTNAV PHASE 2 - STABLE SEGMENTATION VERSION")
    print("=" * 80)
    print(f"[System] Device: {device}")
    print(f"[System] OpenCV: {cv2.__version__}")
    print(f"[System] PyTorch: {torch.__version__}")
    
    print("\n[System] Initializing...")
    
    try:
        yolo = YOLO(CONFIG.YOLO_MODEL)
        print(f"[YOLO] ✓ Loaded")
    except Exception as e:
        print(f"[YOLO] ✗ Failed: {e}")
        return 1
    
    depth_worker = DepthWorker(CONFIG.DEPTH_MODEL, device, CONFIG.DEPTH_INPUT_WIDTH)
    seg_worker = StableSegmentationWorker(device)
    depth_worker.start()
    seg_worker.start()
    
    print("[System] Waiting for workers to initialize...")
    time.sleep(2.0)
    
    print(f"[System] Depth worker alive: {depth_worker.is_alive()}")
    print(f"[System] Seg worker alive: {seg_worker.is_alive()}")
    
    alert_manager = SmartAlertManager()
    ui_manager = UIManager()
    path_analyzer = PathAnalyzer()
    
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[Camera] ✗ Failed")
        depth_worker.stop()
        seg_worker.stop()
        return 1
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    print(f"[Camera] ✓ Opened")
    
    last_distances = {}
    frame_count = 0
    fps_start = time.time()
    current_fps = 0.0
    depth_map = None
    path_info = None
    walkable_prob = None
    obstacle_prob = None
    
    print("\n[System] ✓ Ready! Press 'q' to quit, 'c' for screenshot")
    tts.speak("SmartNav ready")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[Camera] Failed to read frame")
                break
            
            frame_count += 1
            target_frame = cv2.resize(frame, (CONFIG.TARGET_WIDTH, CONFIG.TARGET_HEIGHT))
            
            if frame_count % 30 == 0:
                elapsed = time.time() - fps_start
                current_fps = 30.0 / max(elapsed, 0.001)
                fps_start = time.time()
                print(f"[Main] FPS: {current_fps:.1f}")
            
            should_process = (frame_count % CONFIG.PROCESS_EVERY_N == 0)
            
            if should_process:
                try:
                    results = yolo(target_frame, imgsz=CONFIG.TARGET_WIDTH, conf=CONFIG.CONF_THRESH, verbose=False)[0]
                except Exception as e:
                    print(f"[YOLO] Error: {e}")
                    results = type('obj', (object,), {'boxes': []})()
                
                if frame_count % CONFIG.DEPTH_EVERY_N == 0:
                    depth_worker.submit_frame(target_frame)
                
                if frame_count % CONFIG.SEG_EVERY_N == 0:
                    seg_worker.submit_frame(target_frame)
                
                depth_result = depth_worker.get_latest_depth()
                if depth_result is not None:
                    depth_map_small, (orig_w, orig_h) = depth_result
                    if depth_map_small is not None and depth_map_small.size > 0:
                        depth_map = cv2.resize(depth_map_small, (CONFIG.TARGET_WIDTH, CONFIG.TARGET_HEIGHT), interpolation=cv2.INTER_LINEAR)
                        
                        if frame_count % 60 == 0:
                            print(f"[Main] Depth map OK - Shape: {depth_map.shape}, Range: [{depth_map.min():.3f}, {depth_map.max():.3f}]")
                
                seg_map, walkable_prob, obstacle_prob = seg_worker.get_latest_results()
                
                if frame_count % 30 == 0:
                    print(f"[Main] Seg data - Walkable: {np.mean(walkable_prob):.3f}, Obstacle: {np.mean(obstacle_prob):.3f}")
                
                path_info = path_analyzer.analyze(seg_map, walkable_prob, obstacle_prob, depth_map)
                
                detections = []
                dangerous_count = 0
                
                for box in results.boxes:
                    try:
                        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                        if x2 <= x1 or y2 <= y1:
                            continue
                        
                        label = yolo.model.names.get(int(box.cls[0].item()), "object")
                        
                        raw_depth = None
                        if depth_map is not None:
                            roi = depth_map[y1:y2, x1:x2]
                            raw_depth = robust_depth_stat(roi)
                        
                        if raw_depth is None:
                            rel_h = (y2 - y1) / CONFIG.TARGET_HEIGHT
                            raw_depth = 1.0 if rel_h > 0.5 else 0.5
                        
                        dist_m = np.clip(2.0 / (raw_depth + 1e-6), 0.2, 200.0)
                        
                        cx = (x1 + x2) / 2
                        ema_key = f"{label}_{int(cx) // 80}"
                        dist_m = ema(last_distances.get(ema_key), dist_m)
                        last_distances[ema_key] = dist_m
                        
                        is_dangerous = dist_m <= CONFIG.NEAR_THRESHOLD_M
                        if is_dangerous:
                            dangerous_count += 1
                        
                        detections.append({
                            'box': (x1, y1, x2, y2),
                            'label': label,
                            'distance': dist_m,
                            'dangerous': is_dangerous
                        })
                        
                        if is_dangerous and alert_manager.should_alert(label, x1, y1, x2, y2, dist_m):
                            cx_ratio = cx / CONFIG.TARGET_WIDTH
                            if cx_ratio < 0.4:
                                side = "on your right"
                            elif cx_ratio > 0.6:
                                side = "on your left"
                            else:
                                side = "directly ahead"
                            
                            tts.announce_obstacle(label, dist_m, side)
                    
                    except Exception as e:
                        print(f"[Detection] Error: {e}")
                        continue
                
                nav_instruction = path_analyzer.generate_instruction(path_info, detections)
                
                tts.announce_navigation(path_info, force=False)
                
                stats = {
                    'Objects': len(results.boxes),
                    'Dangerous': dangerous_count,
                    'FPS': f"{current_fps:.1f}"
                }
                ui_manager.update(detections, stats, nav_instruction)
                
                if frame_count % 150 == 0:
                    alert_manager.cleanup_old()
            
            display_frame = ui_manager.draw(
                target_frame,
                depth_map,
                path_info,
                walkable_prob,
                obstacle_prob
            )
            
            cv2.imshow("SmartNav Phase 2", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("\n[System] Shutting down...")
                break
            elif key == ord('c'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"smartnav_{timestamp}.png"
                cv2.imwrite(filename, display_frame)
                print(f"[System] Screenshot: {filename}")
    
    except KeyboardInterrupt:
        print("\n[System] Interrupted")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        traceback.print_exc()
    finally:
        print("[System] Cleaning up...")
        depth_worker.stop()
        seg_worker.stop()
        depth_worker.join(timeout=2.0)
        seg_worker.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()
        print("[System] ✓ Exit")
        
        return 0

if __name__ == "__main__":
    exit(main())