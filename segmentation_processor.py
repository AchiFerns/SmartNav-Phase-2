#!/usr/bin/env python3
import time
import threading
import queue
import traceback
from typing import Optional, Tuple, Dict, List

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config import CONFIG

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