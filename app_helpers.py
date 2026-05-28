#!/usr/bin/env python3
import time
import threading
from typing import Optional, Tuple, Dict, List
import cv2
import numpy as np

from config import CONFIG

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

# Create a single instance to be imported by main
tts = WindowsTTS()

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