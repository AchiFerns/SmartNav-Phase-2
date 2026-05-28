#!/usr/bin/env python3
"""
SmartNav Phase 2 - STABLE & ACCURATE SEGMENTATION
Main application file. Run this file to start.
"""

import os
import time
import traceback

import cv2
import numpy as np
import torch
from ultralytics import YOLO

# Import components from our new files
from config import CONFIG
from depth_processor import DepthWorker
from segmentation_processor import StableSegmentationWorker
from app_helpers import (
    tts, 
    SmartAlertManager, 
    PathAnalyzer, 
    UIManager, 
    ema, 
    robust_depth_stat
)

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
    
    # Initialize our specific workers
    depth_worker = DepthWorker(CONFIG.DEPTH_MODEL, device, CONFIG.DEPTH_INPUT_WIDTH)
    seg_worker = StableSegmentationWorker(device)
    depth_worker.start()
    seg_worker.start()
    
    print("[System] Waiting for workers to initialize...")
    time.sleep(2.0)
    
    print(f"[System] Depth worker alive: {depth_worker.is_alive()}")
    print(f"[System] Seg worker alive: {seg_worker.is_alive()}")
    
    # Initialize helper classes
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
        traceback.print_c()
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