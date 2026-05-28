#!/usr/bin/env python3
import time
import threading
import queue
import traceback

import cv2
import numpy as np
import torch
import torch.nn.functional as F
# We will import CONFIG from our config.py file
# from config import CONFIG 
# Note: In this snippet, I'll use CONFIG.DEPTH_INPUT_WIDTH directly, 
# but in your real file, you'd uncomment the import above.
from config import CONFIG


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