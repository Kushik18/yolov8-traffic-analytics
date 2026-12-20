"""
YOLO Object Detection and Tracking Module
"""
import cv2
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import time


@dataclass
class Detection:
    """Represents a single detection"""
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    class_name: str
    confidence: float
    class_id: int
    track_id: Optional[int] = None
    center: Tuple[int, int] = field(default=(0, 0))
    
    def __post_init__(self):
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) // 2, (y1 + y2) // 2)


class ObjectTracker:
    """Simple centroid-based object tracker"""
    
    def __init__(self, max_disappeared: int = 30):
        self.next_object_id = 0
        self.objects: Dict[int, Tuple[int, int]] = {}  # ID -> centroid
        self.disappeared: Dict[int, int] = {}  # ID -> frames disappeared
        self.max_disappeared = max_disappeared
        self.class_ids: Dict[int, int] = {}  # Track ID -> class ID
        
    def register(self, centroid: Tuple[int, int], class_id: int) -> int:
        """Register a new object"""
        object_id = self.next_object_id
        self.objects[object_id] = centroid
        self.disappeared[object_id] = 0
        self.class_ids[object_id] = class_id
        self.next_object_id += 1
        return object_id
    
    def deregister(self, object_id: int):
        """Remove an object from tracking"""
        del self.objects[object_id]
        del self.disappeared[object_id]
        if object_id in self.class_ids:
            del self.class_ids[object_id]
    
    def update(self, detections: List[Detection]) -> List[Detection]:
        """Update tracker with new detections, assign track IDs"""
        
        # If no detections, mark all existing objects as disappeared
        if len(detections) == 0:
            for object_id in list(self.disappeared.keys()):
                self.disappeared[object_id] += 1
                if self.disappeared[object_id] > self.max_disappeared:
                    self.deregister(object_id)
            return detections
        
        # Get centroids from current detections
        input_centroids = [d.center for d in detections]
        input_class_ids = [d.class_id for d in detections]
        
        # If no existing objects, register all
        if len(self.objects) == 0:
            for i, (centroid, class_id) in enumerate(zip(input_centroids, input_class_ids)):
                track_id = self.register(centroid, class_id)
                detections[i].track_id = track_id
            return detections
        
        # Match existing objects to detections using distance
        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())
        
        # Compute distance matrix
        D = np.zeros((len(object_centroids), len(input_centroids)))
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = np.sqrt((oc[0] - ic[0])**2 + (oc[1] - ic[1])**2)
        
        # Find minimum distance matches
        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]
        
        used_rows = set()
        used_cols = set()
        
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            
            # Only match if same class and reasonable distance
            object_id = object_ids[row]
            if (self.class_ids.get(object_id) == input_class_ids[col] and 
                D[row, col] < 100):  # Max distance threshold
                self.objects[object_id] = input_centroids[col]
                self.disappeared[object_id] = 0
                detections[col].track_id = object_id
                used_rows.add(row)
                used_cols.add(col)
        
        # Handle unmatched existing objects
        for row in set(range(len(object_ids))) - used_rows:
            object_id = object_ids[row]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                self.deregister(object_id)
        
        # Register new detections
        for col in set(range(len(input_centroids))) - used_cols:
            track_id = self.register(input_centroids[col], input_class_ids[col])
            detections[col].track_id = track_id
        
        return detections


class YOLODetector:
    """YOLO-based object detector with optional tracking"""
    
    def __init__(self, model_path: str = "yolov8s.pt", enable_tracking: bool = True,
                 track_buffer: int = 30):
        self.model = None
        self.model_path = model_path
        self.enable_tracking = enable_tracking
        self.tracker = ObjectTracker(max_disappeared=track_buffer) if enable_tracking else None
        self.class_names: Dict[int, str] = {}
        self._load_model()
        
    def _load_model(self):
        """Load YOLO model with error handling"""
        from ultralytics import YOLO  # imported here so the tracker works without torch
        try:
            self.model = YOLO(self.model_path)
            print(f"[OK] Model loaded successfully: {self.model_path}")
            
            # Check if CUDA is available
            import torch
            if torch.cuda.is_available():
                print(f"[OK] GPU acceleration enabled: {torch.cuda.get_device_name(0)}")
            else:
                print("[ALERT] Running on CPU (no GPU detected)")
                
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model: {e}")
    
    def detect(self, frame: np.ndarray, confidence_threshold: float = 0.4) -> List[Detection]:
        """Run detection on a frame"""
        if self.model is None:
            return []
        
        results = self.model(frame, verbose=False)
        detections = []
        
        for result in results:
            self.class_names = result.names
            
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < confidence_threshold:
                    continue
                
                x1, y1, x2, y2 = box.xyxy[0]
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                cls_id = int(box.cls[0])
                class_name = self.class_names.get(cls_id, "unknown")
                
                detection = Detection(
                    bbox=(x1, y1, x2, y2),
                    class_name=class_name,
                    confidence=conf,
                    class_id=cls_id
                )
                detections.append(detection)
        
        # Apply tracking if enabled
        if self.enable_tracking and self.tracker:
            detections = self.tracker.update(detections)
        
        return detections
    
    def get_color(self, class_id: int) -> Tuple[int, int, int]:
        """Generate consistent color for a class ID"""
        base_colors = [
            (255, 0, 0), (0, 255, 0), (0, 0, 255),
            (255, 255, 0), (255, 0, 255), (0, 255, 255),
            (128, 0, 0), (0, 128, 0), (0, 0, 128),
            (128, 128, 0), (128, 0, 128), (0, 128, 128)
        ]
        return base_colors[class_id % len(base_colors)]
    
    def draw_detections(self, frame: np.ndarray, detections: List[Detection],
                        show_tracking: bool = True) -> np.ndarray:
        """Draw bounding boxes and labels on frame"""
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = self.get_color(det.class_id)
            
            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label
            if show_tracking and det.track_id is not None:
                label = f"ID:{det.track_id} {det.class_name} {det.confidence:.2f}"
            else:
                label = f"{det.class_name} {det.confidence:.2f}"
            
            # Draw label background
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            
            # Draw label text
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 
                        0.6, (255, 255, 255), 2)
        
        return frame
