"""
Video Recording and CSV Logging Module
"""
import cv2
import csv
import os
from datetime import datetime
from typing import List, Optional, Tuple
from dataclasses import dataclass
import numpy as np
from detector import Detection


class VideoRecorder:
    """Records video output to file"""
    
    def __init__(self, output_path: str, fps: int = 30, 
                 codec: str = "mp4v", frame_size: Optional[Tuple[int, int]] = None):
        self.output_path = output_path
        self.fps = fps
        self.codec = codec
        self.frame_size = frame_size
        self.writer: Optional[cv2.VideoWriter] = None
        self.is_recording = False
        self.frames_written = 0
        
    def start(self, frame: np.ndarray):
        """Start recording with frame dimensions from first frame"""
        if self.frame_size is None:
            h, w = frame.shape[:2]
            self.frame_size = (w, h)
        
        fourcc = cv2.VideoWriter_fourcc(*self.codec)
        self.writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, self.frame_size
        )
        
        if self.writer.isOpened():
            self.is_recording = True
            print(f"[OK] Recording started: {self.output_path}")
        else:
            print(f"[ERROR] Failed to start recording: {self.output_path}")
    
    def write(self, frame: np.ndarray):
        """Write a frame to the video"""
        if self.is_recording and self.writer:
            # Resize frame if necessary
            if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
                frame = cv2.resize(frame, self.frame_size)
            self.writer.write(frame)
            self.frames_written += 1
    
    def stop(self):
        """Stop recording and release resources"""
        if self.writer:
            self.writer.release()
            self.writer = None
            self.is_recording = False
            print(f"[OK] Recording stopped. {self.frames_written} frames saved to {self.output_path}")
    
    def toggle(self, frame: np.ndarray) -> bool:
        """Toggle recording on/off, returns new recording state"""
        if self.is_recording:
            self.stop()
        else:
            self.start(frame)
        return self.is_recording


class CSVLogger:
    """Logs detection data to CSV file"""
    
    def __init__(self, output_path: str):
        self.output_path = output_path
        self.file = None
        self.writer = None
        self._initialize()
    
    def _initialize(self):
        """Create CSV file and write headers"""
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.output_path) if os.path.dirname(self.output_path) else '.', exist_ok=True)
        
        self.file = open(self.output_path, 'w', newline='', encoding='utf-8')
        self.writer = csv.writer(self.file)
        self.writer.writerow([
            'timestamp', 'frame_number', 'track_id', 'class_name', 
            'confidence', 'x1', 'y1', 'x2', 'y2', 'center_x', 'center_y',
            'people_count', 'vehicle_count'
        ])
        print(f"[OK] CSV logging started: {self.output_path}")
    
    def log(self, frame_number: int, detections: List[Detection], 
            people_count: int, vehicle_count: int):
        """Log detections for a frame"""
        timestamp = datetime.now().isoformat()
        
        if not detections:
            # Log frame with no detections
            self.writer.writerow([
                timestamp, frame_number, '', '', '', 
                '', '', '', '', '', '',
                people_count, vehicle_count
            ])
        else:
            for det in detections:
                x1, y1, x2, y2 = det.bbox
                self.writer.writerow([
                    timestamp, frame_number, det.track_id or '', det.class_name,
                    f"{det.confidence:.4f}", x1, y1, x2, y2,
                    det.center[0], det.center[1],
                    people_count, vehicle_count
                ])
        
        # Flush periodically
        if frame_number % 30 == 0:
            self.file.flush()
    
    def close(self):
        """Close the CSV file"""
        if self.file:
            self.file.close()
            print(f"[OK] CSV logging stopped: {self.output_path}")


class ScreenshotManager:
    """Handles screenshot capture"""
    
    def __init__(self, output_dir: str = "outputs/screenshots"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def capture(self, frame: np.ndarray, prefix: str = "screenshot") -> str:
        """Capture and save a screenshot, returns the file path"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{prefix}_{timestamp}.jpg"
        filepath = os.path.join(self.output_dir, filename)
        
        cv2.imwrite(filepath, frame)
        print(f"📸 Screenshot saved: {filepath}")
        return filepath


@dataclass 
class SessionStats:
    """Statistics for a detection session"""
    start_time: datetime = None
    end_time: datetime = None
    total_frames: int = 0
    total_detections: int = 0
    max_people: int = 0
    max_vehicles: int = 0
    avg_fps: float = 0.0
    
    def __post_init__(self):
        if self.start_time is None:
            self.start_time = datetime.now()
    
    def update(self, people: int, vehicles: int, detections: int):
        """Update stats with current frame data"""
        self.total_frames += 1
        self.total_detections += detections
        self.max_people = max(self.max_people, people)
        self.max_vehicles = max(self.max_vehicles, vehicles)
    
    def finalize(self, avg_fps: float):
        """Finalize session stats"""
        self.end_time = datetime.now()
        self.avg_fps = avg_fps
    
    def summary(self) -> str:
        """Generate summary string"""
        duration = (self.end_time - self.start_time).total_seconds() if self.end_time else 0
        return f"""
+------------------------------------------+
|           Session Summary                |
╠------------------------------------------╣
|  Duration:        {duration:>8.1f} seconds       |
|  Total Frames:    {self.total_frames:>8}              |
|  Avg FPS:         {self.avg_fps:>8.1f}              |
|  Total Detections:{self.total_detections:>8}              |
|  Max People:      {self.max_people:>8}              |
|  Max Vehicles:    {self.max_vehicles:>8}              |
+------------------------------------------+
"""
