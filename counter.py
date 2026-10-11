"""
Zone-based Object Counting Module
"""
import cv2
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
from dataclasses import dataclass
from detector import Detection


@dataclass
class CountingZone:
    """Represents a counting line/zone"""
    y_position: int  # Y coordinate of the line
    name: str = "Main"
    crossed_ids: Set[int] = None
    in_count: int = 0
    out_count: int = 0
    
    def __post_init__(self):
        if self.crossed_ids is None:
            self.crossed_ids = set()


class ZoneCounter:
    """Counts objects crossing defined zones/lines"""
    
    def __init__(self, frame_height: int, line_y_ratio: float = 0.6):
        self.frame_height = frame_height
        self.line_y = int(frame_height * line_y_ratio)
        self.zone = CountingZone(y_position=self.line_y)
        
        # Track previous positions for direction detection
        self.prev_positions: Dict[int, int] = {}  # track_id -> previous y
        
        # Per-class counting
        self.class_counts: Dict[str, Dict[str, int]] = {}  # class -> {in, out}
        
    def update(self, detections: List[Detection]) -> Tuple[int, int]:
        """
        Update counts based on detections crossing the line.
        Returns (in_count, out_count) for this frame.
        """
        frame_in = 0
        frame_out = 0
        
        for det in detections:
            if det.track_id is None:
                continue
            
            current_y = det.center[1]
            track_id = det.track_id
            class_name = det.class_name
            
            # Initialize class counts if needed
            if class_name not in self.class_counts:
                self.class_counts[class_name] = {"in": 0, "out": 0}
            
            # Check if this object crossed the line
            if track_id in self.prev_positions and track_id not in self.zone.crossed_ids:
                prev_y = self.prev_positions[track_id]
                
                # Crossed from above to below (going down = IN)
                if prev_y < self.line_y <= current_y:
                    self.zone.in_count += 1
                    self.class_counts[class_name]["in"] += 1
                    self.zone.crossed_ids.add(track_id)
                    frame_in += 1
                
                # Crossed from below to above (going up = OUT)
                elif prev_y > self.line_y >= current_y:
                    self.zone.out_count += 1
                    self.class_counts[class_name]["out"] += 1
                    self.zone.crossed_ids.add(track_id)
                    frame_out += 1
            
            # Update previous position
            self.prev_positions[track_id] = current_y
        
        return frame_in, frame_out
    
    def get_total_counts(self) -> Tuple[int, int]:
        """Get total in/out counts"""
        return self.zone.in_count, self.zone.out_count
    
    def get_class_counts(self) -> Dict[str, Dict[str, int]]:
        """Get per-class in/out counts"""
        return self.class_counts
    
    def draw_zone(self, frame: np.ndarray, color: Tuple[int, int, int] = (255, 0, 255),
                  thickness: int = 2) -> np.ndarray:
        """Draw the counting line on frame"""
        h, w = frame.shape[:2]
        
        # Draw the counting line
        cv2.line(frame, (0, self.line_y), (w, self.line_y), color, thickness)
        
        # Draw direction indicators
        arrow_y = self.line_y
        cv2.arrowedLine(frame, (50, arrow_y - 30), (50, arrow_y + 30), 
                        (0, 255, 0), 2, tipLength=0.3)  # Down arrow (IN)
        cv2.arrowedLine(frame, (100, arrow_y + 30), (100, arrow_y - 30), 
                        (0, 0, 255), 2, tipLength=0.3)  # Up arrow (OUT)
        
        # Draw counts near the line
        cv2.putText(frame, f"IN: {self.zone.in_count}", (20, arrow_y - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"OUT: {self.zone.out_count}", (120, arrow_y - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        return frame
    
    def reset(self):
        """Reset all counts"""
        self.zone.in_count = 0
        self.zone.out_count = 0
        self.zone.crossed_ids.clear()
        self.prev_positions.clear()
        self.class_counts.clear()


class FrameCounter:
    """Simple per-frame counting without tracking"""
    
    def __init__(self, person_classes: List[str], vehicle_classes: List[str]):
        self.person_classes = set(person_classes)
        self.vehicle_classes = set(vehicle_classes)
    
    def count(self, detections: List[Detection]) -> Tuple[int, int]:
        """Count people and vehicles in current frame"""
        people = 0
        vehicles = 0
        
        for det in detections:
            if det.class_name in self.person_classes:
                people += 1
            elif det.class_name in self.vehicle_classes:
                vehicles += 1
        
        return people, vehicles
    
    def draw_counts(self, frame: np.ndarray, people: int, vehicles: int,
                    people_pos: Tuple[int, int] = (10, 70),
                    vehicle_pos: Tuple[int, int] = (10, 110),
                    people_color: Tuple[int, int, int] = (0, 255, 0),
                    vehicle_color: Tuple[int, int, int] = (0, 0, 255)) -> np.ndarray:
        """Draw people and vehicle counts on frame"""
        cv2.putText(frame, f"People: {people}", people_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, people_color, 2)
        cv2.putText(frame, f"Vehicles: {vehicles}", vehicle_pos,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, vehicle_color, 2)
        return frame
