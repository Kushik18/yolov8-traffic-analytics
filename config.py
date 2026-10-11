"""
Configuration settings for YOLO Object Detection System
"""
import os
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

@dataclass
class Config:
    """Central configuration for the detection system"""
    
    # Model settings
    model_path: str = "yolov8s.pt"
    confidence_threshold: float = 0.4
    confidence_step: float = 0.05  # Step for keyboard adjustment
    
    # Input settings
    source: int | str = 0  # Camera index or video file path
    
    # Detection classes to track
    person_classes: List[str] = field(default_factory=lambda: ["person"])
    vehicle_classes: List[str] = field(default_factory=lambda: [
        "car", "truck", "bus", "motorcycle", "bicycle"
    ])
    
    # Display settings
    show_display: bool = True
    window_name: str = "YOLO Detection"
    fps_position: Tuple[int, int] = (10, 30)
    people_count_position: Tuple[int, int] = (10, 70)
    vehicle_count_position: Tuple[int, int] = (10, 110)
    confidence_display_position: Tuple[int, int] = (10, 150)
    
    # Colors (BGR format)
    fps_color: Tuple[int, int, int] = (0, 255, 255)  # Yellow
    people_color: Tuple[int, int, int] = (0, 255, 0)  # Green
    vehicle_color: Tuple[int, int, int] = (0, 0, 255)  # Red
    zone_color: Tuple[int, int, int] = (255, 0, 255)  # Magenta
    alert_color: Tuple[int, int, int] = (0, 0, 255)  # Red
    
    # Output settings
    output_dir: str = "outputs"
    video_output_path: Optional[str] = None
    csv_log_path: Optional[str] = None
    screenshot_dir: str = "outputs/screenshots"
    
    # Recording settings
    video_fps: int = 30
    video_codec: str = "mp4v"
    
    # Alert settings
    enable_alerts: bool = True
    people_alert_threshold: int = 10
    vehicle_alert_threshold: int = 15
    alert_cooldown_seconds: float = 5.0  # Prevent alert spam
    enable_sound_alerts: bool = True
    
    # Zone counting settings
    enable_zone_counting: bool = True
    counting_line_y_ratio: float = 0.6  # Line position as ratio of frame height
    counting_line_thickness: int = 2
    
    # Tracking settings
    enable_tracking: bool = True
    track_buffer: int = 30  # Frames to keep track alive
    
    # Web server settings
    enable_web: bool = False
    web_host: str = "0.0.0.0"
    web_port: int = 5000
    max_frames: Optional[int] = None
    
    def __post_init__(self):
        """Create output directories if they don't exist"""
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.screenshot_dir, exist_ok=True)


# Keyboard controls mapping
KEYBOARD_CONTROLS = {
    ord('q'): 'quit',
    ord('Q'): 'quit',
    ord('s'): 'screenshot',
    ord('S'): 'screenshot',
    ord('r'): 'toggle_recording',
    ord('R'): 'toggle_recording',
    ord('+'): 'increase_confidence',
    ord('='): 'increase_confidence',  # For keyboards without numpad
    ord('-'): 'decrease_confidence',
    ord('_'): 'decrease_confidence',
    ord('a'): 'toggle_alerts',
    ord('A'): 'toggle_alerts',
    ord('z'): 'toggle_zones',
    ord('Z'): 'toggle_zones',
    ord('t'): 'toggle_tracking',
    ord('T'): 'toggle_tracking',
    ord('h'): 'show_help',
    ord('H'): 'show_help',
}

# Help text for keyboard controls
HELP_TEXT = """
+------------------------------------------+
|        YOLO Detection Controls           |
╠------------------------------------------╣
|  Q      - Quit application               |
|  S      - Take screenshot                |
|  R      - Toggle video recording         |
|  +/-    - Adjust confidence threshold    |
|  A      - Toggle alerts                  |
|  Z      - Toggle zone counting           |
|  T      - Toggle object tracking         |
|  H      - Show/hide this help            |
+------------------------------------------+
"""
