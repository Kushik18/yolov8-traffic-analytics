"""
Alert System Module
"""
import time
import threading
from datetime import datetime
from typing import Optional, Callable, List
from dataclasses import dataclass, field
import platform


@dataclass
class Alert:
    """Represents a single alert"""
    timestamp: datetime
    alert_type: str  # 'people', 'vehicle', 'custom'
    message: str
    count: int
    threshold: int


class AlertSystem:
    """Manages threshold-based alerts with cooldown"""
    
    def __init__(self, people_threshold: int = 10, vehicle_threshold: int = 15,
                 cooldown_seconds: float = 5.0, enable_sound: bool = True):
        self.people_threshold = people_threshold
        self.vehicle_threshold = vehicle_threshold
        self.cooldown_seconds = cooldown_seconds
        self.enable_sound = enable_sound
        self.enabled = True
        
        self.last_people_alert: float = 0
        self.last_vehicle_alert: float = 0
        self.alert_history: List[Alert] = []
        
        # Callbacks for custom alert handling
        self.on_alert_callbacks: List[Callable[[Alert], None]] = []
        
    def add_callback(self, callback: Callable[[Alert], None]):
        """Add a callback to be called when alert triggers"""
        self.on_alert_callbacks.append(callback)
    
    def _play_sound(self, frequency: int = 1000, duration: int = 200):
        """Play alert sound (Windows only)"""
        if not self.enable_sound:
            return
        
        try:
            if platform.system() == 'Windows':
                import winsound
                # Run in separate thread to not block
                threading.Thread(
                    target=winsound.Beep, 
                    args=(frequency, duration),
                    daemon=True
                ).start()
        except Exception:
            pass  # Silently fail if sound doesn't work
    
    def _trigger_alert(self, alert: Alert):
        """Internal method to trigger an alert"""
        self.alert_history.append(alert)
        
        # Print to console
        print(f"[ALERT]  ALERT: {alert.message}")
        
        # Play sound
        if alert.alert_type == 'people':
            self._play_sound(1200, 300)  # Higher pitch for people
        else:
            self._play_sound(800, 300)  # Lower pitch for vehicles
        
        # Call registered callbacks
        for callback in self.on_alert_callbacks:
            try:
                callback(alert)
            except Exception as e:
                print(f"Alert callback error: {e}")
    
    def check(self, people_count: int, vehicle_count: int) -> Optional[Alert]:
        """Check counts against thresholds, return alert if triggered"""
        if not self.enabled:
            return None
        
        current_time = time.time()
        triggered_alert = None
        
        # Check people threshold
        if people_count >= self.people_threshold:
            if current_time - self.last_people_alert >= self.cooldown_seconds:
                alert = Alert(
                    timestamp=datetime.now(),
                    alert_type='people',
                    message=f"People count ({people_count}) exceeded threshold ({self.people_threshold})",
                    count=people_count,
                    threshold=self.people_threshold
                )
                self._trigger_alert(alert)
                self.last_people_alert = current_time
                triggered_alert = alert
        
        # Check vehicle threshold
        if vehicle_count >= self.vehicle_threshold:
            if current_time - self.last_vehicle_alert >= self.cooldown_seconds:
                alert = Alert(
                    timestamp=datetime.now(),
                    alert_type='vehicle',
                    message=f"Vehicle count ({vehicle_count}) exceeded threshold ({self.vehicle_threshold})",
                    count=vehicle_count,
                    threshold=self.vehicle_threshold
                )
                self._trigger_alert(alert)
                self.last_vehicle_alert = current_time
                if triggered_alert is None:
                    triggered_alert = alert
        
        return triggered_alert
    
    def toggle(self) -> bool:
        """Toggle alerts on/off, returns new state"""
        self.enabled = not self.enabled
        status = "enabled" if self.enabled else "disabled"
        print(f"🔔 Alerts {status}")
        return self.enabled
    
    def get_recent_alerts(self, count: int = 10) -> List[Alert]:
        """Get the most recent alerts"""
        return self.alert_history[-count:]
    
    def clear_history(self):
        """Clear alert history"""
        self.alert_history.clear()


class AlertOverlay:
    """Draws alert notifications on frame"""
    
    def __init__(self, display_duration: float = 2.0):
        self.display_duration = display_duration
        self.current_alert: Optional[Alert] = None
        self.alert_start_time: float = 0
    
    def set_alert(self, alert: Alert):
        """Set current alert to display"""
        self.current_alert = alert
        self.alert_start_time = time.time()
    
    def draw(self, frame, alert_color=(0, 0, 255)):
        """Draw alert overlay on frame if active"""
        import cv2
        
        if self.current_alert is None:
            return frame
        
        # Check if alert should still be displayed
        if time.time() - self.alert_start_time > self.display_duration:
            self.current_alert = None
            return frame
        
        h, w = frame.shape[:2]
        
        # Draw semi-transparent red border
        overlay = frame.copy()
        border_thickness = 10
        cv2.rectangle(overlay, (0, 0), (w, h), alert_color, border_thickness)
        
        # Draw alert message box at top
        box_height = 60
        cv2.rectangle(overlay, (0, 0), (w, box_height), alert_color, -1)
        
        # Blend overlay
        alpha = 0.7
        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        
        # Draw alert text
        text = f"[ALERT] {self.current_alert.message}"
        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 
                    0.8, (255, 255, 255), 2)
        
        return frame
