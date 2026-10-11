"""
Flask Web Server for Live YOLO Detection Dashboard
"""
from flask import Flask, Response, render_template, jsonify
import cv2
import threading
import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, asdict
from datetime import datetime
import json


@dataclass
class DashboardData:
    """Data structure for dashboard updates"""
    people_count: int = 0
    vehicle_count: int = 0
    fps: float = 0.0
    zone_in: int = 0
    zone_out: int = 0
    is_recording: bool = False
    alerts_enabled: bool = True
    tracking_enabled: bool = True
    confidence: float = 0.4
    recent_alerts: List[Dict] = None
    
    def __post_init__(self):
        if self.recent_alerts is None:
            self.recent_alerts = []


class WebServer:
    """Flask-based web server for streaming and dashboard"""
    
    def __init__(self, host: str = "0.0.0.0", port: int = 5000):
        self.host = host
        self.port = port
        self.app = Flask(__name__, template_folder='templates')
        self.frame: Optional[bytes] = None
        self.frame_lock = threading.Lock()
        self.data = DashboardData()
        self.data_lock = threading.Lock()
        self.running = False
        self.server_thread: Optional[threading.Thread] = None
        
        self._setup_routes()
    
    def _setup_routes(self):
        """Set up Flask routes"""
        
        @self.app.route('/')
        def index():
            return render_template('index.html')
        
        @self.app.route('/video_feed')
        def video_feed():
            return Response(
                self._generate_frames(),
                mimetype='multipart/x-mixed-replace; boundary=frame'
            )
        
        @self.app.route('/api/stats')
        def get_stats():
            with self.data_lock:
                return jsonify(asdict(self.data))
        
        @self.app.route('/api/health')
        def health():
            return jsonify({"status": "ok", "timestamp": datetime.now().isoformat()})
    
    def _generate_frames(self):
        """Generator for MJPEG streaming"""
        while self.running:
            with self.frame_lock:
                if self.frame is not None:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + self.frame + b'\r\n')
            time.sleep(0.033)  # ~30 FPS
    
    def update_frame(self, frame):
        """Update the current frame for streaming"""
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        with self.frame_lock:
            self.frame = buffer.tobytes()
    
    def update_data(self, people: int, vehicles: int, fps: float, 
                    zone_in: int = 0, zone_out: int = 0,
                    is_recording: bool = False, alerts_enabled: bool = True,
                    tracking_enabled: bool = True, confidence: float = 0.4,
                    recent_alerts: List[Dict] = None):
        """Update dashboard data"""
        with self.data_lock:
            self.data.people_count = people
            self.data.vehicle_count = vehicles
            self.data.fps = fps
            self.data.zone_in = zone_in
            self.data.zone_out = zone_out
            self.data.is_recording = is_recording
            self.data.alerts_enabled = alerts_enabled
            self.data.tracking_enabled = tracking_enabled
            self.data.confidence = confidence
            if recent_alerts is not None:
                self.data.recent_alerts = recent_alerts
    
    def start(self):
        """Start the web server in a background thread"""
        self.running = True
        self.server_thread = threading.Thread(
            target=self._run_server,
            daemon=True
        )
        self.server_thread.start()
        print(f"[OK] Web dashboard started at http://{self.host}:{self.port}")
    
    def _run_server(self):
        """Run Flask server (called in thread)"""
        # Suppress Flask's default logging
        import logging
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)
        
        self.app.run(
            host=self.host, 
            port=self.port, 
            debug=False, 
            threaded=True,
            use_reloader=False
        )
    
    def stop(self):
        """Stop the web server"""
        self.running = False
        print("[OK] Web dashboard stopped")
