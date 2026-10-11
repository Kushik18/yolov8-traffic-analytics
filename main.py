"""
YOLO Object Detection System - Main Entry Point
Enhanced with tracking, zone counting, alerts, and web streaming
"""
import argparse
import cv2
import time
import sys
from datetime import datetime

from config import Config, KEYBOARD_CONTROLS, HELP_TEXT
from detector import YOLODetector
from counter import ZoneCounter, FrameCounter
from recorder import VideoRecorder, CSVLogger, ScreenshotManager, SessionStats
from alerts import AlertSystem, AlertOverlay


class YOLOApplication:
    """Main application class orchestrating all components"""
    
    def __init__(self, config: Config):
        self.config = config
        self.running = False
        self.show_help = False
        
        # Initialize components
        print("=" * 50)
        print("  YOLO Object Detection System")
        print("=" * 50)
        
        # Detector
        self.detector = YOLODetector(
            model_path=config.model_path,
            enable_tracking=config.enable_tracking,
            track_buffer=config.track_buffer
        )
        
        # Counters
        self.frame_counter = FrameCounter(
            person_classes=config.person_classes,
            vehicle_classes=config.vehicle_classes
        )
        self.zone_counter = None  # Initialized after first frame
        
        # Recording
        self.video_recorder = None
        if config.video_output_path:
            self.video_recorder = VideoRecorder(
                output_path=config.video_output_path,
                fps=config.video_fps
            )
        
        self.csv_logger = None
        if config.csv_log_path:
            self.csv_logger = CSVLogger(config.csv_log_path)
        
        self.screenshot_manager = ScreenshotManager(config.screenshot_dir)
        
        # Alerts
        self.alert_system = AlertSystem(
            people_threshold=config.people_alert_threshold,
            vehicle_threshold=config.vehicle_alert_threshold,
            cooldown_seconds=config.alert_cooldown_seconds,
            enable_sound=config.enable_sound_alerts
        ) if config.enable_alerts else None
        
        self.alert_overlay = AlertOverlay()
        
        # Web server
        self.web_server = None
        if config.enable_web:
            from web_server import WebServer
            self.web_server = WebServer(host=config.web_host, port=config.web_port)
        
        # Stats
        self.stats = SessionStats()
        self.fps = 0.0
        self.frame_count = 0
        self.fps_start_time = time.time()
    
    def _calculate_fps(self):
        """Calculate running FPS"""
        self.frame_count += 1
        elapsed = time.time() - self.fps_start_time
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_start_time = time.time()
    
    def _handle_keyboard(self, key: int, frame) -> bool:
        """Handle keyboard input, returns False to quit"""
        if key == -1:
            return True
        
        action = KEYBOARD_CONTROLS.get(key)
        
        if action == 'quit':
            return False
        
        elif action == 'screenshot':
            self.screenshot_manager.capture(frame)
        
        elif action == 'toggle_recording':
            if self.video_recorder is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_path = f"{self.config.output_dir}/recording_{timestamp}.mp4"
                self.video_recorder = VideoRecorder(output_path)
            self.video_recorder.toggle(frame)
        
        elif action == 'increase_confidence':
            self.config.confidence_threshold = min(0.95, 
                self.config.confidence_threshold + self.config.confidence_step)
            print(f"Confidence: {self.config.confidence_threshold:.2f}")
        
        elif action == 'decrease_confidence':
            self.config.confidence_threshold = max(0.05,
                self.config.confidence_threshold - self.config.confidence_step)
            print(f"Confidence: {self.config.confidence_threshold:.2f}")
        
        elif action == 'toggle_alerts' and self.alert_system:
            self.alert_system.toggle()
        
        elif action == 'toggle_zones':
            self.config.enable_zone_counting = not self.config.enable_zone_counting
            status = "enabled" if self.config.enable_zone_counting else "disabled"
            print(f"📍 Zone counting {status}")
        
        elif action == 'toggle_tracking':
            self.config.enable_tracking = not self.config.enable_tracking
            self.detector.enable_tracking = self.config.enable_tracking
            status = "enabled" if self.config.enable_tracking else "disabled"
            print(f"🔍 Tracking {status}")
        
        elif action == 'show_help':
            self.show_help = not self.show_help
        
        return True
    
    def _draw_overlay(self, frame, people: int, vehicles: int):
        """Draw all overlays on frame"""
        # FPS
        cv2.putText(frame, f"FPS: {self.fps:.1f}", self.config.fps_position,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.config.fps_color, 2)
        
        # Counts
        self.frame_counter.draw_counts(
            frame, people, vehicles,
            self.config.people_count_position,
            self.config.vehicle_count_position,
            self.config.people_color,
            self.config.vehicle_color
        )
        
        # Confidence
        cv2.putText(frame, f"Conf: {self.config.confidence_threshold:.2f}", 
                    self.config.confidence_display_position,
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        
        # Recording indicator
        if self.video_recorder and self.video_recorder.is_recording:
            cv2.circle(frame, (frame.shape[1] - 30, 30), 10, (0, 0, 255), -1)
            cv2.putText(frame, "REC", (frame.shape[1] - 80, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Zone counting
        if self.config.enable_zone_counting and self.zone_counter:
            self.zone_counter.draw_zone(frame, self.config.zone_color,
                                        self.config.counting_line_thickness)
        
        # Alert overlay
        frame = self.alert_overlay.draw(frame, self.config.alert_color)
        
        # Help overlay
        if self.show_help:
            overlay = frame.copy()
            cv2.rectangle(overlay, (10, 10), (350, 220), (0, 0, 0), -1)
            frame = cv2.addWeighted(overlay, 0.8, frame, 0.2, 0)
            y = 35
            for line in HELP_TEXT.strip().split('\n'):
                cv2.putText(frame, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (255, 255, 255), 1)
                y += 18
        
        return frame
    
    def run(self):
        """Main application loop"""
        # Open video source
        source = self.config.source
        if isinstance(source, str) and not source.isdigit():
            cap = cv2.VideoCapture(source)
            print(f"[OK] Opened video file: {source}")
        else:
            cap = cv2.VideoCapture(int(source) if isinstance(source, str) else source)
            print(f"[OK] Opened camera: {source}")
        
        if not cap.isOpened():
            print("[ERROR] Error: Could not open video source")
            return
        
        # Start web server if enabled
        if self.web_server:
            self.web_server.start()
        
        self.running = True
        print("\n[Press 'H' for help, 'Q' to quit]\n")
        
        try:
            while self.running:
                ret, frame = cap.read()
                if not ret:
                    # For video files, try to loop
                    if isinstance(source, str) and not source.isdigit():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    print("[ERROR] Failed to capture frame")
                    break
                
                # Initialize zone counter with frame dimensions
                if self.zone_counter is None:
                    self.zone_counter = ZoneCounter(
                        frame.shape[0],
                        self.config.counting_line_y_ratio
                    )
                
                # Run detection
                detections = self.detector.detect(frame, self.config.confidence_threshold)
                
                # Count objects
                people, vehicles = self.frame_counter.count(detections)
                
                # Zone counting
                zone_in, zone_out = 0, 0
                if self.config.enable_zone_counting:
                    zone_in, zone_out = self.zone_counter.update(detections)
                
                # Check alerts
                if self.alert_system and self.alert_system.enabled:
                    alert = self.alert_system.check(people, vehicles)
                    if alert:
                        self.alert_overlay.set_alert(alert)
                
                # Draw detections
                frame = self.detector.draw_detections(
                    frame, detections, 
                    show_tracking=self.config.enable_tracking
                )
                
                # Draw overlays
                self._calculate_fps()
                frame = self._draw_overlay(frame, people, vehicles)
                
                # Update stats
                self.stats.update(people, vehicles, len(detections))
                if self.config.max_frames and self.stats.total_frames >= self.config.max_frames:
                    print(f'\n[INFO] Reached frame limit: {self.config.max_frames}. Finished.')
                    break
                
                # Log to CSV
                if self.csv_logger:
                    self.csv_logger.log(self.stats.total_frames, detections, people, vehicles)
                
                # Record video
                if self.video_recorder and self.video_recorder.is_recording:
                    self.video_recorder.write(frame)
                
                # Update web dashboard
                if self.web_server:
                    self.web_server.update_frame(frame)
                    recent_alerts = []
                    if self.alert_system:
                        recent_alerts = [
                            {"message": a.message, "timestamp": a.timestamp.isoformat()}
                            for a in self.alert_system.get_recent_alerts(5)
                        ]
                    total_in, total_out = self.zone_counter.get_total_counts() if self.zone_counter else (0, 0)
                    self.web_server.update_data(
                        people=people,
                        vehicles=vehicles,
                        fps=self.fps,
                        zone_in=total_in,
                        zone_out=total_out,
                        is_recording=self.video_recorder.is_recording if self.video_recorder else False,
                        alerts_enabled=self.alert_system.enabled if self.alert_system else False,
                        tracking_enabled=self.config.enable_tracking,
                        confidence=self.config.confidence_threshold,
                        recent_alerts=recent_alerts
                    )
                
                # Display
                if self.config.show_display:
                    cv2.imshow(self.config.window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if not self._handle_keyboard(key, frame):
                        break
                
        except KeyboardInterrupt:
            print("\n[ALERT] Interrupted by user")
        
        finally:
            self._cleanup(cap)
    
    def _cleanup(self, cap):
        """Clean up resources"""
        print("\n" + "=" * 50)
        print("  Shutting down...")
        print("=" * 50)
        
        self.running = False
        cap.release()
        cv2.destroyAllWindows()
        
        if self.video_recorder and self.video_recorder.is_recording:
            self.video_recorder.stop()
        
        if self.csv_logger:
            self.csv_logger.close()
        
        if self.web_server:
            self.web_server.stop()
        
        # Print session summary
        self.stats.finalize(self.fps)
        print(self.stats.summary())


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="YOLO Object Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                      # Use default webcam
  python main.py --source 1           # Use camera index 1
  python main.py --source video.mp4   # Process video file
  python main.py --output out.mp4     # Save output video
  python main.py --web                # Enable web dashboard
  python main.py --confidence 0.5     # Set confidence threshold
        """
    )
    
    parser.add_argument('--source', '-s', default=0,
                        help='Video source (camera index or file path)')
    parser.add_argument('--output', '-o', default=None,
                        help='Output video file path')
    parser.add_argument('--log', '-l', default=None,
                        help='CSV log file path')
    parser.add_argument('--confidence', '-c', type=float, default=0.4,
                        help='Detection confidence threshold (0-1)')
    parser.add_argument('--model', '-m', default='yolov8s.pt',
                        help='YOLO model path')
    parser.add_argument('--no-display', action='store_true',
                        help='Disable display window')
    parser.add_argument('--no-tracking', action='store_true',
                        help='Disable object tracking')
    parser.add_argument('--no-zones', action='store_true',
                        help='Disable zone counting')
    parser.add_argument('--no-alerts', action='store_true',
                        help='Disable alert system')
    parser.add_argument('--web', '-w', action='store_true',
                        help='Enable web dashboard')
    parser.add_argument('--web-port', type=int, default=5000,
                        help='Web dashboard port')
    parser.add_argument('--people-threshold', type=int, default=10,
                        help='People count alert threshold')
    parser.add_argument('--max-frames', type=int, default=None, help='Max frames to process')
    parser.add_argument('--vehicle-threshold', type=int, default=15,
                        help='Vehicle count alert threshold')
    
    return parser.parse_args()


def main():
    """Main entry point"""
    args = parse_args()
    
    # Build config from args
    config = Config(
        source=args.source,
        model_path=args.model,
        confidence_threshold=args.confidence,
        video_output_path=args.output,
        csv_log_path=args.log,
        show_display=not args.no_display,
        enable_tracking=not args.no_tracking,
        enable_zone_counting=not args.no_zones,
        enable_alerts=not args.no_alerts,
        enable_web=args.web,
        web_port=args.web_port,
        people_alert_threshold=args.people_threshold,
        vehicle_alert_threshold=args.vehicle_threshold,
        max_frames=args.max_frames,
    )
    
    # Create and run application
    app = YOLOApplication(config)
    app.run()


if __name__ == "__main__":
    main()
