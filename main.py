import cv2
import face_recognition
import numpy as np
import os
import time
import json
import logging
import requests
from scipy.spatial import distance as dist
from PIL import Image, ImageDraw, ImageFont
from playsound import playsound
from threading import Thread, Lock

from database import DatabaseManager

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("access_system_client.log"), logging.StreamHandler()])

class FaceAccessSystemPro:
    def __init__(self, config_path='config.json'):
        try:
            with open(config_path) as f:
                self.config = json.load(f)
            logging.info("Configuration loaded successfully.")
        except FileNotFoundError:
            logging.error(f"FATAL: Configuration file '{config_path}' not found.")
            exit()
        except json.JSONDecodeError:
            logging.error(f"FATAL: Could not parse '{config_path}'. Check for syntax errors.")
            exit()

        self.orange_pi_ip = self.config.get('orange_pi_ip')
        if not self.orange_pi_ip:
            logging.error("FATAL: 'orange_pi_ip' not found in config.json")
            exit()
        self.stream_url = f"http://{self.orange_pi_ip}:8000/video_feed"
        self.trigger_url = f"http://{self.orange_pi_ip}:8000/trigger_signal"

        self.db = DatabaseManager()
        self.font_path = self.config['assets']['font_path']
        self.sounds = self.config['assets']['sounds']
        try:
            self.font_l = ImageFont.truetype(self.font_path, 32)
            self.font_m = ImageFont.truetype(self.font_path, 20)
            self.font_s = ImageFont.truetype(self.font_path, 16)
        except IOError:
            logging.warning(f"Font not found at {self.font_path}. Using default Pillow font.")
            self.font_l = self.font_m = self.font_s = ImageFont.load_default()

        self.unlock_duration = self.config['unlock_duration_sec']
        self.cooldown_period = self.config['cooldown_period_sec']
        self.tolerance = self.config['recognition_tolerance']
        self.model = self.config['recognition_model']
       
        self.frame_skip_rate = self.config.get('frame_skip_rate', 1) 
        self.EAR_THRESHOLD = self.config['liveness']['ear_threshold']
        self.EAR_CONSEC_FRAMES = self.config['liveness']['ear_consec_frames']
        self.multi_face_policy = self.config.get('multi_face_policy', 'strict')

        self.known_face_encodings = []
        self.known_face_names = []
        self.is_locked = True
        self.last_unlock_time = 0
        self.status_message = "INITIALIZING"
        self.last_processed_results = []
        self.blink_counter = 0
        self.liveness_confirmed = False
        self.enrollment_mode = False
        self.enrollment_name = ""
        self.prev_frame_time = time.time()
        self.running = True

        self.processing_lock = Lock()
        self.frame_to_process = None
        self.worker_thread = None

    def _play_sound(self, sound_key):
        try:
            sound_path = self.sounds.get(sound_key)
            if sound_path and os.path.exists(sound_path):
                Thread(target=playsound, args=(sound_path,), daemon=True).start()
        except Exception as e:
            logging.warning(f"Could not play sound {sound_key}: {e}")

    def _send_unlock_signal(self):
        try:
            logging.info(f"Sending unlock signal to {self.trigger_url}...")
            requests.post(self.trigger_url, timeout=3)
        except requests.exceptions.RequestException as e:
            logging.error(f"Failed to send signal to device: {e}")

    def load_known_faces_from_db(self):
        logging.info("Loading known faces from database...")
        self.known_face_names, self.known_face_encodings = self.db.get_all_users()
        logging.info(f"Loaded {len(self.known_face_names)} users.")

    def _calculate_ear(self, eye):
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        C = dist.euclidean(eye[0], eye[3])
        return (A + B) / (2.0 * C)

    def _process_frame(self, frame):
        
        rgb_small_frame = cv2.cvtColor(cv2.resize(frame, (0, 0), fx=0.25, fy=0.25), cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_small_frame, model=self.model)

        if not face_locations:
            self.liveness_confirmed = False
            return []

        if self.multi_face_policy == 'strict' and len(face_locations) > 1:
            self.status_message = "MULTIPLE FACES DETECTED"
            return [{"location": [c * 4 for c in loc], "name": "Access Denied", "color": (255, 0, 80)} for loc in face_locations]

        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
        face_landmarks_list = face_recognition.face_landmarks(rgb_small_frame, face_locations)

        processed_results = []
        for face_encoding, face_location, landmarks in zip(face_encodings, face_locations, face_landmarks_list):
           
            if self.enrollment_mode and self.enrollment_name:
                processed_results.append({"location": [c * 4 for c in face_location], "name": "Ready to Capture", "color": (255, 200, 0)})
                continue
            ear = (self._calculate_ear(landmarks['left_eye']) + self._calculate_ear(landmarks['right_eye'])) / 2.0
            if ear < self.EAR_THRESHOLD: self.blink_counter += 1
            else:
                if self.blink_counter >= self.EAR_CONSEC_FRAMES: self.liveness_confirmed = True
                self.blink_counter = 0
            name, color = "Unknown", (255, 0, 80)
            if len(self.known_face_encodings) > 0:
                face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                if face_distances[best_match_index] < self.tolerance:
                    name = self.known_face_names[best_match_index]
                    if not self.liveness_confirmed: color, name = (255, 200, 0), f"{name} (Blink!)"
                    else:
                        color = (0, 255, 180)
                        if self.is_locked and (time.time() - self.last_unlock_time > self.cooldown_period):
                            self.is_locked = False
                            self.last_unlock_time = time.time()
                            self.status_message = f"GRANTED: {name}"
                            self.db.log_access(name, "GRANTED", True)
                            self._play_sound("access_granted")
                            Thread(target=self._send_unlock_signal, daemon=True).start()
            location_scaled = [c * 4 for c in face_location]
            processed_results.append({"location": location_scaled, "name": name, "color": color})
        return processed_results

    def _processing_worker(self):
        """Этот метод будет работать в отдельном потоке и выполнять тяжелые вычисления."""
        logging.info("Processing worker thread started.")
        while self.running:
            frame_copy = None
            with self.processing_lock:
                if self.frame_to_process is not None:
                    frame_copy = self.frame_to_process
                    self.frame_to_process = None
            if frame_copy is not None:
                processed_results = self._process_frame(frame_copy)
                self.last_processed_results = processed_results
            else:
                time.sleep(0.01)
        logging.info("Processing worker thread stopped.")

    def _update_status(self):
        current_time = time.time()
        if self.enrollment_mode:
            self.status_message = "ENROLLMENT"
            return
        if not self.is_locked and current_time - self.last_unlock_time > self.unlock_duration:
            self.is_locked = True
            logging.info("System locked automatically after timeout.")
        if self.is_locked and "GRANTED" in self.status_message and current_time - self.last_unlock_time < self.cooldown_period:
            self.status_message = "COOLDOWN"
        elif self.is_locked and "MULTIPLE" not in self.status_message:
            self.status_message = "SCANNING"

    def _draw_face_box(self, frame, location, name, color):
        top, right, bottom, left = location
        corner_length, thickness = int((right - left) * 0.15), 3
        cv2.line(frame, (left, top), (left + corner_length, top), color, thickness)
        cv2.line(frame, (left, top), (left, top + corner_length), color, thickness)
        cv2.line(frame, (right, top), (right - corner_length, top), color, thickness)
        cv2.line(frame, (right, top), (right, top + corner_length), color, thickness)
        cv2.line(frame, (left, bottom), (left + corner_length, bottom), color, thickness)
        cv2.line(frame, (left, bottom), (left, bottom - corner_length), color, thickness)
        cv2.line(frame, (right, bottom), (right - corner_length, bottom), color, thickness)
        cv2.line(frame, (right, bottom), (right, bottom - corner_length), color, thickness)
        label_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(frame, (left, bottom), (left + label_size[0] + 10, bottom + 35), color, cv2.FILLED)
        cv2.putText(frame, name, (left + 5, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)

    def _draw_modern_hud(self, frame):
        h, w, _ = frame.shape
        pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_image, 'RGBA')
        draw.rectangle([(0, h - 80), (w, h)], fill=(15, 25, 35, 200))
        draw.line([(0, h - 80), (w, h - 80)], fill=(0, 255, 180, 255), width=2)
        status_color = (0, 255, 180) if "GRANTED" in self.status_message else (255, 200, 0)
        draw.text((30, h - 60), "STATUS:", font=self.font_m, fill=(255, 255, 255, 150))
        draw.text((30, h - 40), self.status_message, font=self.font_l, fill=status_color)
        if not self.is_locked:
            progress = (time.time() - self.last_unlock_time) / self.unlock_duration
            end_angle = -90 + (progress * 360)
            box = [(w - 70, h - 70), (w - 20, h - 20)]
            draw.arc(box, start=-90, end=end_angle, fill=(0, 255, 180), width=5)
        liveness_text = "LIVENESS CONFIRMED" if self.liveness_confirmed else "AWAITING LIVENESS CHECK"
        liveness_color = (0, 255, 180) if self.liveness_confirmed else (255, 200, 0)
        draw.text((30, 25), liveness_text, font=self.font_m, fill=liveness_color)
        fps = 1 / (time.time() - self.prev_frame_time + 1e-9)
        self.prev_frame_time = time.time()
        draw.text((w - 120, 25), f"FPS: {int(fps)}", font=self.font_m, fill=(0, 255, 180))
        if self.enrollment_mode:
            prompt = f"ENROLLMENT: ENTER NAME > {self.enrollment_name}_"
            prompt_length = draw.textlength(prompt, font=self.font_l)
            draw.rectangle([(w/2 - prompt_length/2 - 20, 60), (w/2 + prompt_length/2 + 20, 110)], fill=(255, 200, 0, 220))
            draw.text((w/2, 85), prompt, font=self.font_l, fill=(15, 25, 35), anchor="mm")
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    def _handle_input(self, key, frame):
        if key == -1: return
        if self.enrollment_mode:
            if key == 13:
                if self.enrollment_name:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    encodings = face_recognition.face_encodings(rgb_frame)
                    if not encodings: logging.warning("Enrollment failed: No face found.")
                    else:
                        if self.db.add_user(self.enrollment_name, encodings[0]): self.load_known_faces_from_db()
                        self.enrollment_name = ""; self.enrollment_mode = False
            elif key == 8: self.enrollment_name = self.enrollment_name[:-1]
            elif key == 27: self.enrollment_name = ""; self.enrollment_mode = False
            elif 32 <= key <= 126: self.enrollment_name += chr(key)
        else:
            if key == ord('a'): self.enrollment_mode = True; self.enrollment_name = ""; logging.info("Enrollment mode activated.")
            elif key == ord('q'): self.running = False

    def run(self):
        self.load_known_faces_from_db()
        logging.info("Project Chimera Client Started. System is active.")
        window_name = "Project Chimera | Face Access System | 'a' to Add, 'q' to Quit"

        self.running = True
        self.worker_thread = Thread(target=self._processing_worker, daemon=True)
        self.worker_thread.start()

        frame_counter = 0

        while self.running:
            video_capture = None
            try:
                logging.info(f"Attempting to connect to stream: {self.stream_url}")
                video_capture = cv2.VideoCapture(self.stream_url)
                if not video_capture.isOpened():
                    logging.error("Could not open video stream. Retrying in 5 seconds...")
                    time.sleep(5)
                    continue
                logging.info("Successfully connected to stream!")
                self.status_message = "SCANNING"
                
                while self.running:
                    ret, frame = video_capture.read()
                    if not ret:
                        logging.warning("Stream ended or frame not received. Reconnecting...")
                        break

                    if frame_counter % self.frame_skip_rate == 0:
                        with self.processing_lock:
                            if self.frame_to_process is None:
                                self.frame_to_process = frame.copy()
                    
                    frame_counter += 1
                    for result in self.last_processed_results:
                        self._draw_face_box(frame, result["location"], result["name"], result["color"])

                    self._update_status()
                    final_frame = self._draw_modern_hud(frame)
                    cv2.imshow(window_name, final_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    self._handle_input(key, frame)
            
            except Exception as e:
                logging.error(f"An error occurred in the main loop: {e}")
            
            finally:
                if video_capture is not None:
                    video_capture.release()
                if self.running:
                    logging.info("Connection lost. Retrying in 5 seconds...")
                    time.sleep(5)

        logging.info("Shutting down... waiting for worker thread to finish.")
        self.running = False
        self.worker_thread.join()
        cv2.destroyAllWindows()
        logging.info("System shut down.")

if __name__ == "__main__":
    app = FaceAccessSystemPro(config_path='config.json')
    app.run()
