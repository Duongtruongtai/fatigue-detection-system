"""
Flask Backend API với Video Streaming - Face Tracking Box + Pupil Detection
Tối ưu hóa: Khung tracking theo khuôn mặt + Phân tích mống mắt
"""

from flask import Flask, render_template, jsonify, request, Response
from flask_cors import CORS
import cv2
import mediapipe as mp
import numpy as np
from datetime import datetime
import json
import os
import time
import math
from collections import deque
import threading
import pygame
import os

# Khởi tạo pygame mixer cho âm thanh
try:
    pygame.mixer.init()
    AUDIO_AVAILABLE = True
except:
    AUDIO_AVAILABLE = False
    print("⚠️ pygame không có sẵn - Cài đặt: pip install pygame")

app = Flask(__name__)
CORS(app)

DATA_DIR = "fatigue_data"
os.makedirs(DATA_DIR, exist_ok=True)

# ===========================
# CẤU HÌNH
# ===========================
class Config:
    EAR_THRESHOLD = 0.20
    EAR_BLINK_THRESHOLD = 0.23
    MAR_THRESHOLD = 0.65
    MAR_SUSTAINED_FRAMES = 20
    PERCLOS_THRESHOLD = 0.5
    HEAD_PITCH_THRESHOLD = 25
    FATIGUE_THRESHOLD_HIGH = 0.65
    FATIGUE_THRESHOLD_LOW = 0.40
    WINDOW_SIZE = 30
    FPS = 30
    WINDOW_FRAMES = WINDOW_SIZE * FPS
    
    # Blink detection
    BLINK_DURATION_MIN = 3
    BLINK_DURATION_MAX = 12
    BLINK_INTERVAL_MIN = 5
    
    # Pupil detection
    PUPIL_IRIS_RATIO_NORMAL = 0.4  # Tỷ lệ mống mắt/iris bình thường
    PUPIL_SIZE_THRESHOLD = 0.3     # Ngưỡng kích thước mống mắt

class LandmarkIndices:
    LEFT_EYE = [362, 385, 387, 263, 373, 380]
    RIGHT_EYE = [33, 160, 158, 133, 153, 144]
    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_IRIS = [469, 470, 471, 472]
    MOUTH_OUTER = [61, 185, 40, 39, 267, 269, 270, 409, 291, 375, 321, 405]
    MOUTH_VERTICAL = [13, 14]
    MOUTH_CORNERS = [61, 291]
    NOSE_TIP = 1
    CHIN = 152
    LEFT_EYE_CORNER = 33
    RIGHT_EYE_CORNER = 263
    FOREHEAD = 10

# ===========================
# PUPIL & IRIS DETECTION
# ===========================
class PupilAnalyzer:
    @staticmethod
    def calculate_iris_size(iris_points):
        """Tính kích thước iris"""
        if len(iris_points) < 4:
            return 0
        
        p1, p2, p3, p4 = iris_points
        horizontal = math.dist(p1, p3)
        vertical = math.dist(p2, p4)
        return (horizontal + vertical) / 2
    
    @staticmethod
    def calculate_pupil_center(iris_points):
        """Tính tâm mống mắt"""
        if len(iris_points) < 4:
            return None
        
        x_coords = [p[0] for p in iris_points]
        y_coords = [p[1] for p in iris_points]
        center_x = sum(x_coords) / len(x_coords)
        center_y = sum(y_coords) / len(y_coords)
        return (int(center_x), int(center_y))
    
    @staticmethod
    def estimate_pupil_dilation(left_iris_size, right_iris_size, left_eye_width, right_eye_width):
        """
        Ước tính mức độ giãn mống mắt
        Khi mệt mỏi: mống mắt giãn ra hoặc co lại bất thường
        """
        if left_eye_width == 0 or right_eye_width == 0:
            return 0.5, "unknown"
        
        left_ratio = left_iris_size / left_eye_width
        right_ratio = right_iris_size / right_eye_width
        avg_ratio = (left_ratio + right_ratio) / 2
        
        # Phân loại trạng thái mống mắt
        if avg_ratio < 0.3:
            state = "contracted"  # Co
        elif avg_ratio > 0.5:
            state = "dilated"     # Giãn
        else:
            state = "normal"      # Bình thường
        
        return avg_ratio, state
    
    @staticmethod
    def analyze_pupil_movement(left_center, right_center, prev_left, prev_right):
        """
        Phân tích chuyển động mống mắt
        Chuyển động không ổn định có thể là dấu hiệu mệt mỏi
        """
        if prev_left is None or prev_right is None:
            return 0
        
        left_movement = math.dist(left_center, prev_left)
        right_movement = math.dist(right_center, prev_right)
        avg_movement = (left_movement + right_movement) / 2
        
        return avg_movement

# ===========================
# FATIGUE METRICS
# ===========================
class FatigueMetrics:
    @staticmethod
    def calculate_ear(eye_points):
        p1, p2, p3, p4, p5, p6 = eye_points
        vertical_1 = math.dist(p2, p6)
        vertical_2 = math.dist(p3, p5)
        horizontal = math.dist(p1, p4)
        if horizontal < 1e-6:
            return 0.25
        return (vertical_1 + vertical_2) / (2.0 * horizontal)
    
    @staticmethod
    def calculate_mar_advanced(mouth_points, vertical_points):
        vertical_dist = math.dist(vertical_points[0], vertical_points[1])
        horizontal_dist = math.dist(mouth_points[0], mouth_points[6])
        if horizontal_dist < 1e-6:
            return 0, 0
        mar = vertical_dist / horizontal_dist
        mouth_area = vertical_dist * horizontal_dist
        return mar, mouth_area
    
    @staticmethod
    def calculate_head_pose(landmarks_2d):
        nose = np.array(landmarks_2d[LandmarkIndices.NOSE_TIP])
        chin = np.array(landmarks_2d[LandmarkIndices.CHIN])
        forehead = np.array(landmarks_2d[LandmarkIndices.FOREHEAD])
        
        face_vector = chin - forehead
        vertical_ref = np.array([0, 1])
        face_norm = face_vector / (np.linalg.norm(face_vector) + 1e-6)
        angle = math.degrees(math.acos(np.clip(np.dot(face_norm, vertical_ref), -1, 1)))
        pitch = angle - 90
        return abs(pitch)
    
    @staticmethod
    def detect_glasses_improved(left_eye_points, right_eye_points, left_iris_points, right_iris_points):
        """
        Phát hiện kính cải tiến - Kiểm tra nhiều yếu tố
        1. Khoảng cách giữa 2 mắt
        2. Tỷ lệ khung hình mắt
        3. Độ sắc nét của iris (bị mờ khi đeo kính)
        4. Phản chiếu ánh sáng
        """
        try:
            # Tính các chỉ số cơ bản
            left_center = np.mean(left_eye_points, axis=0)
            right_center = np.mean(right_eye_points, axis=0)
            eye_distance = math.dist(left_center, right_center)
            
            left_width = math.dist(left_eye_points[0], left_eye_points[3])
            left_height = math.dist(left_eye_points[1], left_eye_points[5])
            right_width = math.dist(right_eye_points[0], right_eye_points[3])
            right_height = math.dist(right_eye_points[1], right_eye_points[5])
            
            avg_width = (left_width + right_width) / 2
            avg_height = (left_height + right_height) / 2
            
            # Chỉ số 1: Aspect ratio (mắt rộng hơn khi đeo kính)
            aspect_ratio = avg_width / (avg_height + 1e-6)
            score_aspect = 1 if 2.8 < aspect_ratio < 4.5 else 0
            
            # Chỉ số 2: Khoảng cách mắt/chiều rộng mắt
            distance_ratio = eye_distance / (avg_width + 1e-6)
            score_distance = 1 if 2.2 < distance_ratio < 3.8 else 0
            
            # Chỉ số 3: Độ đối xứng giữa 2 mắt (kính làm mắt đối xứng hơn)
            width_diff = abs(left_width - right_width)
            height_diff = abs(left_height - right_height)
            symmetry = 1 - (width_diff + height_diff) / (avg_width + avg_height)
            score_symmetry = 1 if symmetry > 0.85 else 0
            
            # Chỉ số 4: Kiểm tra iris (nếu có)
            score_iris = 0
            if len(left_iris_points) > 0 and len(right_iris_points) > 0:
                left_iris_size = math.dist(left_iris_points[0], left_iris_points[2])
                right_iris_size = math.dist(right_iris_points[0], right_iris_points[2])
                iris_ratio = left_iris_size / (right_iris_size + 1e-6)
                # Kính làm iris nhỏ hơn một chút
                if 0.7 < iris_ratio < 1.3:
                    score_iris = 0.5
            
            # Tổng điểm (cần ít nhất 2/4 điều kiện đạt)
            total_score = score_aspect + score_distance + score_symmetry + score_iris
            has_glasses = total_score >= 2.0
            
            return has_glasses
        except:
            return False
    
    @staticmethod
    def detect_smile_optimized(mouth_corners, mouth_vertical, mouth_outer_points):
        """
        Phát hiện cười tối ưu V2 - Giảm ngưỡng để nhạy hơn
        """
        try:
            left_corner, right_corner = mouth_corners
            top_lip, bottom_lip = mouth_vertical
            
            # Tính các thông số cơ bản
            mouth_width = math.dist(left_corner, right_corner)
            mouth_height = math.dist(top_lip, bottom_lip)
            
            # Điều kiện 1: Tỷ lệ rộng/cao (GIẢM ngưỡng để dễ phát hiện hơn)
            width_height_ratio = mouth_width / (mouth_height + 1e-6)
            score_ratio = 1 if width_height_ratio > 3.8 else 0  # Giảm từ 4.5 xuống 3.8
            
            # Điều kiện 2: Smile curve (GIẢM ngưỡng)
            mouth_center_y = (top_lip[1] + bottom_lip[1]) / 2
            corners_avg_y = (left_corner[1] + right_corner[1]) / 2
            smile_curve = mouth_center_y - corners_avg_y
            score_curve = 1 if smile_curve > 4 else 0  # Giảm từ 8 xuống 4
            
            # Điều kiện 3: Góc miệng đối xứng (dễ dàng hơn)
            corner_diff = abs(left_corner[1] - right_corner[1])
            score_symmetry = 1 if corner_diff < mouth_height * 0.35 else 0  # Tăng từ 0.2 lên 0.35
            
            # Điều kiện 4: Độ mở miệng
            mouth_opening = mouth_height / (mouth_width + 1e-6)
            score_opening = 1 if mouth_opening < 0.4 else 0  # Không quá mở
            
            # Điều kiện 5: Kiểm tra hình dạng cong (dễ dàng hơn)
            score_shape = 0
            if len(mouth_outer_points) >= 12:
                left_third = mouth_outer_points[0:4]
                right_third = mouth_outer_points[8:12]
                
                left_y = np.mean([p[1] for p in left_third])
                right_y = np.mean([p[1] for p in right_third])
                center_y = mouth_center_y
                
                # Giảm ngưỡng để dễ phát hiện
                if (left_y < center_y + 3) and (right_y < center_y + 3):
                    score_shape = 1
            
            # Tính tổng điểm - CHỈ CẦN 3/5 điều kiện (thay vì tất cả)
            total_score = score_ratio + score_curve + score_symmetry + score_opening + score_shape
            is_smiling = total_score >= 3.0
            
            return is_smiling, total_score
            
        except:
            return False, 0

# ===========================
# DETECTOR - OPTIMIZED
# ===========================
class GlobalFatigueDetector:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        self.eye_state_window = deque(maxlen=Config.WINDOW_FRAMES)
        self.yawn_frames_counter = 0
        self.yawn_count = 0
        self.is_yawning = False
        self.last_yawn_time = 0
        
        # Blink detection
        self.blink_history = deque(maxlen=Config.WINDOW_FRAMES)
        self.previous_ear = 0.3
        self.blink_count = 0
        self.is_blinking = False
        self.blink_start_frame = 0
        self.last_blink_frame = 0
        self.closed_frames_count = 0
        
        self.frame_counter = 0
        
        # Pupil tracking
        self.prev_left_pupil = None
        self.prev_right_pupil = None
        self.pupil_movement_history = deque(maxlen=30)
        
        # Detection flags
        self.has_glasses = False
        self.is_smiling = False
        self.glass_check_counter = 0
        
        self.current_status = "Đang khởi động..."
        self.current_color = "success"
        self.current_metrics = {}
        self.face_tracking_enabled = True
        self.show_face_mesh = False  # TẮT face mesh
        
        # Audio alert
        self.last_alert_time = 0
        self.alert_cooldown = 5  # 5 giây giữa các lần cảnh báo
        self.is_playing_danger_audio = False  # Đang phát âm thanh nguy hiểm
        
        # Audio files
        self.warning_audio = "warning.mp3"  # File cảnh báo nhẹ (KHÔNG DÙNG)
        self.danger_audio = "danger.mp3"    # File cảnh báo nghiêm trọng
        
    def play_alert_sound(self, alert_type="warning"):
        """Phát âm thanh cảnh báo từ file MP3"""
        if not AUDIO_AVAILABLE:
            print(f"🔊 {alert_type.upper()} ALERT!")
            return
        
        try:
            # CHỈ PHÁT KHI NGUY HIỂM
            if alert_type != "danger":
                return
            
            audio_file = self.danger_audio
            
            # Kiểm tra file tồn tại
            if os.path.exists(audio_file):
                def play_sound():
                    try:
                        pygame.mixer.music.load(audio_file)
                        pygame.mixer.music.play(-1)  # Loop vô hạn
                    except Exception as e:
                        print(f"Lỗi phát âm thanh: {e}")
                
                # Phát trong thread riêng
                threading.Thread(target=play_sound, daemon=True).start()
            else:
                print(f"⚠️ Không tìm thấy file: {audio_file}")
        except Exception as e:
            print(f"Lỗi: {e}")
    
    def stop_alert_sound(self):
        """Dừng phát âm thanh"""
        if AUDIO_AVAILABLE:
            try:
                pygame.mixer.music.stop()
            except:
                pass
    
    def check_and_alert(self, fatigue_score, status_text):
        """Kiểm tra và phát cảnh báo"""
        current_time = time.time()
        
        if fatigue_score >= Config.FATIGUE_THRESHOLD_HIGH:
            # Mức nguy hiểm - BẮT ĐẦU phát âm thanh
            if not self.is_playing_danger_audio:
                self.play_alert_sound("danger")
                self.is_playing_danger_audio = True
                print(f"🔊 BẮT ĐẦU PHÁT: NGUY HIỂM - {status_text}")
            
        elif fatigue_score >= Config.FATIGUE_THRESHOLD_LOW:
            # Mức cảnh báo - KHÔNG phát âm thanh
            if self.is_playing_danger_audio:
                self.stop_alert_sound()
                self.is_playing_danger_audio = False
                print(f"🔇 DỪNG PHÁT: Xuống mức cảnh báo")
            
            # In cảnh báo (không tiếng bíp)
            if current_time - self.last_alert_time >= self.alert_cooldown:
                print(f"⚠️ CẢNH BÁO: {status_text} (Không có âm thanh)")
                self.last_alert_time = current_time
        else:
            # Bình thường - Dừng âm thanh nếu đang phát
            if self.is_playing_danger_audio:
                self.stop_alert_sound()
                self.is_playing_danger_audio = False
                print(f"✅ DỪNG PHÁT: Trở về bình thường")
        
    def draw_face_mesh(self, frame, landmarks, w, h):
        """Vẽ MediaPipe Face Mesh"""
        # Vẽ các điểm landmarks
        for idx, landmark in enumerate(landmarks):
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)
        
        # Vẽ các đường nối (tesselation)
        mp_face_mesh = mp.solutions.face_mesh
        connections = mp_face_mesh.FACEMESH_TESSELATION
        
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            
            start_point = landmarks[start_idx]
            end_point = landmarks[end_idx]
            
            start_x = int(start_point.x * w)
            start_y = int(start_point.y * h)
            end_x = int(end_point.x * w)
            end_y = int(end_point.y * h)
            
            cv2.line(frame, (start_x, start_y), (end_x, end_y), (0, 255, 0), 1)
        
        return frame
        
    def draw_face_tracking_box(self, frame, landmarks, w, h):
        """Vẽ khung tracking theo khuôn mặt (giống ảnh mẫu)"""
        # Lấy bounding box từ landmarks
        xs = [int(lm.x * w) for lm in landmarks]
        ys = [int(lm.y * h) for lm in landmarks]
        
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        # Mở rộng box một chút
        padding = 20
        min_x = max(0, min_x - padding)
        min_y = max(0, min_y - padding)
        max_x = min(w, max_x + padding)
        max_y = min(h, max_y + padding)
        
        # Màu xanh lá như trong ảnh
        color = (0, 255, 150)
        thickness = 3
        
        # Vẽ khung chữ nhật
        cv2.rectangle(frame, (min_x, min_y), (max_x, max_y), color, thickness)
        
        # Vẽ các góc bo tròn (corner markers)
        corner_length = 30
        
        # Top-left
        cv2.line(frame, (min_x, min_y), (min_x + corner_length, min_y), color, thickness + 2)
        cv2.line(frame, (min_x, min_y), (min_x, min_y + corner_length), color, thickness + 2)
        
        # Top-right
        cv2.line(frame, (max_x, min_y), (max_x - corner_length, min_y), color, thickness + 2)
        cv2.line(frame, (max_x, min_y), (max_x, min_y + corner_length), color, thickness + 2)
        
        # Bottom-left
        cv2.line(frame, (min_x, max_y), (min_x + corner_length, max_y), color, thickness + 2)
        cv2.line(frame, (min_x, max_y), (min_x, max_y - corner_length), color, thickness + 2)
        
        # Bottom-right
        cv2.line(frame, (max_x, max_y), (max_x - corner_length, max_y), color, thickness + 2)
        cv2.line(frame, (max_x, max_y), (max_x, max_y - corner_length), color, thickness + 2)
        
        # Text "REAL FACE" ở trên
        label = "REAL FACE"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        (text_w, text_h), _ = cv2.getTextSize(label, font, font_scale, 2)
        
        text_x = min_x + (max_x - min_x - text_w) // 2
        text_y = min_y - 10
        
        # Background cho text
        cv2.rectangle(frame, 
                     (text_x - 5, text_y - text_h - 5),
                     (text_x + text_w + 5, text_y + 5),
                     color, -1)
        
        cv2.putText(frame, label, (text_x, text_y), font, font_scale, 
                   (0, 0, 0), 2, cv2.LINE_AA)
        
        return frame, (min_x, min_y, max_x, max_y)
    
    def get_eye_points(self, landmarks, indices, w, h):
        points = []
        for idx in indices:
            x = int(landmarks[idx].x * w)
            y = int(landmarks[idx].y * h)
            points.append((x, y))
        return points
    
    def get_landmarks_2d(self, landmarks, w, h):
        coords = {}
        for idx in [LandmarkIndices.NOSE_TIP, LandmarkIndices.CHIN, 
                    LandmarkIndices.LEFT_EYE_CORNER, LandmarkIndices.RIGHT_EYE_CORNER,
                    LandmarkIndices.FOREHEAD]:
            coords[idx] = (int(landmarks[idx].x * w), int(landmarks[idx].y * h))
        return coords
    
    def calculate_perclos(self):
        if len(self.eye_state_window) == 0:
            return 0
        return sum(self.eye_state_window) / len(self.eye_state_window)
    
    def detect_blink_improved(self, current_ear):
        blink_detected = False
        
        if current_ear < Config.EAR_BLINK_THRESHOLD:
            if not self.is_blinking:
                self.is_blinking = True
                self.blink_start_frame = self.frame_counter
                self.closed_frames_count = 0
            self.closed_frames_count += 1
        else:
            if self.is_blinking:
                blink_duration = self.closed_frames_count
                interval_since_last_blink = self.frame_counter - self.last_blink_frame
                if (Config.BLINK_DURATION_MIN <= blink_duration <= Config.BLINK_DURATION_MAX and
                    interval_since_last_blink > Config.BLINK_INTERVAL_MIN):
                    blink_detected = True
                    self.blink_count += 1
                    self.last_blink_frame = self.frame_counter
                    self.blink_history.append(1)
                else:
                    self.blink_history.append(0)
                
                self.is_blinking = False
                self.closed_frames_count = 0
            else:
                self.blink_history.append(0)
        
        return blink_detected
    
    def calculate_blink_rate(self):
        if len(self.blink_history) < Config.FPS * 10:
            return 0
        
        blinks_in_window = sum(self.blink_history)
        window_duration_min = len(self.blink_history) / (Config.FPS * 60)
        if window_duration_min == 0:
            return 0
        
        blink_rate = blinks_in_window / window_duration_min
        return min(40, max(0, blink_rate))
    
    def calculate_fatigue_score(self, ear, perclos, yawn_count, head_pitch, pupil_ratio):
        ear_norm = np.clip((ear - 0.15) / (0.35 - 0.15), 0, 1)
        yawn_norm = np.clip(yawn_count / 10.0, 0, 1)
        head_norm = np.clip(head_pitch / 40.0, 0, 1)
        
        # Thêm yếu tố pupil
        pupil_abnormal = abs(pupil_ratio - 0.4) / 0.4  # Độ lệch khỏi mức bình thường
        pupil_norm = np.clip(pupil_abnormal, 0, 1)
        
        fatigue = (
            0.30 * (1 - ear_norm) +
            0.35 * perclos +
            0.15 * yawn_norm +
            0.10 * head_norm +
            0.10 * pupil_norm
        )
        
        return np.clip(fatigue, 0, 1)
    
    def process_frame(self, frame):
        """Xử lý frame - OPTIMIZED VERSION"""
        self.frame_counter += 1
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if not results.multi_face_landmarks:
            self.current_status = "Không phát hiện khuôn mặt"
            self.current_color = "warning"
            return frame
        
        face_landmarks = results.multi_face_landmarks[0]
        landmarks = face_landmarks.landmark
        
        # Vẽ Face Mesh
        if self.show_face_mesh:
            frame = self.draw_face_mesh(frame, landmarks, w, h)
        
        # Vẽ face tracking box
        frame, bbox = self.draw_face_tracking_box(frame, landmarks, w, h)
        
        # Lấy điểm eye, iris
        left_eye = self.get_eye_points(landmarks, LandmarkIndices.LEFT_EYE, w, h)
        right_eye = self.get_eye_points(landmarks, LandmarkIndices.RIGHT_EYE, w, h)
        left_iris = self.get_eye_points(landmarks, LandmarkIndices.LEFT_IRIS, w, h)
        right_iris = self.get_eye_points(landmarks, LandmarkIndices.RIGHT_IRIS, w, h)
        
        # Tính toán iris/pupil
        left_iris_size = PupilAnalyzer.calculate_iris_size(left_iris)
        right_iris_size = PupilAnalyzer.calculate_iris_size(right_iris)
        left_iris_center = PupilAnalyzer.calculate_pupil_center(left_iris)
        right_iris_center = PupilAnalyzer.calculate_pupil_center(right_iris)
        
        left_eye_width = math.dist(left_eye[0], left_eye[3])
        right_eye_width = math.dist(right_eye[0], right_eye[3])
        
        pupil_ratio, pupil_state = PupilAnalyzer.estimate_pupil_dilation(
            left_iris_size, right_iris_size, left_eye_width, right_eye_width
        )
        
        # Pupil movement
        pupil_movement = 0
        if left_iris_center and right_iris_center:
            pupil_movement = PupilAnalyzer.analyze_pupil_movement(
                left_iris_center, right_iris_center,
                self.prev_left_pupil, self.prev_right_pupil
            )
            self.pupil_movement_history.append(pupil_movement)
            self.prev_left_pupil = left_iris_center
            self.prev_right_pupil = right_iris_center
        
        # Mouth points
        mouth_points = []
        for idx in LandmarkIndices.MOUTH_OUTER:
            mouth_points.append((int(landmarks[idx].x * w), int(landmarks[idx].y * h)))
        mouth_vertical = [
            (int(landmarks[13].x * w), int(landmarks[13].y * h)),
            (int(landmarks[14].x * w), int(landmarks[14].y * h))
        ]
        mouth_corners = [
            (int(landmarks[61].x * w), int(landmarks[61].y * h)),
            (int(landmarks[291].x * w), int(landmarks[291].y * h))
        ]
        landmarks_2d = self.get_landmarks_2d(landmarks, w, h)
        
        # Glasses & Smile detection (IMPROVED)
        if self.glass_check_counter % 20 == 0:
            self.has_glasses = FatigueMetrics.detect_glasses_improved(
                left_eye, right_eye, left_iris, right_iris
            )
        self.glass_check_counter += 1
        
        self.is_smiling, smile_score = FatigueMetrics.detect_smile_optimized(
            mouth_corners, mouth_vertical, mouth_points
        )
        
        # Calculate metrics
        left_ear = FatigueMetrics.calculate_ear(left_eye)
        right_ear = FatigueMetrics.calculate_ear(right_eye)
        avg_ear = (left_ear + right_ear) / 2.0
        
        raw_mar, mouth_area = FatigueMetrics.calculate_mar_advanced(mouth_points, mouth_vertical)
        raw_head = FatigueMetrics.calculate_head_pose(landmarks_2d)
        
        # Eye state
        is_eye_closed = 1 if avg_ear < Config.EAR_THRESHOLD else 0
        self.eye_state_window.append(is_eye_closed)
        
        # Blink detection
        self.detect_blink_improved(avg_ear)
        
        # Yawn detection
        current_time = time.time()
        if raw_mar > Config.MAR_THRESHOLD and mouth_area > 500:
            self.yawn_frames_counter += 1
            if self.yawn_frames_counter >= Config.MAR_SUSTAINED_FRAMES and not self.is_yawning:
                if current_time - self.last_yawn_time > 2:
                    self.yawn_count += 1
                    self.is_yawning = True
                    self.last_yawn_time = current_time
        else:
            self.yawn_frames_counter = 0
            self.is_yawning = False
        
        # PERCLOS & Fatigue
        perclos = self.calculate_perclos()
        blink_rate = self.calculate_blink_rate()
        avg_pupil_movement = np.mean(self.pupil_movement_history) if len(self.pupil_movement_history) > 0 else 0
        
        fatigue_score = self.calculate_fatigue_score(avg_ear, perclos, self.yawn_count, raw_head, pupil_ratio)
        
        # Status
        if fatigue_score >= Config.FATIGUE_THRESHOLD_HIGH:
            color = (0, 0, 255)
            color_name = "danger"
            status_text = "Nguy hiem - Can nghi ngoi"
        elif fatigue_score >= Config.FATIGUE_THRESHOLD_LOW:
            color = (0, 165, 255)
            color_name = "warning"
            status_text = "Canh bao - Met moi"
        else:
            color = (0, 255, 0)
            color_name = "success"
            status_text = "Binh thuong"
        
        self.current_status = status_text
        self.current_color = color_name
        
        # Kiểm tra và phát cảnh báo âm thanh
        self.check_and_alert(fatigue_score, status_text)
        
        # Store metrics
        self.current_metrics = {
            'ear': float(avg_ear),
            'mar': float(raw_mar),
            'perclos': float(perclos),
            'head_pitch': float(raw_head),
            'blink_rate': float(blink_rate),
            'yawn_count': int(self.yawn_count),
            'pupil_ratio': float(pupil_ratio),
            'pupil_state': pupil_state,
            'pupil_movement': float(avg_pupil_movement),
            'fatigue_score': float(fatigue_score),
            'has_glasses': bool(self.has_glasses),
            'is_smiling': bool(self.is_smiling),
            'smile_score': float(smile_score) if 'smile_score' in locals() else 0,
            'status': status_text,
            'color': color_name,
            'blink_count': self.blink_count,
            'frame_count': self.frame_counter,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # KHÔNG vẽ compact info nữa - chỉ hiển thị face mesh
        
        # Status bar
        status_y = h - 20
        cv2.rectangle(frame, (0, status_y - 30), (w, h), (0, 0, 0), -1)
        cv2.putText(frame, status_text, (w//2 - 150, status_y), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        
        # Fatigue score (góc phải trên)
        cv2.putText(frame, f"FATIGUE: {fatigue_score:.1%}", (w - 200, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        
        return frame

# ===========================
# CAMERA & VIDEO STREAMING
# ===========================
detector = GlobalFatigueDetector()
camera = None

def init_camera():
    global camera
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    
    for backend in backends:
        print(f"Thử mở camera với backend: {backend}")
        cam = cv2.VideoCapture(0, backend)
        if cam.isOpened():
            cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cam.set(cv2.CAP_PROP_FPS, 30)
            cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            ret, frame = cam.read()
            if ret and frame is not None:
                print(f"✅ Camera OK với backend {backend}")
                camera = cam
                return True
            cam.release()
    
    print("❌ Không thể mở camera!")
    return False

init_camera()

def generate_frames():
    global camera
    
    while True:
        if camera is None or not camera.isOpened():
            init_camera()
            time.sleep(1)
            continue
        
        try:
            success, frame = camera.read()
            
            if not success or frame is None:
                time.sleep(0.1)
                continue
            
            frame = cv2.flip(frame, 1)
            frame = detector.process_frame(frame)
            
            ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ret:
                continue
                
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        except Exception as e:
            print(f"Lỗi: {e}")
            time.sleep(0.1)
            continue

# ===========================
# FLASK ROUTES
# ===========================
@app.route('/')
def index():
    return render_template('dashboard_stream.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/realtime-status')
def get_realtime_status():
    return jsonify(detector.current_metrics)

@app.route('/api/stats')
def get_stats():
    return jsonify({
        'total_alerts': detector.yawn_count,
        'avg_fatigue': round(detector.current_metrics.get('fatigue_score', 0) * 100, 1),
        'blink_count': detector.blink_count,
        'pupil_state': detector.current_metrics.get('pupil_state', 'unknown')
    })

@app.route('/api/reset', methods=['POST'])
def reset_counters():
    detector.yawn_count = 0
    detector.blink_count = 0
    detector.frame_counter = 0
    detector.blink_history.clear()
    detector.pupil_movement_history.clear()
    detector.prev_left_pupil = None
    detector.prev_right_pupil = None
    return jsonify({'success': True, 'message': 'Đã reset thành công'})

@app.route('/api/set-audio-files', methods=['POST'])
def set_audio_files():
    """Thiết lập file âm thanh tùy chỉnh"""
    data = request.get_json()
    warning_file = data.get('warning_file', 'warning.mp3')
    danger_file = data.get('danger_file', 'danger.mp3')
    
    detector.warning_audio = warning_file
    detector.danger_audio = danger_file
    
    return jsonify({
        'success': True,
        'warning_file': warning_file,
        'danger_file': danger_file
    })

# ===========================
# MAIN
# ===========================
if __name__ == '__main__':
    print("=" * 80)
    print("🚀 HỆ THỐNG PHÁT HIỆN MỆT MỎI - AUDIO ALERT + SMILE DETECTION")
    print("=" * 80)
    print()
    print("✨ TÍNH NĂNG:")
    print("  ✅ Face tracking box (khung xanh theo khuôn mặt)")
    print("  ✅ Phát hiện và theo dõi mống mắt (pupil/iris detection)")
    print("  ✅ Phát hiện cười (smile detection) - Đã cải thiện")
    print("  ✅ CẢNH BÁO ÂM THANH từ file MP3 tùy chỉnh")
    print()
    print("🔊 CẢNH BÁO ÂM THANH:")
    print("  • Chỉ đặt 1 file: danger.mp3 vào thư mục gốc")
    print("  • Nguy hiểm (>65%): Phát danger.mp3 liên tục (loop)")
    print("  • Cảnh báo (40-65%): KHÔNG có âm thanh")
    print("  • Bình thường (<40%): Tự động DỪNG phát")
    print()
    print("😊 PHÁT HIỆN CƯỜI:")
    print("  • Đã giảm ngưỡng để nhạy hơn")
    print("  • Chỉ cần 3/5 điều kiện thay vì tất cả")
    print("  • Dễ phát hiện cười tự nhiên hơn")
    print()
    print("📊 Dashboard: http://localhost:5000")
    print()
    print("🎨 MÀU SẮC:")
    print("  🟢 XANH LÁ = Bình thường (<40%)")
    print("  🟠 CAM     = Cảnh báo (40-65%)")
    print("  🔴 ĐỎ      = Nguy hiểm (>65%)")
    print()
    if not AUDIO_AVAILABLE:
        print("⚠️  Cài đặt pygame: pip install pygame")
        print()
    print("✅ Hệ thống đã sẵn sàng!")
    print()
    
    app.run(debug=False, host='0.0.0.0', port=5000, threaded=True)