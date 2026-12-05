import sys
from pathlib import Path
from datetime import datetime
import time
import csv
import threading

import cv2
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFrame, QStackedWidget,
    QSizePolicy, QGridLayout, QFileDialog, QMessageBox,
    QDoubleSpinBox, QSpinBox, QProgressBar, QListWidget, QTableWidget,
    QTableWidgetItem, QHeaderView, QAbstractItemView, QDialog, QSlider
)
from PyQt5.QtCore import Qt, QThread, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage

from detection.history_manager import HistoryManager
from detection.config_manager import ConfigManager


# 项目路径
# 项目根目录（自动定位，不依赖电脑上的固定路径）
PROJECT_DIR = Path(__file__).resolve().parent.parent

# 模型路径
MODEL_PATH = PROJECT_DIR / "models" / "fireguard_best.pt"

# 检测结果保存路径
RESULT_DIR = PROJECT_DIR / "results" / "images"
VIDEO_RESULT_DIR = PROJECT_DIR / "results" / "videos"
CAMERA_RECORD_DIR = PROJECT_DIR / "results" / "camera"

# 历史记录保存路径
RECORD_DIR = PROJECT_DIR / "records"
ALERT_LOG_PATH = RECORD_DIR / "alerts.csv"


class VideoPlaybackDialog(QDialog):
    """使用 OpenCV 在应用内回放已保存的视频检测结果。"""

    def __init__(self, video_path, parent=None):
        super().__init__(parent)
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"回放文件不存在：{self.video_path}")

        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                "无法打开该视频文件。请确认文件完整，且 OpenCV 支持其编码格式。"
            )

        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps <= 0 or self.fps > 240:
            self.fps = 25.0
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.current_frame = 0
        self.current_pixmap = None
        self._was_playing_before_seek = False

        self.setWindowTitle("FireGuard AI - 检测结果回放")
        self.resize(1000, 720)
        self.setMinimumSize(760, 560)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 18)
        root.setSpacing(12)

        header = QHBoxLayout()
        header_text = QVBoxLayout()
        header_text.setSpacing(3)
        title = QLabel("检测结果回放")
        title.setObjectName("playback_title")
        subtitle = QLabel(self.video_path.name)
        subtitle.setObjectName("playback_subtitle")
        subtitle.setWordWrap(True)
        header_text.addWidget(title)
        header_text.addWidget(subtitle)
        header.addLayout(header_text, 1)
        self.playback_state = QLabel("已暂停")
        self.playback_state.setObjectName("playback_state")
        header.addWidget(self.playback_state, 0, Qt.AlignRight | Qt.AlignVCenter)
        root.addLayout(header)

        screen = QFrame()
        screen.setObjectName("playback_screen")
        screen_layout = QVBoxLayout(screen)
        screen_layout.setContentsMargins(8, 8, 8, 8)
        self.video_label = QLabel("正在读取视频画面...")
        self.video_label.setObjectName("playback_video")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 380)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        screen_layout.addWidget(self.video_label, 1)
        root.addWidget(screen, 1)

        timeline = QHBoxLayout()
        self.current_time_label = QLabel("00:00")
        self.current_time_label.setObjectName("playback_time")
        self.seek_slider = QSlider(Qt.Horizontal)
        self.seek_slider.setObjectName("playback_slider")
        self.seek_slider.setRange(0, max(0, self.total_frames - 1))
        self.seek_slider.setSingleStep(1)
        self.seek_slider.setPageStep(max(1, int(self.fps * 5)))
        self.seek_slider.sliderPressed.connect(self._on_slider_pressed)
        self.seek_slider.sliderReleased.connect(self._on_slider_released)
        self.total_time_label = QLabel(self._format_time(self.total_frames / self.fps))
        self.total_time_label.setObjectName("playback_time")
        timeline.addWidget(self.current_time_label)
        timeline.addWidget(self.seek_slider, 1)
        timeline.addWidget(self.total_time_label)
        root.addLayout(timeline)

        controls = QHBoxLayout()
        controls.addStretch()
        self.play_button = QPushButton("播放")
        self.play_button.setObjectName("primary_button")
        self.play_button.setMinimumWidth(110)
        self.play_button.clicked.connect(self.toggle_playback)

        self.stop_button = QPushButton("停止 / 重置")
        self.stop_button.setObjectName("action_button")
        self.stop_button.clicked.connect(self.stop_playback)

        close_button = QPushButton("关闭")
        close_button.setObjectName("action_button")
        close_button.clicked.connect(self.close)

        controls.addWidget(self.play_button)
        controls.addWidget(self.stop_button)
        controls.addWidget(close_button)
        root.addLayout(controls)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._play_next_frame)
        self.timer_interval = max(10, int(round(1000.0 / self.fps)))

        # 打开窗口时先显示首帧，等待用户点击播放。
        ok, frame = self.cap.read()
        if not ok:
            self.cap.release()
            raise RuntimeError("视频文件无法读取有效画面。")
        self._display_frame(frame, 0)
        # 首帧已经显示，下一次定时读取从第二帧开始，避免重复首帧。
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 1)

        self.setStyleSheet(r"""
            QDialog { background-color: #0A1220; color: #E7EEF8; }
            QLabel#playback_title { color: #F3F7FC; font-size: 21px; font-weight: 800; }
            QLabel#playback_subtitle { color: #8499B2; font-size: 10px; }
            QLabel#playback_state {
                color: #70D8B3; background-color: #102B2A;
                border: 1px solid #1D5147; border-radius: 10px;
                padding: 7px 12px; font-weight: 700;
            }
            QFrame#playback_screen {
                background-color: #050A12; border: 1px solid #20364F; border-radius: 10px;
            }
            QLabel#playback_video { background-color: #050A12; color: #71849B; }
            QLabel#playback_time { color: #9CB0C7; font-size: 10px; min-width: 48px; }
            QSlider#playback_slider::groove:horizontal {
                height: 5px; background: #263A52; border-radius: 2px;
            }
            QSlider#playback_slider::sub-page:horizontal { background: #38BDF8; border-radius: 2px; }
            QSlider#playback_slider::handle:horizontal {
                background: #DDF5FF; width: 13px; margin: -5px 0;
                border-radius: 6px; border: 1px solid #38BDF8;
            }
            QPushButton {
                border-radius: 6px; padding: 8px 16px;
                background-color: #263B55; color: #E5EAF3;
                border: 1px solid #3B526E;
            }
            QPushButton#primary_button {
                background-color: #0877B9; color: white; border: none; font-weight: 700;
            }
            QPushButton:hover { background-color: #345273; }
            QPushButton#primary_button:hover { background-color: #0B91D8; }
        """)

    @staticmethod
    def _format_time(seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        if hours:
            return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
        return f"{minutes:02d}:{seconds:02d}"

    def _display_frame(self, frame, frame_index):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data, width, height, channels * width, QImage.Format_RGB888
        ).copy()
        self.current_pixmap = QPixmap.fromImage(image)
        self._fit_current_frame()

        self.current_frame = max(0, int(frame_index))
        self.seek_slider.blockSignals(True)
        self.seek_slider.setValue(self.current_frame)
        self.seek_slider.blockSignals(False)
        self.current_time_label.setText(
            self._format_time(self.current_frame / self.fps)
        )

    def _fit_current_frame(self):
        if self.current_pixmap is None or self.current_pixmap.isNull():
            return
        self.video_label.setPixmap(self.current_pixmap.scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        ))

    def toggle_playback(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_button.setText("继续播放")
            self.playback_state.setText("已暂停")
            return

        if self.total_frames > 0 and self.current_frame >= self.total_frames - 1:
            self._seek_to_frame(0)
        self.timer.start(self.timer_interval)
        self.play_button.setText("暂停")
        self.playback_state.setText("正在播放")

    def _play_next_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            self.timer.stop()
            self.play_button.setText("重新播放")
            self.playback_state.setText("播放结束")
            return

        frame_index = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self._display_frame(frame, frame_index)

    def _seek_to_frame(self, frame_index):
        if self.total_frames > 0:
            frame_index = max(0, min(int(frame_index), self.total_frames - 1))
        else:
            frame_index = max(0, int(frame_index))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.cap.read()
        if not ok:
            return
        actual_index = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        self._display_frame(frame, max(0, actual_index))

    def _on_slider_pressed(self):
        self._was_playing_before_seek = self.timer.isActive()
        if self.timer.isActive():
            self.timer.stop()

    def _on_slider_released(self):
        self._seek_to_frame(self.seek_slider.value())
        if self._was_playing_before_seek:
            self.timer.start(self.timer_interval)
            self.play_button.setText("暂停")
            self.playback_state.setText("正在播放")
        else:
            self.play_button.setText("继续播放" if self.current_frame else "播放")
            self.playback_state.setText("已暂停")

    def stop_playback(self):
        self.timer.stop()
        self._seek_to_frame(0)
        self.play_button.setText("播放")
        self.playback_state.setText("已停止")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_current_frame()

    def closeEvent(self, event):
        self.timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        event.accept()


class VideoWorker(QThread):
    """在后台线程中执行视频检测，避免阻塞 PyQt 主界面。"""

    task_succeeded = pyqtSignal(dict)
    task_failed = pyqtSignal(str)

    def __init__(self, video_path, output_path, confidence, iou=0.70):
        super().__init__()
        self.video_path = str(video_path)
        self.output_path = str(output_path)
        self.confidence = float(confidence)
        self.iou = float(iou)

    def run(self):
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH}")

            # 使用已经编写并测试过的视频检测核心模块
            from detection.video_detector import VideoDetector

            detector = VideoDetector(MODEL_PATH)
            result = detector.detect_video(
                self.video_path,
                self.output_path,
                confidence=self.confidence,
                iou=self.iou
            )
            self.task_succeeded.emit(result)
        except Exception as exc:
            self.task_failed.emit(f"{type(exc).__name__}: {exc}")


class CameraWorker(QThread):
    """后台摄像头推理线程，支持将带检测框的实时画面录制为 MP4。"""

    frame_ready = pyqtSignal(QImage)
    stats_ready = pyqtSignal(int, int, float)
    alert_triggered = pyqtSignal(dict)
    alert_state_ready = pyqtSignal(bool, bool)
    camera_failed = pyqtSignal(str)
    session_completed = pyqtSignal(dict)
    recording_started = pyqtSignal(str)
    recording_stopped = pyqtSignal(str, int, int, int)
    recording_failed = pyqtSignal(str)

    def __init__(
        self, model_path, camera_index=0, confidence=0.25, iou=0.70,
        trigger_frames=3, clear_frames=3, parent=None
    ):
        super().__init__(parent)
        self.model_path = str(model_path)
        self.camera_index = int(camera_index)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.trigger_frames = int(trigger_frames)
        self.clear_frames = int(clear_frames)
        self._running = True

        # GUI 线程只提交录制请求，所有 VideoWriter 操作都在摄像头线程内完成。
        self._record_lock = threading.Lock()
        self._pending_record_path = None
        self._stop_recording_requested = False
        self._recording_active = False

    def stop(self):
        self._running = False

    def request_start_recording(self, output_path):
        with self._record_lock:
            if self._recording_active or self._pending_record_path:
                return False
            self._pending_record_path = str(output_path)
            self._stop_recording_requested = False
            return True

    def request_stop_recording(self):
        with self._record_lock:
            if not self._recording_active and not self._pending_record_path:
                return False
            self._stop_recording_requested = True
            return True

    def _set_recording_active(self, active):
        with self._record_lock:
            self._recording_active = bool(active)

    def run(self):
        cap = None
        writer = None
        active_record_path = None
        recorded_frames = 0
        recorded_fire_count = 0
        recorded_smoke_count = 0
        frame_count = 0
        total_fire_count = 0
        total_smoke_count = 0
        confidence_sum = 0.0
        confidence_count = 0
        failed = False
        try:
            if not Path(self.model_path).is_file():
                raise FileNotFoundError(f"找不到模型文件：{self.model_path}")

            from ultralytics import YOLO
            from detection.alert_manager import AlertManager

            model = YOLO(self.model_path)
            alert_manager = AlertManager(
                trigger_frames=self.trigger_frames,
                clear_frames=self.clear_frames
            )
            previous_alert_state = (False, False)
            self.alert_state_ready.emit(False, False)

            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                raise RuntimeError(
                    "无法打开电脑摄像头。请检查摄像头是否被其他程序占用，"
                    "并确认系统已允许桌面应用访问摄像头。"
                )

            capture_fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not 1.0 <= capture_fps <= 120.0:
                capture_fps = 20.0

            last_time = time.perf_counter()
            smoothed_fps = 0.0

            while self._running:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("摄像头画面读取失败，请检查摄像头连接。")

                result = model.predict(
                    source=frame,
                    conf=self.confidence,
                    iou=self.iou,
                    verbose=False
                )[0]
                annotated = result.plot()

                fire_count = 0
                smoke_count = 0
                fire_confidences = []
                smoke_confidences = []
                if result.boxes is not None and len(result.boxes) > 0:
                    class_ids = result.boxes.cls.tolist()
                    scores = result.boxes.conf.tolist()
                    for class_id, score in zip(class_ids, scores):
                        class_name = str(result.names[int(class_id)]).lower()
                        if class_name == "fire":
                            fire_count += 1
                            fire_confidences.append(float(score))
                        elif class_name == "smoke":
                            smoke_count += 1
                            smoke_confidences.append(float(score))

                frame_count += 1
                total_fire_count += fire_count
                total_smoke_count += smoke_count
                frame_confidences = fire_confidences + smoke_confidences
                confidence_sum += sum(frame_confidences)
                confidence_count += len(frame_confidences)

                # 处理 GUI 线程提交的录像启动/停止请求。
                with self._record_lock:
                    pending_path = self._pending_record_path
                    self._pending_record_path = None
                    stop_requested = self._stop_recording_requested
                    self._stop_recording_requested = False

                if pending_path and writer is None:
                    try:
                        output = Path(pending_path)
                        output.parent.mkdir(parents=True, exist_ok=True)
                        height, width = annotated.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                        candidate_writer = cv2.VideoWriter(
                            str(output), fourcc, capture_fps, (width, height)
                        )
                        if not candidate_writer.isOpened():
                            candidate_writer.release()
                            raise RuntimeError(
                                "无法创建 MP4 录像文件。请检查 results\\camera 文件夹权限。"
                            )
                        writer = candidate_writer
                        active_record_path = str(output)
                        recorded_frames = 0
                        recorded_fire_count = 0
                        recorded_smoke_count = 0
                        self._set_recording_active(True)
                        self.recording_started.emit(active_record_path)
                    except Exception as record_exc:
                        self._set_recording_active(False)
                        self.recording_failed.emit(
                            f"{type(record_exc).__name__}: {record_exc}"
                        )

                if writer is not None:
                    writer.write(annotated)
                    recorded_frames += 1
                    recorded_fire_count += fire_count
                    recorded_smoke_count += smoke_count

                # 停止检测时也会在 finally 中关闭 writer，确保 MP4 文件写入完整索引。
                if stop_requested and writer is not None:
                    writer.release()
                    writer = None
                    self._set_recording_active(False)
                    self.recording_stopped.emit(
                        active_record_path,
                        recorded_frames,
                        recorded_fire_count,
                        recorded_smoke_count,
                    )
                    active_record_path = None

                # 连续多帧检测到同类目标才触发预警。
                events = alert_manager.update(
                    fire_count=fire_count,
                    smoke_count=smoke_count,
                    fire_confidence=max(fire_confidences, default=0.0),
                    smoke_confidence=max(smoke_confidences, default=0.0),
                )
                for event in events:
                    self.alert_triggered.emit(event)

                current_alert_state = (
                    alert_manager.is_active("fire"),
                    alert_manager.is_active("smoke"),
                )
                if current_alert_state != previous_alert_state:
                    self.alert_state_ready.emit(*current_alert_state)
                    previous_alert_state = current_alert_state

                now = time.perf_counter()
                elapsed = max(now - last_time, 1e-6)
                instant_fps = 1.0 / elapsed
                smoothed_fps = (
                    instant_fps if smoothed_fps <= 0
                    else 0.8 * smoothed_fps + 0.2 * instant_fps
                )
                last_time = now

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                height, width, channels = rgb.shape
                qimage = QImage(
                    rgb.data,
                    width,
                    height,
                    channels * width,
                    QImage.Format_RGB888
                ).copy()

                self.frame_ready.emit(qimage)
                self.stats_ready.emit(
                    fire_count,
                    smoke_count,
                    float(smoothed_fps)
                )

        except Exception as exc:
            failed = True
            self.camera_failed.emit(f"{type(exc).__name__}: {exc}")
        finally:
            if cap is not None:
                cap.release()
            if writer is not None:
                writer.release()
                self._set_recording_active(False)
                self.recording_stopped.emit(
                    active_record_path or "",
                    recorded_frames,
                    recorded_fire_count,
                    recorded_smoke_count,
                )
            with self._record_lock:
                pending_path = self._pending_record_path
                self._pending_record_path = None
                self._stop_recording_requested = False
                self._recording_active = False
            if pending_path:
                self.recording_failed.emit("摄像头检测已结束，录像尚未启动，因此未生成录像文件。")
            if frame_count > 0:
                average_confidence = (
                    confidence_sum / confidence_count if confidence_count else None
                )
                self.session_completed.emit({
                    "total_frames": frame_count,
                    "fire_count": total_fire_count,
                    "smoke_count": total_smoke_count,
                    "avg_confidence": average_confidence,
                    "status": "异常停止" if failed else "已停止",
                })

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("FireGuard AI - 智能火灾检测系统")
        self.resize(1280, 820)
        self.setMinimumSize(1000, 650)

        self.pages = [
            "系统首页",
            "图片检测",
            "视频检测",
            "摄像头检测",
            "智能预警",
            "历史记录",
            "模型实验室",
            "系统设置"
        ]

        self.nav_buttons = []

        # 图片检测相关变量
        self.model = None
        self.current_image_path = None
        self.current_pixmap = None
        self.detected_image = None

        # 视频检测相关变量
        self.current_video_path = None
        self.video_output_path = None
        self.video_worker = None
        self.playback_dialogs = []

        # 摄像头检测相关变量
        self.camera_worker = None
        self.camera_current_pixmap = None
        self.last_camera_recording_path = None
        self.camera_recording_pending = False
        self.camera_recording_active = False
        self.fire_alert_active = False
        self.smoke_alert_active = False

        # 统一历史记录与系统配置管理器
        self.history_manager = HistoryManager()
        self.config_manager = ConfigManager()

        self.init_ui()
        self.apply_style()

    def init_ui(self):
        central = QWidget()
        central.setObjectName("app_root")
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 左侧品牌与导航区
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(238)

        side_layout = QVBoxLayout(sidebar)
        side_layout.setContentsMargins(20, 28, 20, 20)
        side_layout.setSpacing(10)

        logo = QLabel("🔥  FireGuard AI")
        logo.setObjectName("logo")
        side_layout.addWidget(logo)

        subtitle = QLabel("智能火灾与烟雾检测系统")
        subtitle.setObjectName("subtitle")
        side_layout.addWidget(subtitle)

        brand_tag = QLabel("AI FIRE MONITORING  /  YOLO11")
        brand_tag.setObjectName("brand_tag")
        side_layout.addWidget(brand_tag)

        side_layout.addSpacing(28)

        workspace_title = QLabel("工作空间")
        workspace_title.setObjectName("nav_title")
        side_layout.addWidget(workspace_title)

        nav_display_names = [
            "01   系统首页", "02   图片检测", "03   视频检测", "04   摄像头检测",
            "05   智能预警", "06   历史记录", "07   模型实验室", "08   系统设置"
        ]

        for index, name in enumerate(self.pages):
            if index == 4:
                side_layout.addSpacing(16)
                system_title = QLabel("系统管理")
                system_title.setObjectName("nav_title")
                side_layout.addWidget(system_title)

            button = QPushButton(nav_display_names[index])
            button.setObjectName("nav_button")
            button.setCursor(Qt.PointingHandCursor)
            button.setMinimumHeight(44)
            button.setProperty("active", False)
            button.clicked.connect(
                lambda checked=False, i=index: self.switch_page(i)
            )
            side_layout.addWidget(button)
            self.nav_buttons.append(button)

        side_layout.addStretch()

        footer_line = QFrame()
        footer_line.setObjectName("sidebar_line")
        footer_line.setFixedHeight(1)
        side_layout.addWidget(footer_line)

        footer_status = QLabel("●  MODEL READY")
        footer_status.setObjectName("sidebar_status")
        side_layout.addWidget(footer_status)

        version = QLabel("FIREGUARD AI  ·  VERSION 1.0")
        version.setObjectName("version")
        side_layout.addWidget(version)

        # 右侧主内容区
        right_area = QWidget()
        right_area.setObjectName("content_area")
        right_layout = QVBoxLayout(right_area)
        right_layout.setContentsMargins(30, 24, 30, 24)
        right_layout.setSpacing(18)

        # 页面标题与系统状态
        top_bar = QHBoxLayout()
        top_bar.setSpacing(12)

        title_group = QVBoxLayout()
        title_group.setSpacing(3)

        self.page_title = QLabel("系统首页")
        self.page_title.setObjectName("page_title")

        page_kicker = QLabel("FIREGUARD AI  /  INTELLIGENT MONITORING")
        page_kicker.setObjectName("page_kicker")

        title_group.addWidget(self.page_title)
        title_group.addWidget(page_kicker)
        top_bar.addLayout(title_group)
        top_bar.addStretch()

        status_pill = QFrame()
        status_pill.setObjectName("status_pill")
        status_layout = QHBoxLayout(status_pill)
        status_layout.setContentsMargins(13, 8, 13, 8)
        status_layout.setSpacing(8)

        status_dot = QLabel("●")
        status_dot.setObjectName("status_dot")
        system_status = QLabel("系统运行正常")
        system_status.setObjectName("status")
        status_layout.addWidget(status_dot)
        status_layout.addWidget(system_status)
        top_bar.addWidget(status_pill)

        right_layout.addLayout(top_bar)

        header_line = QFrame()
        header_line.setObjectName("header_line")
        header_line.setFixedHeight(1)
        right_layout.addWidget(header_line)

        # 页面容器
        self.stack = QStackedWidget()
        self.stack.setObjectName("page_stack")
        self.stack.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        for index, name in enumerate(self.pages):
            self.stack.addWidget(self.create_page(index, name))

        right_layout.addWidget(self.stack, 1)

        main_layout.addWidget(sidebar)
        main_layout.addWidget(right_area, 1)
        self.switch_page(0)

    def create_card(self, title, value, description):
        card = QFrame()
        card.setObjectName("info_card")

        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(10)

        title_label = QLabel(title)
        title_label.setObjectName("card_title")

        value_label = QLabel(value)
        value_label.setObjectName("card_value")

        desc_label = QLabel(description)
        desc_label.setObjectName("card_desc")
        desc_label.setWordWrap(True)

        layout.addWidget(title_label)
        layout.addWidget(value_label)
        layout.addWidget(desc_label)
        layout.addStretch()

        return card

    def create_dashboard_metric(self, eyebrow, value, caption, accent="cyan"):
        card = QFrame()
        card.setObjectName("dashboard_metric")
        card.setProperty("accent", accent)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(7)

        eyebrow_label = QLabel(eyebrow)
        eyebrow_label.setObjectName("metric_eyebrow")
        value_label = QLabel(value)
        value_label.setObjectName("metric_value")
        caption_label = QLabel(caption)
        caption_label.setObjectName("metric_caption")
        caption_label.setWordWrap(True)

        layout.addWidget(eyebrow_label)
        layout.addWidget(value_label)
        layout.addWidget(caption_label)
        layout.addStretch()
        return card

    def create_dashboard_feature(self, icon_text, title, description, page_index, tag):
        card = QFrame()
        card.setObjectName("feature_card")
        card.setCursor(Qt.PointingHandCursor)
        layout = QHBoxLayout(card)
        layout.setContentsMargins(15, 14, 15, 14)
        layout.setSpacing(12)

        icon = QLabel(icon_text)
        icon.setObjectName("feature_icon")
        icon.setAlignment(Qt.AlignCenter)
        icon.setFixedSize(42, 42)
        icon.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        text_layout = QVBoxLayout()
        text_layout.setSpacing(4)
        title_label = QLabel(title)
        title_label.setObjectName("feature_title")
        desc_label = QLabel(description)
        desc_label.setObjectName("feature_desc")
        desc_label.setWordWrap(True)
        tag_label = QLabel(tag)
        tag_label.setObjectName("feature_tag")
        title_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        desc_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        tag_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        text_layout.addWidget(title_label)
        text_layout.addWidget(desc_label)
        text_layout.addWidget(tag_label)
        layout.addWidget(icon, 0, Qt.AlignTop)
        layout.addLayout(text_layout, 1)

        # 卡片点击后切换到对应功能页面。
        card.mousePressEvent = lambda event, idx=page_index: self.switch_page(idx)
        return card

    def create_dashboard_page(self):
        """简洁版智慧消防首页：突出模型状态、快速入口和真实历史记录。"""
        page = QWidget()
        page.setObjectName("dashboard_page")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 3, 2, 2)
        layout.setSpacing(14)

        # 主视觉区：简短说明 + 模型状态，不堆叠过多装饰信息。
        hero = QFrame()
        hero.setObjectName("hero_panel")
        hero_layout = QHBoxLayout(hero)
        hero_layout.setContentsMargins(24, 20, 24, 20)
        hero_layout.setSpacing(18)

        hero_text = QVBoxLayout()
        hero_text.setSpacing(7)
        kicker = QLabel("FIREGUARD AI  /  SMART FIRE MONITORING")
        kicker.setObjectName("hero_kicker")
        title = QLabel("让火焰与烟雾\n更早被发现")
        title.setObjectName("hero_title")
        description = QLabel(
            "基于 YOLO11 的火焰与烟雾检测平台，支持图片、视频和摄像头检测，"
            "并通过连续多帧判断辅助触发预警。"
        )
        description.setObjectName("hero_desc")
        description.setWordWrap(True)
        hero_text.addWidget(kicker)
        hero_text.addWidget(title)
        hero_text.addWidget(description)

        action_row = QHBoxLayout()
        start_button = QPushButton("开始图片检测  →")
        start_button.setObjectName("primary_button")
        start_button.clicked.connect(lambda: self.switch_page(1))
        alert_button = QPushButton("查看智能预警")
        alert_button.setObjectName("action_button")
        alert_button.clicked.connect(lambda: self.switch_page(4))
        action_row.addWidget(start_button)
        action_row.addWidget(alert_button)
        action_row.addStretch()
        hero_text.addLayout(action_row)
        hero_layout.addLayout(hero_text, 1)

        model_box = QFrame()
        model_box.setObjectName("hero_side")
        model_layout = QVBoxLayout(model_box)
        model_layout.setContentsMargins(18, 15, 18, 15)
        model_layout.setSpacing(7)
        model_heading = QLabel("当前部署模型")
        model_heading.setObjectName("hero_side_title")
        model_name = QLabel("YOLO11n")
        model_name.setObjectName("hero_model")
        model_detail = QLabel("2 类目标  ·  640 × 640 输入")
        model_detail.setObjectName("hero_side_desc")
        model_state = QLabel(
            "●  权重文件已就绪" if MODEL_PATH.is_file() else "●  未找到模型权重"
        )
        model_state.setObjectName("hero_ready" if MODEL_PATH.is_file() else "hero_missing")
        model_layout.addWidget(model_heading)
        model_layout.addWidget(model_name)
        model_layout.addWidget(model_detail)
        model_layout.addStretch()
        model_layout.addWidget(model_state)
        model_box.setMinimumWidth(190)
        hero_layout.addWidget(model_box, 0)
        layout.addWidget(hero)

        # 关键指标：历史任务数量读取真实 CSV，其余为当前项目固定信息。
        try:
            initial_records = self.history_manager.get_records()
            initial_task_count = len(initial_records)
        except Exception:
            initial_task_count = 0

        metric_grid = QGridLayout()
        metric_grid.setHorizontalSpacing(12)
        metric_grid.setVerticalSpacing(10)
        metric_cards = [
            self.create_dashboard_metric(
                "累计检测任务", str(initial_task_count), "来自本地历史记录", "cyan"
            ),
            self.create_dashboard_metric(
                "检测类别", "02", "Fire  /  Smoke", "blue"
            ),
        ]
        self.dashboard_task_value_label = metric_cards[0].findChild(QLabel, "metric_value")
        for col, card in enumerate(metric_cards):
            metric_grid.addWidget(card, 0, col)
        metric_grid.setColumnStretch(0, 1)
        metric_grid.setColumnStretch(1, 1)
        layout.addLayout(metric_grid)

        # 下方分为快速入口和最近任务，保持首页重点清晰。
        lower_row = QHBoxLayout()
        lower_row.setSpacing(12)

        quick_panel = QFrame()
        quick_panel.setObjectName("dashboard_panel")
        quick_layout = QVBoxLayout(quick_panel)
        quick_layout.setContentsMargins(16, 15, 16, 15)
        quick_layout.setSpacing(11)
        quick_header = QHBoxLayout()
        quick_title = QLabel("快速开始")
        quick_title.setObjectName("section_title")
        quick_hint = QLabel("选择一种检测方式")
        quick_hint.setObjectName("section_hint")
        quick_header.addWidget(quick_title)
        quick_header.addStretch()
        quick_header.addWidget(quick_hint)
        quick_layout.addLayout(quick_header)

        quick_grid = QGridLayout()
        quick_grid.setHorizontalSpacing(9)
        quick_grid.setVerticalSpacing(9)
        quick_features = [
            ("▧", "图片检测", "单张图片识别", 1, "IMAGE"),
            ("▶", "视频检测", "视频逐帧分析", 2, "VIDEO"),
            ("◎", "摄像头检测", "实时画面识别", 3, "LIVE"),
            ("⚑", "智能预警", "查看预警状态", 4, "ALERT"),
        ]
        for i, feature in enumerate(quick_features):
            feature_card = self.create_dashboard_feature(*feature)
            feature_card.setMinimumHeight(92)
            quick_grid.addWidget(feature_card, i // 2, i % 2)
        quick_layout.addLayout(quick_grid)
        lower_row.addWidget(quick_panel, 3)

        recent_panel = QFrame()
        recent_panel.setObjectName("dashboard_panel")
        recent_layout = QVBoxLayout(recent_panel)
        recent_layout.setContentsMargins(16, 15, 16, 15)
        recent_layout.setSpacing(9)

        recent_header = QHBoxLayout()
        recent_title = QLabel("最近检测")
        recent_title.setObjectName("section_title")
        view_all_button = QPushButton("查看全部  →")
        view_all_button.setObjectName("text_button")
        view_all_button.clicked.connect(lambda: self.switch_page(5))
        recent_header.addWidget(recent_title)
        recent_header.addStretch()
        recent_header.addWidget(view_all_button)
        recent_layout.addLayout(recent_header)

        self.dashboard_recent_list = QListWidget()
        self.dashboard_recent_list.setObjectName("dashboard_recent_list")
        self.dashboard_recent_list.setSpacing(3)
        recent_layout.addWidget(self.dashboard_recent_list, 1)

        recent_note = QLabel("记录来自 records/history.csv")
        recent_note.setObjectName("section_hint")
        recent_layout.addWidget(recent_note)
        lower_row.addWidget(recent_panel, 2)

        layout.addLayout(lower_row, 1)

        self.refresh_dashboard_data()
        return page

    def refresh_dashboard_data(self):
        """刷新首页历史任务数和最近检测列表。"""
        if not hasattr(self, "dashboard_recent_list"):
            return
        try:
            all_records = self.history_manager.get_records()
            recent_records = all_records[:5]
            if hasattr(self, "dashboard_task_value_label"):
                self.dashboard_task_value_label.setText(str(len(all_records)))

            self.dashboard_recent_list.clear()
            if not recent_records:
                self.dashboard_recent_list.addItem("暂无检测记录。完成一次检测后，这里会显示最近任务。")
                return

            for record in recent_records:
                timestamp = record.get("timestamp", "")
                task_type = record.get("task_type", "检测任务")
                fire_count = record.get("fire_count", "0")
                smoke_count = record.get("smoke_count", "0")
                line = (
                    f"{timestamp}  ·  {task_type}\n"
                    f"火焰 {fire_count}  /  烟雾 {smoke_count}"
                )
                self.dashboard_recent_list.addItem(line)
        except Exception as exc:
            self.dashboard_recent_list.clear()
            self.dashboard_recent_list.addItem(f"读取历史记录失败：{exc}")

    def create_page(self, index, name):
        if index == 0:
            return self.create_dashboard_page()
        if index == 1:
            return self.create_image_page()
        if index == 2:
            return self.create_video_page()
        if index == 3:
            return self.create_camera_page()
        if index == 4:
            return self.create_alert_page()
        if index == 5:
            return self.create_history_page()
        if index == 6:
            return self.create_model_lab_page()
        if index == 7:
            return self.create_settings_page()

        page = QWidget()
        return page

    # -------------------- 图片检测页面 --------------------
    def create_image_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(15)

        description = QLabel(
            "导入本地图片，使用 YOLO11 模型自动识别火焰与烟雾。"
        )
        description.setObjectName("intro")
        layout.addWidget(description)

        control_bar = QHBoxLayout()

        self.select_button = QPushButton("选择图片")
        self.select_button.setObjectName("action_button")
        self.select_button.clicked.connect(self.select_image)

        self.detect_button = QPushButton("开始检测")
        self.detect_button.setObjectName("primary_button")
        self.detect_button.clicked.connect(self.detect_image)

        self.save_button = QPushButton("保存结果")
        self.save_button.setObjectName("action_button")
        self.save_button.clicked.connect(self.save_result)
        self.save_button.setEnabled(False)

        control_bar.addWidget(self.select_button)
        control_bar.addWidget(self.detect_button)
        control_bar.addWidget(self.save_button)
        control_bar.addSpacing(15)

        confidence_label = QLabel("置信度阈值：")
        confidence_label.setObjectName("card_title")
        control_bar.addWidget(confidence_label)

        self.confidence_spin = QDoubleSpinBox()
        self.confidence_spin.setRange(0.01, 0.99)
        self.confidence_spin.setSingleStep(0.05)
        self.confidence_spin.setValue(float(self.config_manager.get("confidence", 0.25)))
        self.confidence_spin.setDecimals(2)
        self.confidence_spin.setFixedWidth(85)
        control_bar.addWidget(self.confidence_spin)
        control_bar.addStretch()
        layout.addLayout(control_bar)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(15)

        preview_frame = QFrame()
        preview_frame.setObjectName("work_area")

        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(12, 12, 12, 12)

        preview_title = QLabel("检测图像")
        preview_title.setObjectName("section_title")
        preview_layout.addWidget(preview_title)

        self.image_preview = QLabel("请先选择一张待检测图片")
        self.image_preview.setObjectName("image_preview")
        self.image_preview.setAlignment(Qt.AlignCenter)
        self.image_preview.setMinimumSize(450, 400)
        self.image_preview.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        preview_layout.addWidget(self.image_preview, 1)
        content_layout.addWidget(preview_frame, 4)

        info_frame = QFrame()
        info_frame.setObjectName("info_card")
        info_frame.setMinimumWidth(185)
        info_frame.setMaximumWidth(230)

        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(16, 18, 16, 18)
        info_layout.setSpacing(14)

        info_title = QLabel("检测统计")
        info_title.setObjectName("section_title")
        info_layout.addWidget(info_title)

        self.file_label = QLabel("尚未选择图片")
        self.file_label.setObjectName("card_desc")
        self.file_label.setWordWrap(True)
        info_layout.addWidget(self.file_label)
        info_layout.addWidget(self.create_separator())

        self.fire_count_label = self.create_stat_label("火焰数量", "0")
        self.smoke_count_label = self.create_stat_label("烟雾数量", "0")
        self.total_count_label = self.create_stat_label("目标总数", "0")
        self.avg_conf_label = self.create_stat_label("平均置信度", "--")

        info_layout.addWidget(self.fire_count_label)
        info_layout.addWidget(self.smoke_count_label)
        info_layout.addWidget(self.total_count_label)
        info_layout.addWidget(self.avg_conf_label)
        info_layout.addStretch()

        self.result_status = QLabel("等待检测")
        self.result_status.setObjectName("status")
        self.result_status.setWordWrap(True)
        info_layout.addWidget(self.result_status)

        content_layout.addWidget(info_frame, 1)
        layout.addLayout(content_layout, 1)
        return page

    # -------------------- 视频检测页面 --------------------
    def create_video_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(16)

        description = QLabel(
            "选择本地视频，使用 YOLO11 模型逐帧检测火焰和烟雾。"
        )
        description.setObjectName("intro")
        description.setWordWrap(True)
        layout.addWidget(description)

        control_bar = QHBoxLayout()

        self.video_select_button = QPushButton("选择视频")
        self.video_select_button.setObjectName("action_button")
        self.video_select_button.clicked.connect(self.select_video)

        self.video_start_button = QPushButton("开始视频检测")
        self.video_start_button.setObjectName("primary_button")
        self.video_start_button.clicked.connect(self.start_video_detection)

        self.video_play_button = QPushButton("回放检测结果")
        self.video_play_button.setObjectName("action_button")
        self.video_play_button.setEnabled(False)
        self.video_play_button.setToolTip("检测完成后播放已保存的检测结果视频")
        self.video_play_button.clicked.connect(self.open_current_video_result)

        control_bar.addWidget(self.video_select_button)
        control_bar.addWidget(self.video_start_button)
        control_bar.addWidget(self.video_play_button)
        control_bar.addSpacing(12)

        video_conf_label = QLabel("置信度阈值：")
        video_conf_label.setObjectName("card_title")
        control_bar.addWidget(video_conf_label)

        self.video_confidence_spin = QDoubleSpinBox()
        self.video_confidence_spin.setRange(0.01, 0.99)
        self.video_confidence_spin.setSingleStep(0.05)
        self.video_confidence_spin.setValue(float(self.config_manager.get("confidence", 0.25)))
        self.video_confidence_spin.setDecimals(2)
        self.video_confidence_spin.setFixedWidth(85)
        control_bar.addWidget(self.video_confidence_spin)
        control_bar.addStretch()
        layout.addLayout(control_bar)

        work_area = QFrame()
        work_area.setObjectName("work_area")
        work_layout = QVBoxLayout(work_area)
        work_layout.setContentsMargins(22, 22, 22, 22)
        work_layout.setSpacing(18)

        title = QLabel("视频检测任务")
        title.setObjectName("section_title")
        work_layout.addWidget(title)

        self.video_file_label = QLabel("当前视频：尚未选择")
        self.video_file_label.setObjectName("card_desc")
        self.video_file_label.setWordWrap(True)
        work_layout.addWidget(self.video_file_label)

        self.video_status_label = QLabel("等待选择视频")
        self.video_status_label.setObjectName("status")
        self.video_status_label.setWordWrap(True)
        work_layout.addWidget(self.video_status_label)

        self.video_progress = QProgressBar()
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress.setFormat("等待开始")
        self.video_progress.setMinimumHeight(22)
        work_layout.addWidget(self.video_progress)

        work_layout.addWidget(self.create_separator())

        self.video_frames_label = self.create_stat_label("处理帧数", "--")
        self.video_fire_label = self.create_stat_label("累计火焰检测框", "--")
        self.video_smoke_label = self.create_stat_label("累计烟雾检测框", "--")
        self.video_output_label = self.create_stat_label("结果文件", "尚未生成")
        self.video_output_label.setWordWrap(True)

        work_layout.addWidget(self.video_frames_label)
        work_layout.addWidget(self.video_fire_label)
        work_layout.addWidget(self.video_smoke_label)
        work_layout.addWidget(self.video_output_label)
        work_layout.addStretch()

        note = QLabel(
            "说明：检测结果视频将自动保存到 D:\\FireGuardAI\\results\\videos。\n"
            "检测数量为视频所有帧中检测框的累计数量，不代表不同目标的去重数量。"
        )
        note.setObjectName("card_desc")
        note.setWordWrap(True)
        work_layout.addWidget(note)

        layout.addWidget(work_area, 1)
        return page

    # -------------------- 摄像头实时检测页面 --------------------
    def create_camera_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(15)

        description = QLabel(
            "调用电脑摄像头，使用 YOLO11 实时识别画面中的火焰与烟雾。"
        )
        description.setObjectName("intro")
        description.setWordWrap(True)
        layout.addWidget(description)

        control_bar = QHBoxLayout()

        self.camera_start_button = QPushButton("开始摄像头检测")
        self.camera_start_button.setObjectName("primary_button")
        self.camera_start_button.clicked.connect(self.start_camera_detection)

        self.camera_stop_button = QPushButton("停止检测")
        self.camera_stop_button.setObjectName("action_button")
        self.camera_stop_button.clicked.connect(self.stop_camera_detection)
        self.camera_stop_button.setEnabled(False)

        self.camera_record_button = QPushButton("开始录像")
        self.camera_record_button.setObjectName("action_button")
        self.camera_record_button.clicked.connect(self.start_camera_recording)
        self.camera_record_button.setEnabled(False)

        self.camera_stop_record_button = QPushButton("停止录像")
        self.camera_stop_record_button.setObjectName("action_button")
        self.camera_stop_record_button.clicked.connect(self.stop_camera_recording)
        self.camera_stop_record_button.setEnabled(False)

        self.camera_replay_button = QPushButton("回放最近录像")
        self.camera_replay_button.setObjectName("action_button")
        self.camera_replay_button.clicked.connect(self.play_last_camera_recording)
        self.camera_replay_button.setEnabled(False)

        control_bar.addWidget(self.camera_start_button)
        control_bar.addWidget(self.camera_stop_button)
        control_bar.addWidget(self.camera_record_button)
        control_bar.addWidget(self.camera_stop_record_button)
        control_bar.addWidget(self.camera_replay_button)
        control_bar.addSpacing(8)

        confidence_label = QLabel("置信度阈值：")
        confidence_label.setObjectName("card_title")
        control_bar.addWidget(confidence_label)

        self.camera_confidence_spin = QDoubleSpinBox()
        self.camera_confidence_spin.setRange(0.01, 0.99)
        self.camera_confidence_spin.setSingleStep(0.05)
        self.camera_confidence_spin.setValue(float(self.config_manager.get("confidence", 0.25)))
        self.camera_confidence_spin.setDecimals(2)
        self.camera_confidence_spin.setFixedWidth(85)
        control_bar.addWidget(self.camera_confidence_spin)
        control_bar.addStretch()
        layout.addLayout(control_bar)

        content_layout = QHBoxLayout()
        content_layout.setSpacing(15)

        preview_frame = QFrame()
        preview_frame.setObjectName("work_area")
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(12, 12, 12, 12)
        preview_layout.setSpacing(10)

        preview_title = QLabel("实时检测画面")
        preview_title.setObjectName("section_title")
        preview_layout.addWidget(preview_title)

        self.camera_preview = QLabel("点击“开始摄像头检测”启动摄像头")
        self.camera_preview.setObjectName("image_preview")
        self.camera_preview.setAlignment(Qt.AlignCenter)
        self.camera_preview.setMinimumSize(450, 360)
        self.camera_preview.setSizePolicy(
            QSizePolicy.Expanding, QSizePolicy.Expanding
        )
        preview_layout.addWidget(self.camera_preview, 1)
        content_layout.addWidget(preview_frame, 4)

        info_frame = QFrame()
        info_frame.setObjectName("info_card")
        info_frame.setMinimumWidth(185)
        info_frame.setMaximumWidth(230)
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(16, 18, 16, 18)
        info_layout.setSpacing(14)

        info_title = QLabel("实时检测信息")
        info_title.setObjectName("section_title")
        info_layout.addWidget(info_title)

        self.camera_status_label = QLabel("摄像头尚未启动")
        self.camera_status_label.setObjectName("status")
        self.camera_status_label.setWordWrap(True)
        info_layout.addWidget(self.camera_status_label)
        self.camera_record_status_label = QLabel("录像状态：未录像")
        self.camera_record_status_label.setObjectName("card_desc")
        self.camera_record_status_label.setWordWrap(True)
        info_layout.addWidget(self.camera_record_status_label)
        self.camera_alert_label = QLabel("实时预警：尚未启动")
        self.camera_alert_label.setObjectName("alert_status")
        self.camera_alert_label.setWordWrap(True)
        info_layout.addWidget(self.camera_alert_label)
        info_layout.addWidget(self.create_separator())

        self.camera_fire_label = self.create_stat_label("当前帧火焰", "0")
        self.camera_smoke_label = self.create_stat_label("当前帧烟雾", "0")
        self.camera_total_label = self.create_stat_label("当前帧目标总数", "0")
        self.camera_fps_label = self.create_stat_label("实时 FPS", "0.0")

        info_layout.addWidget(self.camera_fire_label)
        info_layout.addWidget(self.camera_smoke_label)
        info_layout.addWidget(self.camera_total_label)
        info_layout.addWidget(self.camera_fps_label)
        info_layout.addStretch()

        content_layout.addWidget(info_frame, 1)
        layout.addLayout(content_layout, 1)

        note = QLabel(
            "说明：点击“开始录像”可保存带 YOLO11 检测框的 MP4 画面；"
            "停止录像后可立即回放，也可在历史记录页面再次打开。停止摄像头检测时，"
            "正在进行的录像会自动结束并保存。"
        )
        note.setObjectName("card_desc")
        note.setWordWrap(True)
        layout.addWidget(note)
        return page

    # -------------------- 智能预警页面 --------------------
    def create_history_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(14)

        description = QLabel(
            "集中查看图片、视频和摄像头检测任务。记录保存在 records\\history.csv。"
        )
        description.setObjectName("intro")
        description.setWordWrap(True)
        layout.addWidget(description)

        control_bar = QHBoxLayout()
        self.history_count_label = QLabel("当前共 0 条记录")
        self.history_count_label.setObjectName("card_title")

        refresh_button = QPushButton("刷新记录")
        refresh_button.setObjectName("action_button")
        refresh_button.clicked.connect(self.refresh_history_table)

        clear_button = QPushButton("清空记录")
        clear_button.setObjectName("action_button")
        clear_button.clicked.connect(self.clear_history_records)

        control_bar.addWidget(self.history_count_label)
        control_bar.addStretch()
        control_bar.addWidget(refresh_button)
        control_bar.addWidget(clear_button)
        layout.addLayout(control_bar)

        table_frame = QFrame()
        table_frame.setObjectName("work_area")
        table_layout = QVBoxLayout(table_frame)
        table_layout.setContentsMargins(10, 10, 10, 10)

        self.history_table = QTableWidget(0, 10)
        self.history_table.setHorizontalHeaderLabels([
            "检测时间", "检测类型", "文件来源", "火焰数量", "烟雾数量",
            "目标总数", "平均置信度", "结果路径", "状态", "回放"
        ])
        self.history_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.history_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.history_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.history_table.setAlternatingRowColors(True)
        self.history_table.setWordWrap(False)
        self.history_table.verticalHeader().setVisible(False)
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.Stretch)
        header.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(6, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(7, QHeaderView.Stretch)
        header.setSectionResizeMode(8, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(9, QHeaderView.ResizeToContents)
        self.history_table.setColumnWidth(9, 82)
        table_layout.addWidget(self.history_table)
        layout.addWidget(table_frame, 1)

        self.history_path_label = QLabel(
            f"记录文件：{self.history_manager.csv_path}"
        )
        self.history_path_label.setObjectName("card_desc")
        self.history_path_label.setWordWrap(True)
        layout.addWidget(self.history_path_label)

        self.refresh_history_table()
        return page

    def refresh_history_table(self):
        """从 CSV 重新读取历史记录并刷新表格。"""
        if not hasattr(self, "history_table"):
            return
        try:
            records = self.history_manager.get_records(limit=1000)
            self.history_table.setRowCount(len(records))
            for row, record in enumerate(records):
                confidence = record.get("avg_confidence", "")
                if confidence:
                    try:
                        confidence = f"{float(confidence) * 100:.2f}%"
                    except (TypeError, ValueError):
                        confidence = str(confidence)
                else:
                    confidence = "--"

                values = [
                    record.get("timestamp", ""),
                    record.get("task_type", ""),
                    record.get("source", ""),
                    record.get("fire_count", "0"),
                    record.get("smoke_count", "0"),
                    record.get("total_count", "0"),
                    confidence,
                    record.get("result_path", ""),
                    record.get("status", ""),
                ]
                for column, value in enumerate(values):
                    item = QTableWidgetItem(str(value))
                    item.setToolTip(str(value))
                    self.history_table.setItem(row, column, item)

                # 只要历史记录关联了存在的视频文件，就提供统一回放入口。
                result_path = str(record.get("result_path", "") or "")
                task_type = str(record.get("task_type", ""))
                is_video_file = Path(result_path).suffix.lower() in {
                    ".mp4", ".avi", ".mov", ".mkv", ".m4v"
                } if result_path else False
                if is_video_file and Path(result_path).is_file():
                    replay_button = QPushButton("回放")
                    replay_button.setObjectName("action_button")
                    replay_button.setMinimumHeight(25)
                    replay_button.clicked.connect(
                        lambda checked=False, path=result_path: self.open_video_playback(path)
                    )
                    self.history_table.setCellWidget(row, 9, replay_button)
                else:
                    action_text = "无视频" if not result_path else "文件缺失/不可回放"
                    action_item = QTableWidgetItem(action_text)
                    action_item.setTextAlignment(Qt.AlignCenter)
                    self.history_table.setItem(row, 9, action_item)

            if hasattr(self, "history_count_label"):
                self.history_count_label.setText(f"当前共 {len(records)} 条记录（最多显示最近 1000 条）")
        except Exception as exc:
            QMessageBox.warning(self, "历史记录读取失败", str(exc))

    def add_history_record(
        self, task_type, source, fire_count=0, smoke_count=0,
        avg_confidence=None, result_path="", status="完成"
    ):
        """保存一次检测任务；历史记录写入失败不影响检测结果。"""
        try:
            self.history_manager.add_record(
                task_type=task_type,
                source=source,
                fire_count=fire_count,
                smoke_count=smoke_count,
                avg_confidence=avg_confidence,
                result_path=result_path,
                status=status,
            )
            self.refresh_history_table()
        except Exception as exc:
            print(f"历史记录写入失败：{type(exc).__name__}: {exc}")

    def clear_history_records(self):
        answer = QMessageBox.question(
            self,
            "确认清空",
            "确定要清空全部检测历史记录吗？此操作无法撤销。",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            self.history_manager.clear_records()
            self.refresh_history_table()
            QMessageBox.information(self, "完成", "历史记录已清空。")
        except Exception as exc:
            QMessageBox.critical(self, "清空失败", str(exc))

    def create_alert_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(16)

        description = QLabel(
            "智能预警与摄像头实时检测联动。系统按类别独立判断，连续 3 帧检测到目标后触发预警，连续 3 帧未检出后解除预警状态。"
        )
        description.setObjectName("intro")
        description.setWordWrap(True)
        layout.addWidget(description)

        state_frame = QFrame()
        state_frame.setObjectName("work_area")
        state_layout = QVBoxLayout(state_frame)
        state_layout.setContentsMargins(20, 18, 20, 18)
        state_layout.setSpacing(14)

        state_title = QLabel("当前预警状态")
        state_title.setObjectName("section_title")
        state_layout.addWidget(state_title)

        self.alert_fire_state_label = QLabel("火焰预警：未触发")
        self.alert_fire_state_label.setObjectName("alert_status")
        self.alert_smoke_state_label = QLabel("烟雾预警：未触发")
        self.alert_smoke_state_label.setObjectName("alert_status")
        state_layout.addWidget(self.alert_fire_state_label)
        state_layout.addWidget(self.alert_smoke_state_label)

        self.alert_hint_label = QLabel(
            "请先进入“摄像头检测”页面并启动检测，智能预警才会开始工作。"
        )
        self.alert_hint_label.setObjectName("card_desc")
        self.alert_hint_label.setWordWrap(True)
        state_layout.addWidget(self.alert_hint_label)
        layout.addWidget(state_frame)

        log_frame = QFrame()
        log_frame.setObjectName("work_area")
        log_layout = QVBoxLayout(log_frame)
        log_layout.setContentsMargins(20, 18, 20, 18)
        log_layout.setSpacing(12)

        log_title = QLabel("预警事件记录")
        log_title.setObjectName("section_title")
        log_layout.addWidget(log_title)

        self.alert_log_list = QListWidget()
        self.alert_log_list.setObjectName("alert_log_list")
        self.load_alert_history()
        log_layout.addWidget(self.alert_log_list, 1)

        self.alert_log_path_label = QLabel(
            f"预警记录文件：{ALERT_LOG_PATH}"
        )
        self.alert_log_path_label.setObjectName("card_desc")
        self.alert_log_path_label.setWordWrap(True)
        log_layout.addWidget(self.alert_log_path_label)

        layout.addWidget(log_frame, 1)
        return page

    def load_alert_history(self):
        """启动界面时加载最近的历史预警记录。"""
        self.alert_log_list.clear()
        if ALERT_LOG_PATH.is_file():
            try:
                with ALERT_LOG_PATH.open("r", newline="", encoding="utf-8-sig") as file:
                    rows = list(csv.DictReader(file))
                for row in rows[-200:][::-1]:
                    self.alert_log_list.addItem(
                        "{} | {}预警 | {}（目标数量：{}，最高置信度：{}）".format(
                            row.get("时间", ""),
                            row.get("类别", "目标"),
                            row.get("预警信息", ""),
                            row.get("目标数量", "--"),
                            row.get("最高置信度", "--"),
                        )
                    )
            except (OSError, csv.Error):
                self.alert_log_list.addItem("历史预警记录读取失败，请检查 records\alerts.csv。")
        if self.alert_log_list.count() == 0:
            self.alert_log_list.addItem("暂无预警记录。启动摄像头检测后，触发的事件将显示在这里。")

    # -------------------- 模型实验室页面 --------------------
    def create_model_lab_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(16)

        description = QLabel(
            "查看当前部署模型的文件状态、类别信息及训练验证指标。"
        )
        description.setObjectName("intro")
        description.setWordWrap(True)
        layout.addWidget(description)

        # 当前模型信息
        model_frame = QFrame()
        model_frame.setObjectName("work_area")
        model_layout = QVBoxLayout(model_frame)
        model_layout.setContentsMargins(20, 18, 20, 18)
        model_layout.setSpacing(12)

        model_header = QHBoxLayout()
        model_title = QLabel("当前部署模型")
        model_title.setObjectName("section_title")
        model_header.addWidget(model_title)
        model_header.addStretch()

        refresh_button = QPushButton("刷新模型信息")
        refresh_button.setObjectName("action_button")
        refresh_button.clicked.connect(self.refresh_model_info)
        model_header.addWidget(refresh_button)
        model_layout.addLayout(model_header)

        self.model_file_status_label = QLabel("正在检查模型文件...")
        self.model_file_status_label.setObjectName("status")
        self.model_file_status_label.setWordWrap(True)
        model_layout.addWidget(self.model_file_status_label)

        self.model_path_label = QLabel(f"权重路径：{MODEL_PATH}")
        self.model_path_label.setObjectName("card_desc")
        self.model_path_label.setWordWrap(True)
        model_layout.addWidget(self.model_path_label)

        self.model_size_label = QLabel("文件大小：--")
        self.model_size_label.setObjectName("card_desc")
        model_layout.addWidget(self.model_size_label)

        self.model_modified_label = QLabel("文件修改时间：--")
        self.model_modified_label.setObjectName("card_desc")
        model_layout.addWidget(self.model_modified_label)

        model_layout.addWidget(self.create_separator())

        details = QGridLayout()
        details.setHorizontalSpacing(30)
        details.setVerticalSpacing(12)
        details_info = [
            ("模型结构", "YOLO11n"),
            ("检测类别", "Fire / Smoke"),
            ("类别数量", "2 类"),
            ("输入尺寸", "训练配置 640 × 640"),
        ]
        for row, (label_text, value_text) in enumerate(details_info):
            label = QLabel(label_text)
            label.setObjectName("card_title")
            value = QLabel(value_text)
            value.setObjectName("stat_label")
            details.addWidget(label, row // 2, (row % 2) * 2)
            details.addWidget(value, row // 2, (row % 2) * 2 + 1)
        model_layout.addLayout(details)
        layout.addWidget(model_frame)

        # train-5 验证指标：来自此前训练输出，不在本页面重新计算。
        metrics_title = QLabel("训练验证指标（train-5）")
        metrics_title.setObjectName("section_title")
        layout.addWidget(metrics_title)

        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(14)
        metric_cards = [
            ("Precision", "67.92%", "精确率"),
            ("Recall", "52.21%", "召回率"),
            ("mAP50", "57.36%", "IoU=0.50"),
            ("mAP50-95", "33.37%", "IoU=0.50:0.95"),
        ]
        for index, (metric_name, metric_value, metric_desc) in enumerate(metric_cards):
            metrics_grid.addWidget(
                self.create_card(metric_name, metric_value, metric_desc),
                index // 2, index % 2
            )
        layout.addLayout(metrics_grid)

        note = QLabel(
            "数据说明：以上指标为此前 train-5 训练运行记录中的验证结果，\n"
            "并非当前摄像头或每次检测任务的实时准确率。置信度阈值只影响检测框筛选，\n"
            "不会直接改变模型训练得到的 Precision、Recall 或 mAP。"
        )
        note.setObjectName("card_desc")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch()

        self.refresh_model_info()
        return page

    def refresh_model_info(self):
        """检查部署权重文件是否存在，并更新文件大小和修改时间。"""
        if not hasattr(self, "model_file_status_label"):
            return

        if not MODEL_PATH.is_file():
            self.model_file_status_label.setText("模型文件状态：未找到，请检查权重文件路径。")
            self.model_file_status_label.setStyleSheet("color: #F87171;")
            self.model_size_label.setText("文件大小：--")
            self.model_modified_label.setText("文件修改时间：--")
            return

        try:
            stat = MODEL_PATH.stat()
            size_mb = stat.st_size / (1024 * 1024)
            modified_time = datetime.fromtimestamp(stat.st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            self.model_file_status_label.setText("模型文件状态：已找到，可供检测模块加载。")
            self.model_file_status_label.setStyleSheet("color: #34D399;")
            self.model_size_label.setText(f"文件大小：{size_mb:.2f} MB")
            self.model_modified_label.setText(f"文件修改时间：{modified_time}")
        except OSError as exc:
            self.model_file_status_label.setText(f"读取模型文件信息失败：{exc}")
            self.model_file_status_label.setStyleSheet("color: #F87171;")

    # -------------------- 系统设置页面 --------------------
    def create_settings_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(5, 8, 5, 5)
        layout.setSpacing(16)

        description = QLabel(
            "统一设置检测阈值、摄像头设备和连续帧预警规则。保存后对下一次检测任务生效。"
        )
        description.setObjectName("intro")
        description.setWordWrap(True)
        layout.addWidget(description)

        settings_frame = QFrame()
        settings_frame.setObjectName("work_area")
        form_layout = QGridLayout(settings_frame)
        form_layout.setContentsMargins(22, 20, 22, 20)
        form_layout.setHorizontalSpacing(22)
        form_layout.setVerticalSpacing(16)

        title = QLabel("检测参数")
        title.setObjectName("section_title")
        form_layout.addWidget(title, 0, 0, 1, 2)

        self.settings_confidence_spin = QDoubleSpinBox()
        self.settings_confidence_spin.setRange(0.01, 0.99)
        self.settings_confidence_spin.setSingleStep(0.05)
        self.settings_confidence_spin.setDecimals(2)
        self.settings_confidence_spin.setValue(float(self.config_manager.get("confidence", 0.25)))
        self.settings_confidence_spin.setFixedWidth(120)

        self.settings_iou_spin = QDoubleSpinBox()
        self.settings_iou_spin.setRange(0.10, 0.95)
        self.settings_iou_spin.setSingleStep(0.05)
        self.settings_iou_spin.setDecimals(2)
        self.settings_iou_spin.setValue(float(self.config_manager.get("iou", 0.70)))
        self.settings_iou_spin.setFixedWidth(120)

        self.settings_camera_spin = QSpinBox()
        self.settings_camera_spin.setRange(0, 20)
        self.settings_camera_spin.setValue(int(self.config_manager.get("camera_id", 0)))
        self.settings_camera_spin.setFixedWidth(120)

        self.settings_trigger_spin = QSpinBox()
        self.settings_trigger_spin.setRange(1, 60)
        self.settings_trigger_spin.setValue(int(self.config_manager.get("alert_consecutive_frames", 3)))
        self.settings_trigger_spin.setFixedWidth(120)

        self.settings_clear_spin = QSpinBox()
        self.settings_clear_spin.setRange(1, 60)
        self.settings_clear_spin.setValue(int(self.config_manager.get("alert_clear_frames", 3)))
        self.settings_clear_spin.setFixedWidth(120)

        rows = [
            ("置信度阈值", self.settings_confidence_spin, "低阈值更容易检出，但可能增加误检。"),
            ("NMS IoU 阈值", self.settings_iou_spin, "用于控制重叠检测框的筛选，默认 0.70。"),
            ("摄像头编号", self.settings_camera_spin, "默认 0；如有多个摄像头，可尝试 1、2 等编号。"),
            ("连续触发帧数", self.settings_trigger_spin, "同一类别连续检出达到该帧数后触发预警。"),
            ("连续解除帧数", self.settings_clear_spin, "预警期间连续未检出达到该帧数后解除预警。"),
        ]
        for row_index, (label_text, control, help_text) in enumerate(rows, start=1):
            label = QLabel(label_text)
            label.setObjectName("card_title")
            help_label = QLabel(help_text)
            help_label.setObjectName("card_desc")
            help_label.setWordWrap(True)
            form_layout.addWidget(label, row_index, 0)
            form_layout.addWidget(control, row_index, 1, Qt.AlignLeft)
            form_layout.addWidget(help_label, row_index, 2)

        layout.addWidget(settings_frame)

        button_row = QHBoxLayout()
        self.settings_save_button = QPushButton("保存设置")
        self.settings_save_button.setObjectName("primary_button")
        self.settings_save_button.clicked.connect(self.save_system_settings)

        self.settings_reset_button = QPushButton("恢复默认")
        self.settings_reset_button.setObjectName("action_button")
        self.settings_reset_button.clicked.connect(self.reset_system_settings)

        button_row.addWidget(self.settings_save_button)
        button_row.addWidget(self.settings_reset_button)
        button_row.addStretch()
        layout.addLayout(button_row)

        self.settings_status_label = QLabel(
            f"配置文件：{self.config_manager.config_file}"
        )
        self.settings_status_label.setObjectName("card_desc")
        self.settings_status_label.setWordWrap(True)
        layout.addWidget(self.settings_status_label)
        layout.addStretch()
        return page

    def _refresh_detection_thresholds(self):
        """将已保存的统一置信度阈值同步到图片、视频和摄像头页面。"""
        confidence = float(self.config_manager.get("confidence", 0.25))
        for widget_name in (
            "confidence_spin", "video_confidence_spin", "camera_confidence_spin"
        ):
            widget = getattr(self, widget_name, None)
            if widget is not None:
                widget.setValue(confidence)

    def save_system_settings(self):
        try:
            values = {
                "confidence": self.settings_confidence_spin.value(),
                "iou": self.settings_iou_spin.value(),
                "camera_id": self.settings_camera_spin.value(),
                "alert_consecutive_frames": self.settings_trigger_spin.value(),
                "alert_clear_frames": self.settings_clear_spin.value(),
            }
            self.config_manager.update(values)
            self._refresh_detection_thresholds()
            self.settings_status_label.setText(
                "设置保存成功。新的阈值、摄像头编号和预警帧数将在下一次检测任务中生效。"
            )
            QMessageBox.information(self, "保存成功", "系统设置已保存。")
        except Exception as exc:
            QMessageBox.critical(self, "保存失败", str(exc))
            self.settings_status_label.setText(f"保存失败：{exc}")

    def reset_system_settings(self):
        try:
            self.config_manager.reset()
            self.settings_confidence_spin.setValue(float(self.config_manager.get("confidence", 0.25)))
            self.settings_iou_spin.setValue(float(self.config_manager.get("iou", 0.70)))
            self.settings_camera_spin.setValue(int(self.config_manager.get("camera_id", 0)))
            self.settings_trigger_spin.setValue(int(self.config_manager.get("alert_consecutive_frames", 3)))
            self.settings_clear_spin.setValue(int(self.config_manager.get("alert_clear_frames", 3)))
            self._refresh_detection_thresholds()
            self.settings_status_label.setText("已恢复默认设置并保存。")
            QMessageBox.information(self, "恢复成功", "系统设置已恢复默认值。")
        except Exception as exc:
            QMessageBox.critical(self, "恢复失败", str(exc))
            self.settings_status_label.setText(f"恢复失败：{exc}")

    def create_separator(self):
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet("color: #2B3D55;")
        return line

    def create_stat_label(self, title, value):
        label = QLabel(f"{title}：{value}")
        label.setObjectName("stat_label")
        label.setWordWrap(True)
        return label

    # -------------------- 图片检测功能 --------------------
    def select_image(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择检测图片",
            "",
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.webp)"
        )

        if not file_path:
            return

        pixmap = QPixmap(file_path)
        if pixmap.isNull():
            QMessageBox.warning(self, "错误", "无法读取该图片。")
            return

        self.current_image_path = file_path
        self.current_pixmap = pixmap
        self.detected_image = None
        self.display_image(pixmap)
        self.file_label.setText("当前图片：\n" + Path(file_path).name)
        self.save_button.setEnabled(False)
        self.reset_statistics()
        self.result_status.setText("图片已载入，等待检测")

    def display_image(self, pixmap):
        if pixmap.isNull():
            return

        self.image_preview.setPixmap(
            pixmap.scaled(
                self.image_preview.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def detect_image(self):
        if not self.current_image_path:
            QMessageBox.information(self, "提示", "请先选择一张图片。")
            return

        try:
            self.detect_button.setEnabled(False)
            self.result_status.setText("正在加载模型并检测...")
            QApplication.processEvents()

            if self.model is None:
                if not MODEL_PATH.exists():
                    raise FileNotFoundError(f"找不到模型文件：{MODEL_PATH}")

                from ultralytics import YOLO
                self.model = YOLO(str(MODEL_PATH))

            confidence = self.confidence_spin.value()
            results = self.model.predict(
                source=self.current_image_path,
                conf=confidence,
                iou=float(self.config_manager.get("iou", 0.70)),
                verbose=False
            )
            result = results[0]
            plotted_image = result.plot()

            RESULT_DIR.mkdir(parents=True, exist_ok=True)
            output_name = (
                datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                + "_result.jpg"
            )
            output_path = RESULT_DIR / output_name

            if not cv2.imwrite(str(output_path), plotted_image):
                raise RuntimeError("检测图片保存失败。")

            self.detected_image = str(output_path)
            rgb_image = cv2.cvtColor(plotted_image, cv2.COLOR_BGR2RGB)
            height, width, channels = rgb_image.shape
            bytes_per_line = channels * width

            qimage = QImage(
                rgb_image.data,
                width,
                height,
                bytes_per_line,
                QImage.Format_RGB888
            ).copy()

            self.current_pixmap = QPixmap.fromImage(qimage)
            self.display_image(self.current_pixmap)

            fire_count = 0
            smoke_count = 0
            confidence_values = []

            if result.boxes is not None and len(result.boxes) > 0:
                classes = result.boxes.cls.cpu().tolist()
                scores = result.boxes.conf.cpu().tolist()

                for cls, score in zip(classes, scores):
                    class_id = int(cls)
                    confidence_values.append(float(score))
                    class_name = str(result.names[class_id]).lower()

                    if class_name == "fire":
                        fire_count += 1
                    elif class_name == "smoke":
                        smoke_count += 1

            total_count = fire_count + smoke_count
            if confidence_values:
                avg_confidence = sum(confidence_values) / len(confidence_values)
                avg_text = f"{avg_confidence * 100:.2f}%"
            else:
                avg_text = "--"

            self.fire_count_label.setText(f"火焰数量：{fire_count}")
            self.smoke_count_label.setText(f"烟雾数量：{smoke_count}")
            self.total_count_label.setText(f"目标总数：{total_count}")
            self.avg_conf_label.setText(f"平均置信度：{avg_text}")
            self.add_history_record(
                task_type="图片",
                source=self.current_image_path,
                fire_count=fire_count,
                smoke_count=smoke_count,
                avg_confidence=(
                    sum(confidence_values) / len(confidence_values)
                    if confidence_values else None
                ),
                result_path=self.detected_image,
                status="完成",
            )
            self.result_status.setText("检测完成\n结果已保存")
            self.save_button.setEnabled(True)

        except Exception as exc:
            QMessageBox.critical(self, "检测失败", str(exc))
            self.result_status.setText("检测失败")
        finally:
            self.detect_button.setEnabled(True)

    def save_result(self):
        if not self.detected_image:
            QMessageBox.information(self, "提示", "当前没有可保存的检测结果。")
            return

        QMessageBox.information(
            self,
            "保存成功",
            f"检测结果已保存到：\n{self.detected_image}"
        )

    def reset_statistics(self):
        self.fire_count_label.setText("火焰数量：0")
        self.smoke_count_label.setText("烟雾数量：0")
        self.total_count_label.setText("目标总数：0")
        self.avg_conf_label.setText("平均置信度：--")

    # -------------------- 视频检测功能 --------------------
    def select_video(self):
        if self.video_worker is not None and self.video_worker.isRunning():
            return

        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择待检测视频",
            "",
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv *.m4v)"
        )

        if not file_path:
            return

        self.current_video_path = file_path
        self.video_output_path = None
        self.video_play_button.setEnabled(False)
        self.video_file_label.setText(
            f"当前视频：{Path(file_path).name}\n路径：{file_path}"
        )
        self.video_status_label.setText("视频已选择，等待开始检测")
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress.setFormat("等待开始")
        self.video_frames_label.setText("处理帧数：--")
        self.video_fire_label.setText("累计火焰检测框：--")
        self.video_smoke_label.setText("累计烟雾检测框：--")
        self.video_output_label.setText("结果文件：尚未生成")

    def start_video_detection(self):
        if self.video_worker is not None and self.video_worker.isRunning():
            QMessageBox.information(self, "提示", "视频正在检测，请等待当前任务完成。")
            return

        if not self.current_video_path:
            QMessageBox.information(self, "提示", "请先选择一个视频文件。")
            return

        if not Path(self.current_video_path).is_file():
            QMessageBox.warning(self, "错误", "所选视频文件不存在，请重新选择。")
            return

        if not MODEL_PATH.is_file():
            QMessageBox.critical(self, "模型文件缺失", f"找不到模型文件：\n{MODEL_PATH}")
            return

        VIDEO_RESULT_DIR.mkdir(parents=True, exist_ok=True)
        output_name = (
            Path(self.current_video_path).stem
            + "_detected_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".mp4"
        )
        output_path = VIDEO_RESULT_DIR / output_name
        self.video_output_path = str(output_path)

        self.video_select_button.setEnabled(False)
        self.video_start_button.setEnabled(False)
        self.video_play_button.setEnabled(False)
        self.video_confidence_spin.setEnabled(False)
        self.video_status_label.setText(
            "正在检测视频，请稍候。检测在后台线程中运行，主界面可以正常操作。"
        )
        # 核心检测模块目前只在完成时返回汇总，因此这里使用动态进度条提示任务运行中。
        self.video_progress.setRange(0, 0)
        self.video_progress.setFormat("正在逐帧检测...")
        self.video_frames_label.setText("处理帧数：正在统计")
        self.video_fire_label.setText("累计火焰检测框：正在统计")
        self.video_smoke_label.setText("累计烟雾检测框：正在统计")
        self.video_output_label.setText(f"结果文件：{output_path}")

        self.video_worker = VideoWorker(
            self.current_video_path,
            output_path,
            self.video_confidence_spin.value(),
            iou=float(self.config_manager.get("iou", 0.70))
        )
        self.video_worker.task_succeeded.connect(self.on_video_detection_succeeded)
        self.video_worker.task_failed.connect(self.on_video_detection_failed)
        self.video_worker.finished.connect(self.on_video_worker_finished)
        self.video_worker.start()

    def on_video_detection_succeeded(self, result):
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(100)
        self.video_progress.setFormat("检测完成")

        frames = result.get("total_frames", 0)
        fires = result.get("fire_count", 0)
        smokes = result.get("smoke_count", 0)
        output_path = result.get("output_path", self.video_output_path or "")
        self.video_output_path = output_path

        self.video_frames_label.setText(f"处理帧数：{frames}")
        self.video_fire_label.setText(f"累计火焰检测框：{fires}")
        self.video_smoke_label.setText(f"累计烟雾检测框：{smokes}")
        self.video_output_label.setText(f"结果文件：{output_path}")
        self.video_status_label.setText("视频检测完成，检测结果已经保存。")
        self.video_play_button.setEnabled(Path(output_path).is_file())
        self.add_history_record(
            task_type="视频",
            source=self.current_video_path or "",
            fire_count=fires,
            smoke_count=smokes,
            avg_confidence=None,
            result_path=output_path,
            status="完成",
        )

        QMessageBox.information(
            self,
            "视频检测完成",
            f"视频检测已完成！\n\n处理帧数：{frames}\n"
            f"累计火焰检测框：{fires}\n累计烟雾检测框：{smokes}\n\n"
            f"结果文件：\n{output_path}"
        )

    def on_video_detection_failed(self, error_message):
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress.setFormat("检测失败")
        self.video_play_button.setEnabled(False)
        self.video_status_label.setText("视频检测失败，请检查视频文件、模型和报错信息。")
        QMessageBox.critical(self, "视频检测失败", error_message)

    def on_video_worker_finished(self):
        self.video_select_button.setEnabled(True)
        self.video_start_button.setEnabled(True)
        self.video_confidence_spin.setEnabled(True)
        self.video_worker = None

    def open_current_video_result(self):
        """回放当前视频检测生成的结果文件。"""
        if not self.video_output_path:
            QMessageBox.information(self, "提示", "当前还没有可回放的视频检测结果。")
            return
        self.open_video_playback(self.video_output_path)

    def open_video_playback(self, video_path):
        """打开应用内视频播放器；历史记录和视频检测页面共用此入口。"""
        path = Path(str(video_path))
        if not path.is_file():
            QMessageBox.warning(self, "视频文件不存在", f"找不到回放文件：\n{path}")
            if hasattr(self, "history_table"):
                self.refresh_history_table()
            return

        try:
            dialog = VideoPlaybackDialog(path, self)
            self.playback_dialogs.append(dialog)
            dialog.finished.connect(
                lambda _result, item=dialog: self._remove_playback_dialog(item)
            )
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
        except Exception as exc:
            QMessageBox.critical(
                self, "打开回放失败", f"无法播放该视频：\n{type(exc).__name__}: {exc}"
            )

    def _remove_playback_dialog(self, dialog):
        if dialog in self.playback_dialogs:
            self.playback_dialogs.remove(dialog)

    # -------------------- 摄像头实时检测功能 --------------------
    def start_camera_detection(self):
        if self.camera_worker is not None and self.camera_worker.isRunning():
            return

        if not MODEL_PATH.is_file():
            QMessageBox.critical(self, "模型文件缺失", f"找不到模型文件：\n{MODEL_PATH}")
            return

        self.camera_start_button.setEnabled(False)
        self.camera_stop_button.setEnabled(True)
        self.camera_record_button.setEnabled(False)
        self.camera_stop_record_button.setEnabled(False)
        self.camera_confidence_spin.setEnabled(False)
        self.camera_status_label.setText("正在启动摄像头并加载 YOLO11 模型...")
        self.camera_alert_label.setText("实时预警：等待检测")
        self.on_alert_state_changed(False, False)
        self.alert_hint_label.setText("摄像头启动后，系统将按照连续多帧规则自动判断是否触发预警。")
        self.camera_preview.setText("正在启动摄像头，请稍候...")
        self.camera_fire_label.setText("当前帧火焰：0")
        self.camera_smoke_label.setText("当前帧烟雾：0")
        self.camera_total_label.setText("当前帧目标总数：0")
        self.camera_fps_label.setText("实时 FPS：0.0")

        self.camera_worker = CameraWorker(
            MODEL_PATH,
            camera_index=int(self.config_manager.get("camera_id", 0)),
            confidence=self.camera_confidence_spin.value(),
            iou=float(self.config_manager.get("iou", 0.70)),
            trigger_frames=int(self.config_manager.get("alert_consecutive_frames", 3)),
            clear_frames=int(self.config_manager.get("alert_clear_frames", 3)),
            parent=self
        )
        self.camera_worker.frame_ready.connect(self.on_camera_frame)
        self.camera_worker.stats_ready.connect(self.on_camera_stats)
        self.camera_worker.alert_triggered.connect(self.on_alert_triggered)
        self.camera_worker.alert_state_ready.connect(self.on_alert_state_changed)
        self.camera_worker.camera_failed.connect(self.on_camera_failed)
        self.camera_worker.session_completed.connect(self.on_camera_session_completed)
        self.camera_worker.recording_started.connect(self.on_camera_recording_started)
        self.camera_worker.recording_stopped.connect(self.on_camera_recording_stopped)
        self.camera_worker.recording_failed.connect(self.on_camera_recording_failed)
        self.camera_worker.finished.connect(self.on_camera_worker_finished)
        self.camera_worker.start()
        self.camera_record_button.setEnabled(True)
        self.camera_record_status_label.setText("录像状态：尚未开始录像")

    def stop_camera_detection(self):
        if self.camera_worker is not None and self.camera_worker.isRunning():
            if self.camera_recording_active or self.camera_recording_pending:
                self.camera_status_label.setText("正在停止摄像头并保存录像...")
                self.camera_record_status_label.setText("录像状态：正在完成文件保存...")
            else:
                self.camera_status_label.setText("正在停止摄像头检测...")
            self.camera_stop_button.setEnabled(False)
            self.camera_record_button.setEnabled(False)
            self.camera_stop_record_button.setEnabled(False)
            self.camera_worker.stop()

    def start_camera_recording(self):
        """请求摄像头线程录制带检测框的 MP4 视频。"""
        worker = self.camera_worker
        if worker is None or not worker.isRunning():
            QMessageBox.information(self, "提示", "请先启动摄像头检测，再开始录像。")
            return
        if self.camera_recording_active or self.camera_recording_pending:
            return

        CAMERA_RECORD_DIR.mkdir(parents=True, exist_ok=True)
        output_path = CAMERA_RECORD_DIR / (
            "camera_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".mp4"
        )
        if not worker.request_start_recording(output_path):
            QMessageBox.warning(self, "无法开始录像", "当前录像任务尚未结束，请稍后重试。")
            return

        self.camera_recording_pending = True
        self.camera_record_button.setEnabled(False)
        self.camera_stop_record_button.setEnabled(True)
        self.camera_record_status_label.setText("录像状态：正在准备录像...")

    def stop_camera_recording(self):
        worker = self.camera_worker
        if worker is None or not worker.isRunning():
            return
        if worker.request_stop_recording():
            self.camera_stop_record_button.setEnabled(False)
            self.camera_record_status_label.setText("录像状态：正在保存文件...")

    def on_camera_recording_started(self, output_path):
        self.camera_recording_pending = False
        self.camera_recording_active = True
        self.camera_record_button.setEnabled(False)
        self.camera_stop_record_button.setEnabled(True)
        self.camera_record_status_label.setText(
            "录像中：" + Path(output_path).name
        )

    def on_camera_recording_stopped(
        self, output_path, frame_count, fire_count, smoke_count
    ):
        self.camera_recording_pending = False
        self.camera_recording_active = False
        worker_running = self.camera_worker is not None and self.camera_worker.isRunning()
        self.camera_record_button.setEnabled(worker_running)
        self.camera_stop_record_button.setEnabled(False)

        saved_path = Path(output_path) if output_path else None
        if saved_path and saved_path.is_file() and saved_path.stat().st_size > 0 and int(frame_count) > 0:
            self.last_camera_recording_path = str(saved_path)
            self.camera_replay_button.setEnabled(True)
            self.camera_record_status_label.setText(
                f"录像已保存：{saved_path.name}（{int(frame_count)} 帧）"
            )
            self.add_history_record(
                task_type="摄像头录像",
                source=f"电脑摄像头（设备 {self.config_manager.get('camera_id', 0)}）",
                fire_count=int(fire_count),
                smoke_count=int(smoke_count),
                avg_confidence=None,
                result_path=str(saved_path),
                status=f"录像完成（{int(frame_count)} 帧）",
            )
        else:
            self.camera_record_status_label.setText("录像状态：未生成有效录像文件")
            if output_path:
                QMessageBox.warning(
                    self, "录像文件无效", "录像没有写入有效画面，请重新开始录像后再试。"
                )

    def on_camera_recording_failed(self, message):
        self.camera_recording_pending = False
        self.camera_recording_active = False
        worker_running = self.camera_worker is not None and self.camera_worker.isRunning()
        self.camera_record_button.setEnabled(worker_running)
        self.camera_stop_record_button.setEnabled(False)
        self.camera_record_status_label.setText("录像状态：录像失败")
        QMessageBox.warning(self, "摄像头录像失败", str(message))

    def play_last_camera_recording(self):
        path = self.last_camera_recording_path
        if not path or not Path(path).is_file():
            QMessageBox.information(self, "提示", "还没有可回放的摄像头录像。")
            self.camera_replay_button.setEnabled(False)
            return
        self.open_video_playback(path)

    def on_camera_frame(self, image):
        self.camera_current_pixmap = QPixmap.fromImage(image)
        self.display_camera_frame()
        self.camera_status_label.setText("摄像头实时检测中")

    def display_camera_frame(self):
        if self.camera_current_pixmap is None or self.camera_current_pixmap.isNull():
            return
        self.camera_preview.setPixmap(
            self.camera_current_pixmap.scaled(
                self.camera_preview.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )

    def on_camera_stats(self, fire_count, smoke_count, fps):
        total = fire_count + smoke_count
        self.camera_fire_label.setText(f"当前帧火焰：{fire_count}")
        self.camera_smoke_label.setText(f"当前帧烟雾：{smoke_count}")
        self.camera_total_label.setText(f"当前帧目标总数：{total}")
        self.camera_fps_label.setText(f"实时 FPS：{fps:.1f}")

    def on_alert_state_changed(self, fire_active, smoke_active):
        self.fire_alert_active = bool(fire_active)
        self.smoke_alert_active = bool(smoke_active)

        fire_text = "火焰预警：触发中" if self.fire_alert_active else "火焰预警：未触发"
        smoke_text = "烟雾预警：触发中" if self.smoke_alert_active else "烟雾预警：未触发"
        self.alert_fire_state_label.setText(fire_text)
        self.alert_smoke_state_label.setText(smoke_text)

        active_names = []
        if self.fire_alert_active:
            active_names.append("火焰")
        if self.smoke_alert_active:
            active_names.append("烟雾")
        if active_names:
            self.camera_alert_label.setText("实时预警：" + "、".join(active_names) + "触发中")
            self.alert_hint_label.setText("检测到连续多帧目标，请及时核查现场情况。")
        else:
            self.camera_alert_label.setText("实时预警：当前无触发事件")
            if self.camera_worker is not None and self.camera_worker.isRunning():
                self.alert_hint_label.setText("摄像头正在运行，当前没有达到预警触发条件。")

    def on_alert_triggered(self, event):
        event_time = str(event.get("time", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        event_name = str(event.get("name", "目标"))
        message = str(event.get("message", "连续多帧检测到目标。"))
        count = int(event.get("count", 0))
        confidence = float(event.get("confidence", 0.0))

        log_text = (
            f"{event_time} | {event_name}预警 | {message} "
            f"当前检测框：{count}，最高置信度：{confidence:.1%}"
        )

        if self.alert_log_list.count() == 1 and self.alert_log_list.item(0).text().startswith("暂无预警记录"):
            self.alert_log_list.clear()
        self.alert_log_list.insertItem(0, log_text)

        # 同时写入 CSV，程序关闭后仍可查看预警事件。
        try:
            RECORD_DIR.mkdir(parents=True, exist_ok=True)
            file_exists = ALERT_LOG_PATH.exists()
            with ALERT_LOG_PATH.open("a", newline="", encoding="utf-8-sig") as file:
                writer = csv.writer(file)
                if not file_exists:
                    writer.writerow(["时间", "类别", "目标数量", "最高置信度", "预警信息"])
                writer.writerow([event_time, event_name, count, f"{confidence:.4f}", message])
        except OSError as exc:
            self.alert_hint_label.setText(f"预警已触发，但记录文件写入失败：{exc}")

        self.alert_hint_label.setText("已产生新的预警事件，请及时核查。")

    def on_camera_session_completed(self, result):
        self.add_history_record(
            task_type="摄像头",
            source=f"电脑摄像头（设备 {self.config_manager.get('camera_id', 0)}）",
            fire_count=int(result.get("fire_count", 0)),
            smoke_count=int(result.get("smoke_count", 0)),
            avg_confidence=result.get("avg_confidence"),
            result_path="",
            status=str(result.get("status", "已停止")),
        )

    def on_camera_failed(self, error_message):
        self.camera_status_label.setText("摄像头检测失败")
        self.camera_preview.setText("摄像头检测失败")
        QMessageBox.critical(self, "摄像头检测失败", error_message)

    def on_camera_worker_finished(self):
        self.camera_start_button.setEnabled(True)
        self.camera_stop_button.setEnabled(False)
        self.camera_confidence_spin.setEnabled(True)
        self.camera_record_button.setEnabled(False)
        self.camera_stop_record_button.setEnabled(False)
        self.camera_recording_pending = False
        self.camera_recording_active = False
        if self.camera_status_label.text() != "摄像头检测失败":
            self.camera_status_label.setText("摄像头检测已停止")
            self.camera_alert_label.setText("实时预警：检测已停止")
        self.on_alert_state_changed(False, False)
        if self.camera_worker is not None:
            self.camera_worker.deleteLater()
            self.camera_worker = None

    # -------------------- 页面和样式 --------------------
    def switch_page(self, index):
        self.stack.setCurrentIndex(index)
        self.page_title.setText(self.pages[index])
        if index == 0:
            self.refresh_dashboard_data()

        for i, button in enumerate(self.nav_buttons):
            button.setProperty("active", i == index)
            button.style().unpolish(button)
            button.style().polish(button)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.current_pixmap is not None:
            self.display_image(self.current_pixmap)
        if self.camera_current_pixmap is not None:
            self.display_camera_frame()

    def closeEvent(self, event):
        for dialog in list(getattr(self, "playback_dialogs", [])):
            try:
                dialog.close()
            except Exception:
                pass
        if self.camera_worker is not None and self.camera_worker.isRunning():
            self.camera_worker.stop()
            if not self.camera_worker.wait(5000):
                QMessageBox.information(
                    self,
                    "摄像头正在停止",
                    "摄像头检测线程尚未结束，请稍后再关闭程序。"
                )
                event.ignore()
                return

        if self.video_worker is not None and self.video_worker.isRunning():
            QMessageBox.information(
                self,
                "视频正在处理",
                "当前视频检测尚未结束，请等待检测完成后再关闭程序。"
            )
            event.ignore()
            return
        event.accept()

    def apply_style(self):
        self.setStyleSheet(r"""
            QMainWindow, QWidget#app_root, QWidget#content_area, QStackedWidget,
            QWidget#dashboard_page {
                background-color: #0A1220;
                color: #E7EEF8;
                font-family: "Microsoft YaHei";
                font-size: 13px;
            }

            QWidget {
                color: #E7EEF8;
                font-family: "Microsoft YaHei";
                font-size: 13px;
            }

            QFrame#sidebar {
                background-color: #0C1626;
                border-right: 1px solid #1E3048;
            }
            QLabel#logo {
                color: #F6FAFF;
                font-size: 23px;
                font-weight: 800;
                padding: 2px 0;
            }
            QLabel#subtitle {
                color: #91A4BC;
                font-size: 11px;
                padding-left: 2px;
            }
            QLabel#brand_tag {
                color: #4FBFEA;
                font-size: 8px;
                font-weight: 700;
                letter-spacing: 1px;
                padding: 8px 9px;
                background-color: #10283C;
                border: 1px solid #1B4058;
                border-radius: 5px;
            }
            QLabel#nav_title {
                color: #657D99;
                font-size: 10px;
                font-weight: 700;
                padding: 4px 7px;
            }
            QPushButton#nav_button {
                background-color: transparent;
                color: #9CAFC5;
                border: 1px solid transparent;
                border-radius: 8px;
                text-align: left;
                padding-left: 13px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#nav_button:hover {
                background-color: #14263B;
                color: #F4F8FD;
                border: 1px solid #223D58;
            }
            QPushButton#nav_button[active="true"] {
                background-color: #15334D;
                color: #76D8FF;
                font-weight: 700;
                border: 1px solid #235678;
                border-left: 3px solid #38BDF8;
                padding-left: 11px;
            }
            QFrame#sidebar_line {
                background-color: #20334B;
                border: none;
            }
            QLabel#sidebar_status {
                color: #50D6A2;
                font-size: 10px;
                font-weight: 700;
                padding-top: 8px;
            }
            QLabel#version {
                color: #536780;
                font-size: 8px;
                padding-top: 3px;
            }

            QLabel#page_title {
                color: #F3F7FC;
                font-size: 22px;
                font-weight: 800;
            }
            QLabel#page_kicker {
                color: #6E849F;
                font-size: 8px;
                font-weight: 700;
                letter-spacing: 1px;
            }
            QFrame#header_line {
                background-color: #1C2C42;
                border: none;
            }
            QFrame#status_pill {
                background-color: #102B2A;
                border: 1px solid #1D5147;
                border-radius: 13px;
            }
            QLabel#status_dot {
                color: #4ADEA8;
                font-size: 10px;
            }
            QLabel#status {
                color: #8AE7C3;
                font-size: 11px;
                font-weight: 600;
            }

            QLabel#welcome {
                color: #F5F8FF;
                font-size: 27px;
                font-weight: 800;
            }
            QLabel#intro {
                color: #96A9BF;
                font-size: 12px;
            }
            QLabel#section_title {
                color: #EAF2FC;
                font-size: 16px;
                font-weight: 750;
            }
            QLabel#section_hint {
                color: #7187A0;
                font-size: 10px;
            }

            QFrame#hero_panel {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:1,
                    stop:0 #12314A, stop:0.55 #152B43, stop:1 #18243B);
                border: 1px solid #2A4D69;
                border-radius: 15px;
            }
            QLabel#hero_kicker {
                color: #63D1F6;
                font-size: 9px;
                font-weight: 800;
                letter-spacing: 1px;
            }
            QLabel#hero_title {
                color: #F5FAFF;
                font-size: 27px;
                font-weight: 800;
            }
            QLabel#hero_desc {
                color: #B1C4D8;
                font-size: 11px;
                line-height: 1.4;
            }
            QFrame#hero_side {
                background-color: rgba(7, 19, 33, 125);
                border: 1px solid #31536E;
                border-radius: 11px;
                min-width: 190px;
            }
            QLabel#hero_side_title {
                color: #7E9AB5;
                font-size: 8px;
                font-weight: 800;
                letter-spacing: 1px;
            }
            QLabel#hero_model {
                color: #62D3FF;
                font-size: 26px;
                font-weight: 800;
            }
            QLabel#hero_side_desc {
                color: #B5C7DA;
                font-size: 10px;
            }
            QLabel#hero_ready {
                color: #6BE1B1;
                font-size: 8px;
                font-weight: 800;
            }

            QFrame#dashboard_metric {
                background-color: #111F32;
                border: 1px solid #243A54;
                border-radius: 10px;
            }
            QFrame#dashboard_metric:hover {
                border: 1px solid #3B6689;
                background-color: #14263B;
            }
            QLabel#metric_eyebrow {
                color: #8197AF;
                font-size: 10px;
                font-weight: 600;
            }
            QLabel#metric_value {
                color: #58CFF5;
                font-size: 23px;
                font-weight: 800;
            }
            QLabel#metric_caption {
                color: #7288A1;
                font-size: 9px;
            }

            QFrame#feature_card {
                background-color: #111E30;
                border: 1px solid #24384F;
                border-radius: 10px;
            }
            QFrame#feature_card:hover {
                background-color: #162A40;
                border: 1px solid #3B698B;
            }
            QLabel#feature_icon {
                color: #61D0F6;
                background-color: #17334A;
                border: 1px solid #28516B;
                border-radius: 9px;
                font-size: 19px;
                font-weight: 700;
            }
            QLabel#feature_title {
                color: #E7F0FA;
                font-size: 12px;
                font-weight: 700;
            }
            QLabel#feature_desc {
                color: #8297AE;
                font-size: 9px;
            }
            QLabel#feature_tag {
                color: #4EBEDE;
                font-size: 8px;
                font-weight: 800;
                letter-spacing: 1px;
            }
            QLabel#dashboard_note {
                color: #6F849B;
                font-size: 9px;
                padding: 3px 2px;
            }

            QFrame#dashboard_panel {
                background-color: #101D2E;
                border: 1px solid #263D57;
                border-radius: 12px;
            }
            QListWidget#dashboard_recent_list {
                background-color: #0B1524;
                color: #D8E5F2;
                border: 1px solid #243A52;
                border-radius: 8px;
                padding: 5px;
                outline: 0;
                font-size: 10px;
            }
            QListWidget#dashboard_recent_list::item {
                padding: 10px 7px;
                border-bottom: 1px solid #1D3046;
            }
            QListWidget#dashboard_recent_list::item:selected {
                background-color: #173B58;
            }
            QPushButton#text_button {
                background-color: transparent;
                color: #64CFF4;
                border: none;
                padding: 4px 2px;
                font-size: 10px;
                font-weight: 700;
            }
            QPushButton#text_button:hover {
                color: #B4ECFF;
            }
            QLabel#hero_missing {
                color: #F5A6A6;
                font-size: 8px;
                font-weight: 800;
            }

            QFrame#info_card, QFrame#work_area {
                background-color: #111F32;
                border: 1px solid #263C55;
                border-radius: 11px;
            }
            QFrame#info_card {
                min-height: 105px;
            }
            QFrame#work_area:hover {
                border-color: #345777;
            }
            QLabel#card_title {
                color: #91A5BC;
                font-size: 10px;
                font-weight: 600;
            }
            QLabel#card_value {
                color: #57CFF5;
                font-size: 23px;
                font-weight: 800;
            }
            QLabel#card_desc {
                color: #8195AC;
                font-size: 10px;
            }
            QLabel#tips {
                background-color: #111F32;
                color: #B5C6D8;
                border: 1px solid #263C55;
                border-radius: 10px;
                padding: 17px;
            }
            QLabel#placeholder_title {
                color: #63D0F5;
                font-size: 24px;
                font-weight: 800;
            }
            QLabel#image_preview {
                background-color: #080F1A;
                color: #70869E;
                border: 1px dashed #35516D;
                border-radius: 9px;
            }
            QLabel#stat_label {
                color: #7CD8F7;
                font-size: 11px;
                font-weight: 600;
                padding: 5px 0;
            }
            QLabel#alert_status {
                color: #FFC66D;
                font-size: 12px;
                font-weight: 700;
                padding: 5px 0;
            }
            QListWidget#alert_log_list {
                background-color: #0B1524;
                color: #D4E1EF;
                border: 1px solid #263C55;
                border-radius: 8px;
                padding: 7px;
                outline: 0;
            }
            QListWidget#alert_log_list::item {
                padding: 9px 7px;
                border-bottom: 1px solid #1D3046;
            }
            QListWidget#alert_log_list::item:selected {
                background-color: #173B58;
                color: #FFFFFF;
            }

            QPushButton#action_button, QPushButton#primary_button {
                min-height: 19px;
                border-radius: 7px;
                padding: 9px 16px;
                font-size: 11px;
                font-weight: 700;
            }
            QPushButton#action_button {
                background-color: #1A2C42;
                color: #C7D6E6;
                border: 1px solid #344D68;
            }
            QPushButton#action_button:hover {
                background-color: #243D58;
                border-color: #4B7396;
                color: #FFFFFF;
            }
            QPushButton#primary_button {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #087FAF, stop:1 #1764AD);
                color: #FFFFFF;
                border: 1px solid #2799C8;
            }
            QPushButton#primary_button:hover {
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0B9CCF, stop:1 #227DD0);
            }
            QPushButton#primary_button:pressed, QPushButton#action_button:pressed {
                padding-top: 10px;
                padding-bottom: 8px;
            }
            QPushButton:disabled {
                color: #61748A;
                background-color: #172438;
                border: 1px solid #24364B;
            }

            QDoubleSpinBox, QSpinBox, QLineEdit, QComboBox {
                background-color: #0D1929;
                color: #E8F1FA;
                border: 1px solid #304862;
                border-radius: 6px;
                padding: 6px 8px;
                selection-background-color: #176E9C;
                min-height: 20px;
            }
            QDoubleSpinBox:focus, QSpinBox:focus, QLineEdit:focus, QComboBox:focus {
                border: 1px solid #39BDEB;
            }
            QComboBox QAbstractItemView {
                background-color: #132238;
                color: #E8F1FA;
                selection-background-color: #1C5275;
                border: 1px solid #304862;
            }

            QTableWidget {
                background-color: #0D1929;
                alternate-background-color: #101F32;
                color: #D7E2EE;
                gridline-color: #263A50;
                border: 1px solid #263C55;
                border-radius: 8px;
                selection-background-color: #194667;
                selection-color: #FFFFFF;
                outline: 0;
            }
            QHeaderView::section {
                background-color: #172A40;
                color: #9EB3C9;
                border: none;
                border-right: 1px solid #263C55;
                border-bottom: 1px solid #314A64;
                padding: 9px 7px;
                font-size: 10px;
                font-weight: 700;
            }
            QTableWidget::item {
                padding: 6px;
                border-bottom: 1px solid #1D3046;
            }

            QProgressBar {
                background-color: #0A1523;
                color: #DCEAF6;
                border: 1px solid #304862;
                border-radius: 6px;
                text-align: center;
                min-height: 18px;
                font-size: 9px;
            }
            QProgressBar::chunk {
                background-color: #159AC8;
                border-radius: 5px;
            }
            QScrollBar:vertical {
                background: #0B1625;
                width: 9px;
                margin: 2px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical {
                background: #304A65;
                min-height: 25px;
                border-radius: 4px;
            }
            QScrollBar::handle:vertical:hover {
                background: #426987;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0;
            }
            QToolTip {
                background-color: #16283D;
                color: #F3F7FC;
                border: 1px solid #41617E;
                padding: 5px 7px;
            }
        """)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
