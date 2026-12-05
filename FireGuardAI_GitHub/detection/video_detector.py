"""YOLO11 视频检测核心模块，支持统一置信度和 IoU 参数。"""

from pathlib import Path
from typing import Dict, Union

import cv2
from ultralytics import YOLO


class VideoDetector:
    """逐帧检测本地视频，并将带检测框的结果写入视频文件。"""

    def __init__(self, model_path: Union[str, Path]):
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"找不到模型文件：{self.model_path}")
        self.model = YOLO(str(self.model_path))

    def detect_video(
        self,
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        confidence: float = 0.25,
        iou: float = 0.70,
    ) -> Dict[str, Union[int, str]]:
        """执行视频检测。

        fire_count 和 smoke_count 是整个视频逐帧累计的检测框数量，
        不是去重后的火灾/烟雾事件数量。
        """
        video_path = Path(video_path)
        output_path = Path(output_path)

        if not video_path.is_file():
            raise FileNotFoundError(f"找不到视频文件：{video_path}")
        if not 0.01 <= float(confidence) <= 0.99:
            raise ValueError("confidence 必须在 0.01 到 0.99 之间")
        if not 0.10 <= float(iou) <= 0.95:
            raise ValueError("iou 必须在 0.10 到 0.95 之间")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"无法打开视频文件：{video_path}")

        writer = None
        frame_count = 0
        fire_count = 0
        smoke_count = 0

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if fps <= 0:
                fps = 25.0
            if width <= 0 or height <= 0:
                raise RuntimeError("无法读取视频分辨率。")

            output_path.parent.mkdir(parents=True, exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                str(output_path), fourcc, fps, (width, height)
            )
            if not writer.isOpened():
                raise RuntimeError(f"无法创建检测结果视频：{output_path}")

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                result = self.model.predict(
                    source=frame,
                    conf=float(confidence),
                    iou=float(iou),
                    verbose=False,
                )[0]

                annotated_frame = result.plot()
                writer.write(annotated_frame)

                boxes = result.boxes
                if boxes is not None and len(boxes) > 0:
                    for class_id in boxes.cls.tolist():
                        class_name = str(
                            result.names[int(class_id)]
                        ).strip().lower()
                        if class_name == "fire":
                            fire_count += 1
                        elif class_name == "smoke":
                            smoke_count += 1

                frame_count += 1
                if frame_count % 30 == 0:
                    print(f"处理进度：已完成 {frame_count} 帧")

            if frame_count == 0:
                raise RuntimeError("视频中没有读取到有效画面。")

        finally:
            cap.release()
            if writer is not None:
                writer.release()

        return {
            "total_frames": frame_count,
            "fire_count": fire_count,
            "smoke_count": smoke_count,
            "output_path": str(output_path),
        }
