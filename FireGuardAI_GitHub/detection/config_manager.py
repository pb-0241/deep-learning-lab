"""FireGuard AI settings manager.

Stores shared application settings in ``<project_root>/config/settings.json``.
This module is independent of the GUI so the existing detection pages remain
unchanged while the settings page is being integrated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


DEFAULT_SETTINGS: Dict[str, Any] = {
    "confidence": 0.25,
    "iou": 0.70,
    "camera_id": 0,
    "alert_consecutive_frames": 3,
    "alert_clear_frames": 3,
    "save_detection_results": True,
}


class ConfigManager:
    """Load, validate, update, and persist FireGuard AI settings."""

    def __init__(self, config_file: Optional[Path] = None) -> None:
        project_root = Path(__file__).resolve().parent.parent
        self.config_file = Path(config_file) if config_file else (
            project_root / "config" / "settings.json"
        )
        self.config_file.parent.mkdir(parents=True, exist_ok=True)
        self.settings: Dict[str, Any] = self.load()

    @staticmethod
    def _validate(settings: Dict[str, Any]) -> Dict[str, Any]:
        merged = dict(DEFAULT_SETTINGS)
        merged.update(settings)

        confidence = float(merged["confidence"])
        iou = float(merged["iou"])
        camera_id = int(merged["camera_id"])
        alert_frames = int(merged["alert_consecutive_frames"])
        clear_frames = int(merged["alert_clear_frames"])

        if not 0.01 <= confidence <= 0.99:
            raise ValueError("confidence 必须在 0.01 到 0.99 之间")
        if not 0.10 <= iou <= 0.95:
            raise ValueError("iou 必须在 0.10 到 0.95 之间")
        if camera_id < 0:
            raise ValueError("camera_id 不能小于 0")
        if not 1 <= alert_frames <= 60:
            raise ValueError("alert_consecutive_frames 必须在 1 到 60 之间")
        if not 1 <= clear_frames <= 60:
            raise ValueError("alert_clear_frames 必须在 1 到 60 之间")

        merged["confidence"] = confidence
        merged["iou"] = iou
        merged["camera_id"] = camera_id
        merged["alert_consecutive_frames"] = alert_frames
        merged["alert_clear_frames"] = clear_frames
        merged["save_detection_results"] = bool(merged["save_detection_results"])
        return merged

    def load(self) -> Dict[str, Any]:
        """Load settings; create defaults when the file does not exist."""
        if not self.config_file.exists():
            settings = dict(DEFAULT_SETTINGS)
            self._write(settings)
            return settings

        try:
            with self.config_file.open("r", encoding="utf-8") as file:
                data = json.load(file)
            if not isinstance(data, dict):
                raise ValueError("配置文件顶层必须是 JSON 对象")
            settings = self._validate(data)
        except (json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
            # Preserve the broken file for diagnosis instead of silently losing it.
            backup = self.config_file.with_suffix(".invalid.json")
            try:
                self.config_file.replace(backup)
            except OSError:
                pass
            settings = dict(DEFAULT_SETTINGS)
            self._write(settings)
            print(f"配置文件读取失败，已恢复默认设置：{exc}")
            return settings

        # Persist newly introduced defaults after an application update.
        self._write(settings)
        return settings

    def _write(self, settings: Dict[str, Any]) -> None:
        temp_file = self.config_file.with_suffix(self.config_file.suffix + ".tmp")
        with temp_file.open("w", encoding="utf-8") as file:
            json.dump(settings, file, ensure_ascii=False, indent=4)
        temp_file.replace(self.config_file)

    def save(self) -> None:
        self.settings = self._validate(self.settings)
        self._write(self.settings)

    def get(self, key: str, default: Any = None) -> Any:
        return self.settings.get(key, default)

    def set(self, key: str, value: Any) -> None:
        if key not in DEFAULT_SETTINGS:
            raise KeyError(f"未知配置项：{key}")
        updated = dict(self.settings)
        updated[key] = value
        self.settings = self._validate(updated)
        self._write(self.settings)

    def update(self, values: Dict[str, Any]) -> None:
        unknown = set(values) - set(DEFAULT_SETTINGS)
        if unknown:
            raise KeyError("未知配置项：" + ", ".join(sorted(unknown)))
        updated = dict(self.settings)
        updated.update(values)
        self.settings = self._validate(updated)
        self._write(self.settings)

    def reset(self) -> None:
        self.settings = dict(DEFAULT_SETTINGS)
        self._write(self.settings)


def main() -> None:
    manager = ConfigManager()
    print("系统配置模块测试成功！")
    print(f"配置文件：{manager.config_file}")
    print(f"置信度阈值：{manager.get('confidence')}")
    print(f"NMS IoU 阈值：{manager.get('iou')}")
    print(f"摄像头编号：{manager.get('camera_id')}")
    print(f"连续预警帧数：{manager.get('alert_consecutive_frames')}")
    print("配置读取与保存正常。")


if __name__ == "__main__":
    main()
