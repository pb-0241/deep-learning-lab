from __future__ import annotations

import csv
import threading
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


class HistoryManager:
    """统一管理 FireGuard AI 的图片、视频和摄像头检测历史记录。"""

    FIELDNAMES = [
        "timestamp",
        "task_type",
        "source",
        "fire_count",
        "smoke_count",
        "total_count",
        "avg_confidence",
        "result_path",
        "status",
    ]

    def __init__(self, csv_path: Optional[Union[str, Path]] = None):
        project_dir = Path(__file__).resolve().parents[1]
        self.csv_path = Path(csv_path) if csv_path else project_dir / "records" / "history.csv"
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        with self._lock:
            if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
                with self.csv_path.open("w", newline="", encoding="utf-8-sig") as file:
                    writer = csv.DictWriter(file, fieldnames=self.FIELDNAMES)
                    writer.writeheader()

    def add_record(
        self,
        task_type: str,
        source: str,
        fire_count: int = 0,
        smoke_count: int = 0,
        avg_confidence: Optional[float] = None,
        result_path: str = "",
        status: str = "完成",
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """追加一条记录；avg_confidence 使用 0~1 小数，例如 0.86。"""
        fire_count = max(0, int(fire_count))
        smoke_count = max(0, int(smoke_count))
        if avg_confidence is not None:
            avg_confidence = float(avg_confidence)
            if not 0.0 <= avg_confidence <= 1.0:
                raise ValueError("avg_confidence 必须在 0 到 1 之间")

        record = {
            "timestamp": timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "task_type": str(task_type),
            "source": str(source),
            "fire_count": fire_count,
            "smoke_count": smoke_count,
            "total_count": fire_count + smoke_count,
            "avg_confidence": "" if avg_confidence is None else f"{avg_confidence:.4f}",
            "result_path": str(result_path),
            "status": str(status),
        }

        with self._lock:
            with self.csv_path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=self.FIELDNAMES)
                writer.writerow(record)
        return record

    def get_records(self, limit: Optional[int] = None) -> List[Dict[str, str]]:
        """读取历史记录，按写入顺序返回；limit 存在时返回最近 limit 条。"""
        if not self.csv_path.exists():
            self._ensure_file()
            return []

        with self._lock:
            with self.csv_path.open("r", newline="", encoding="utf-8-sig") as file:
                records = list(csv.DictReader(file))

        if limit is not None:
            limit = max(0, int(limit))
            records = records[-limit:] if limit else []
        return list(reversed(records))

    def clear_records(self) -> None:
        """清空记录并保留 CSV 表头。"""
        with self._lock:
            with self.csv_path.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(file, fieldnames=self.FIELDNAMES)
                writer.writeheader()


if __name__ == "__main__":
    # 使用临时目录测试，避免向项目正式历史记录写入测试数据。
    with tempfile.TemporaryDirectory() as temp_dir:
        test_path = Path(temp_dir) / "history_test.csv"
        manager = HistoryManager(test_path)
        manager.add_record(
            task_type="测试",
            source="history_manager.py",
            fire_count=2,
            smoke_count=1,
            avg_confidence=0.87,
            status="模块测试",
        )
        records = manager.get_records(limit=1)
        assert len(records) == 1
        assert records[0]["total_count"] == "3"

    print("历史记录模块测试成功！")
    print("CSV 读写正常，测试数据未写入项目正式记录。")
