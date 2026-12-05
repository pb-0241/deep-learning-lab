"""FireGuard AI 连续帧智能预警逻辑。

默认规则：同一类别连续检测到 3 帧后触发一次预警；
连续 3 帧未检测到该类别后，解除该类别的预警锁定。
"""

from datetime import datetime
from typing import Dict, List, Optional


class AlertManager:
    """根据连续多帧检测结果生成火焰/烟雾预警事件。"""

    def __init__(self, trigger_frames: int = 3, clear_frames: int = 3):
        if trigger_frames < 1:
            raise ValueError("trigger_frames 必须大于等于 1")
        if clear_frames < 1:
            raise ValueError("clear_frames 必须大于等于 1")

        self.trigger_frames = int(trigger_frames)
        self.clear_frames = int(clear_frames)
        self.reset()

    def reset(self) -> None:
        """重置连续帧计数和预警状态。"""
        self._states = {
            "fire": {"positive": 0, "negative": 0, "active": False},
            "smoke": {"positive": 0, "negative": 0, "active": False},
        }

    def update(
        self,
        fire_count: int,
        smoke_count: int,
        fire_confidence: float = 0.0,
        smoke_confidence: float = 0.0,
        timestamp: Optional[datetime] = None,
    ) -> List[Dict[str, object]]:
        """输入当前帧的检测数量，返回本帧新触发的预警事件列表。

        同一类别在达到触发帧数后只触发一次；连续若干帧未检出后解除锁定。
        之后再次连续检出时，可以再次触发预警。
        """
        if fire_count < 0 or smoke_count < 0:
            raise ValueError("检测数量不能为负数")

        timestamp = timestamp or datetime.now()
        events: List[Dict[str, object]] = []

        class_inputs = (
            ("fire", int(fire_count), float(fire_confidence), "火焰"),
            ("smoke", int(smoke_count), float(smoke_confidence), "烟雾"),
        )

        for key, count, confidence, display_name in class_inputs:
            state = self._states[key]

            if count > 0:
                state["positive"] += 1
                state["negative"] = 0
            else:
                state["negative"] += 1
                state["positive"] = 0

            if not state["active"] and state["positive"] >= self.trigger_frames:
                state["active"] = True
                events.append({
                    "type": key,
                    "name": display_name,
                    "time": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "count": count,
                    "confidence": max(0.0, min(1.0, confidence)),
                    "message": "连续多帧检测到{}，请及时核查。".format(display_name),
                })

            elif state["active"] and state["negative"] >= self.clear_frames:
                state["active"] = False
                state["positive"] = 0

        return events

    def is_active(self, class_name: str) -> bool:
        """查询 fire 或 smoke 当前是否处于已触发预警状态。"""
        key = str(class_name).lower()
        if key not in self._states:
            raise ValueError("class_name 只能是 'fire' 或 'smoke'")
        return bool(self._states[key]["active"])


if __name__ == "__main__":
    manager = AlertManager(trigger_frames=3, clear_frames=3)

    # 模拟：前两帧只检测到目标但不报警，第三帧触发预警。
    test_frames = [
        (1, 0),
        (1, 0),
        (1, 0),
        (1, 0),  # 预警持续期间不会重复触发
        (0, 0),
        (0, 0),
        (0, 0),  # 连续三帧未检出，解除预警锁定
        (1, 0),
        (1, 0),
        (1, 0),  # 新一轮连续检出，再次触发
    ]

    for frame_index, (fire, smoke) in enumerate(test_frames, start=1):
        new_events = manager.update(fire, smoke)
        if new_events:
            for event in new_events:
                print("第 {} 帧触发预警：{}".format(frame_index, event["message"]))

    print("智能预警模块测试完成！")
