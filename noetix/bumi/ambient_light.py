#!/usr/bin/env python3
"""
drivers/noetix/bumi/ambient_light.py — 环境亮度检测卡（ambient_light）。

订阅 Bumi 头部彩色相机（RealSense D435i，640x480 JPEG）发布的 CompressedImage，
解码后按人眼亮度权重转灰度，把画面加工成 0-255 平均亮度、0-100 归一化等级、
明暗档位（dark/dim/normal/bright）以及暗/过曝像素比例。除 info 轮询外，按
Bumi sensor 惯例把测量 JSON 以 data/json 主题 1Hz 持续推送，供过暗提醒等
skill 或下游卡片接入。卡片只读：不修改相机曝光，也不控制任何灯。

自动曝光提醒：相机默认自动曝光/增益，会把画面平均亮度拉向一个稳定区间，
真实环境明暗变化可能被压缩。真机若发现开关灯后读数变化不明显，需要在相机
侧固定曝光再测，本卡不承担曝光控制。

measure_gray / band_of 只依赖 numpy，不依赖 ROS/cv2，便于在笔记本上离线验证。
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque

import numpy as np

try:  # 容器内运行时存在；笔记本离线只测纯函数时允许缺失
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
    from std_msgs.msg import String
    from sensor_msgs.msg import CompressedImage
except ImportError:  # pragma: no cover - 离线环境
    Node = None
    String = None
    CompressedImage = None

INPUT_FORMAT = "image/jpeg"
OUTPUT_FORMAT = "data/json"
GRAY_MAX = 255.0
PUBLISH_HZ = 1.0
WINDOW_FRAMES = 30          # 最近 30 帧，约 1 s @30fps，用来平滑单帧抖动
DARK_PIXEL = 50             # 灰度低于该值记为暗像素
OVER_PIXEL = 230            # 灰度高于该值记为过曝像素

# 明暗档位阈值（0-255 平均灰度，经验初值，真机标定后再调整）
BAND_DARK = 60
BAND_DIM = 110
BAND_BRIGHT = 175

_QOS = QoSProfile(
    reliability=ReliabilityPolicy.BEST_EFFORT,
    history=HistoryPolicy.KEEP_LAST,
    depth=200,
    durability=DurabilityPolicy.VOLATILE,
) if Node is not None else None


def measure_gray(gray: np.ndarray) -> dict:
    """对单帧 uint8 灰度图计算亮度指标，纯 numpy，方便离线单测。"""
    pixel_count = gray.size
    mean = float(gray.mean())
    dark_count = int(np.count_nonzero(gray < DARK_PIXEL))
    over_count = int(np.count_nonzero(gray > OVER_PIXEL))
    return {
        "brightness": round(mean, 2),
        "level": round(mean / GRAY_MAX * 100.0, 2),
        "dark_ratio": round(dark_count / pixel_count, 4),
        "overexposed_ratio": round(over_count / pixel_count, 4),
    }


def band_of(mean: float) -> str:
    if mean < BAND_DARK:
        return "dark"
    if mean < BAND_DIM:
        return "dim"
    if mean < BAND_BRIGHT:
        return "normal"
    return "bright"


class AmbientLightPlugin:
    """环境亮度检测插件（sensor）。"""

    PREFIX = "ambient_light"

    def __init__(self, plugin_config: dict, namespace: str, executor):
        self._namespace = namespace
        self._default_in = f"/{namespace}/camera/color"
        self._out_topic = f"/{namespace}/state/ambient_light"
        self._executor = executor

        # 节点常驻、与 bundle 同生命周期；订阅在 start/stop 时建立和销毁。
        self._node = Node("bumi_ambient_light")
        executor.add_node(self._node)
        self._publisher = self._node.create_publisher(String, self._out_topic, _QOS)

        self._subscription = None
        self._in_topic = ""
        self._armed = False
        self._publish_thread = None
        self._lock = threading.Lock()
        self._latest: dict | None = None
        self._window: deque = deque(maxlen=WINDOW_FRAMES)

    # ── 工具定义 ─────────────────────────────────────────────────────────────

    def get_tool(self) -> dict:
        return {
            "name": "ambient_light",
            "type": "sensor",
            "multiInstance": False,
            "description": (
                "Bumi 环境亮度检测：订阅头部相机彩色 JPEG，输出平均亮度（0-255）、"
                "归一化等级（0-100）、明暗档位与暗/过曝比例，用于过暗提醒。"
                "卡片只读，不控制相机曝光、不控制灯。"
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["start", "stop", "info"]},
                    "input_topic": {
                        "type": "string",
                        "description": "上游相机彩色话题，画布连接时自动填入；默认 Bumi 相机彩色话题。",
                    },
                },
                "required": ["action"],
            },
            "topic_in": [
                {"topic": self._default_in, "format": INPUT_FORMAT,
                 "desc": "Bumi 头部相机彩色 JPEG 图像"}
            ],
            "topic_out": [
                {"topic": self._out_topic, "format": OUTPUT_FORMAT}
            ],
        }

    # ── 生命周期 ─────────────────────────────────────────────────────────────

    def start(self) -> None:
        # bundle 启动时调用；真正的订阅在 dispatch("start") 时建立。
        pass

    def stop(self) -> None:
        self._teardown()

    def dispatch(self, action: str, args: dict) -> dict | None:
        args.pop("_tool_name", None)
        if action == "start":
            topic = (args.get("input_topic") or "").strip()
            if not topic:
                topics = args.get("input_topics")
                if isinstance(topics, list) and topics:
                    topic = str(topics[0]).strip()
            if not topic:
                topic = self._default_in
            if not topic.startswith("/"):
                return {
                    "state": "error",
                    "error": "input_topic 必须是以 / 开头的绝对话题",
                }
            return self._setup(topic)
        if action == "stop":
            self._teardown()
            return {"state": "idle"}
        if action == "info":
            return self._read()
        return None

    # ── 订阅与发布管理 ───────────────────────────────────────────────────────

    def _setup(self, topic: str) -> dict:
        with self._lock:
            if self._armed and self._in_topic == topic:
                return {"state": "running", "input_topic": topic}
            self._teardown_locked()
            self._subscription = self._node.create_subscription(
                CompressedImage, topic, self._on_frame, _QOS)
            self._in_topic = topic
            self._window.clear()
            self._latest = None
            self._armed = True
            self._publish_thread = threading.Thread(
                target=self._publish_loop, daemon=True, name="ambient-light-pub")
            self._publish_thread.start()
        print(f"[ambient_light] subscribed {topic}, publishing {self._out_topic}", flush=True)
        return {
            "state": "running",
            "input_topic": topic,
            "topic_out": [{"topic": self._out_topic, "format": OUTPUT_FORMAT}],
        }

    def _teardown(self) -> None:
        with self._lock:
            self._teardown_locked()

    def _teardown_locked(self) -> None:
        # 先停标记再销毁订阅，避免订阅泄漏；节点常驻不销毁。
        self._armed = False
        if self._subscription is not None:
            try:
                self._node.destroy_subscription(self._subscription)
            except Exception:
                pass
        self._subscription = None
        self._in_topic = ""

    def _publish_loop(self) -> None:
        period = 1.0 / PUBLISH_HZ
        while self._armed:
            time.sleep(period)
            if not self._armed:
                break
            payload = self._read()
            payload["timestamp_ms"] = int(time.time() * 1000)
            msg = String()
            msg.data = json.dumps(payload, ensure_ascii=False)
            try:
                self._publisher.publish(msg)
            except Exception as e:
                print(f"[ambient_light] publish error: {e}", flush=True)

    # ── 图像回调与计算 ───────────────────────────────────────────────────────

    def _on_frame(self, msg) -> None:
        import cv2  # 容器镜像内置 opencv-python-headless；离线不走到这里

        buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:  # 解码失败的畸形帧直接丢弃，不打断回调
            return
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        metrics = measure_gray(gray)
        with self._lock:
            self._latest = metrics
            self._window.append(metrics["brightness"])

    def _read(self) -> dict:
        with self._lock:
            latest = dict(self._latest) if self._latest else None
            window = tuple(self._window)
            armed = self._armed
            in_topic = self._in_topic

        if latest is None:
            return {
                "state": "running" if armed else "idle",
                "input_topic": in_topic,
                "brightness": None,
                "level": None,
                "brightness_window": None,
                "level_window": None,
                "band": None,
                "dark_ratio": None,
                "overexposed_ratio": None,
                "window_frames": 0,
            }

        win_mean = sum(window) / len(window) if window else latest["brightness"]
        return {
            "state": "running" if armed else "idle",
            "input_topic": in_topic,
            "brightness": latest["brightness"],
            "level": latest["level"],
            "brightness_window": round(win_mean, 2),
            "level_window": round(win_mean / GRAY_MAX * 100.0, 2),
            "band": band_of(win_mean),
            "dark_ratio": latest["dark_ratio"],
            "overexposed_ratio": latest["overexposed_ratio"],
            "window_frames": len(window),
        }
