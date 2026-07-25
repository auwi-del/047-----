#!/usr/bin/env python3
"""
rosbag 录制器 —— 配合 go.py 使用，将 ROS 话题录制为 rosbag 文件

工作模式：
  1. 启动后进入【待机监听模式】，rclpy 订阅 /goal_pose
  2. 收到 /goal_pose 消息时，自动从待机→录制
  3. 话题停止活动（超时无新消息）→ 停止录制，回到待机
  4. 再次收到新目标时自动开始新一轮录制

与 plan_listener.py 的关系：
  plan_listener.py → 每次新路径存一个 CSV（结构化的路径分析数据）
  rosbag_recorder.py → 按"轮次"录制完整 rosbag（原始话题数据）
  两者各自独立 rclpy 进程，互不冲突。

目录结构：
  ~/racecar/path_records/录制-<MMDD_HHMMSS>/
  ├── 轮次-001/              ← 第1次触发录制
  │   └── rosbag_<时间戳>/
  │       ├── *.db3
  │       └── metadata.yaml
  └── 轮次-002/              ← 第2次触发录制

用法：
    # 终端1：启动导航
    bash ~/racecar/nav.sh

    # 终端2：启动 rosbag 录制器（rclpy 订阅 /goal_pose，自动触发）
    ros2 run racecar rosbag_recorder.py

    # 终端3：启动 go.py
    ros2 run racecar go
"""

import argparse
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime

import rclpy
from rclpy.node import Node
from action_msgs.msg import GoalStatusArray


# ═══════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════

def format_session_dirname():
    return datetime.now().strftime("录制-%m%d_%H%M%S")


def format_timestamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_time_human():
    return datetime.now().strftime("%H:%M:%S")


def make_session_dir(parent_dir, session_name):
    session_path = os.path.join(parent_dir, session_name)
    os.makedirs(session_path, exist_ok=True)
    return session_path


def bytes_to_size_str(bytes_val):
    if bytes_val is None or bytes_val < 0:
        return "0B"
    if bytes_val < 1024:
        return f"{bytes_val}B"
    elif bytes_val < 1024 * 1024:
        return f"{bytes_val / 1024:.1f}KB"
    elif bytes_val < 1024 * 1024 * 1024:
        return f"{bytes_val / 1024 / 1024:.1f}MB"
    else:
        return f"{bytes_val / 1024 / 1024 / 1024:.2f}GB"


def log(msg):
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


# ═══════════════════════════════════════════════
# ROS2 Bag 录制管理器（子进程）
# ═══════════════════════════════════════════════

class RosbagRecorder:
    """管理 ros2 bag record 子进程的启停"""

    DEFAULT_TOPICS = [
        "/plan", "/goal_pose", "/car_cmd_vel",
        "/odom_combined", "/initialpose",
        "/scan", "/IMU_data", "/encoder",
        "/tf", "/tf_static",
    ]

    def __init__(self, save_dir, topics, record_all=False,
                 max_duration=None, max_size_mb=500, enable_compress=False):
        self.save_dir = save_dir
        self.topics = topics if topics else self.DEFAULT_TOPICS
        self.record_all = record_all
        self.max_duration = max_duration
        self.max_size_mb = max_size_mb
        self.enable_compress = enable_compress

        self.process = None
        self.bag_dir = None
        self.round_number = 0
        self.start_time = None
        self._lock = threading.Lock()

    @property
    def is_recording(self):
        return self.process is not None and self.process.poll() is None

    def start_recording(self):
        with self._lock:
            if self.is_recording:
                return False

            self.round_number += 1
            round_name = f"轮次-{self.round_number:03d}"
            round_dir = os.path.join(self.save_dir, round_name)
            os.makedirs(round_dir, exist_ok=True)

            timestamp = format_timestamp()
            bag_name = f"rosbag_{timestamp}"
            self.bag_dir = os.path.join(round_dir, bag_name)

            cmd = ["ros2", "bag", "record"]
            if self.record_all:
                cmd.append("-a")
            else:
                cmd.extend(self.topics)
            cmd.extend(["-o", self.bag_dir])
            cmd.extend(["--max-bag-size", str(self.max_size_mb * 1024 * 1024)])
            if self.enable_compress:
                cmd.extend(["--compression-mode", "file", "--compression-format", "zstd"])

            try:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    preexec_fn=os.setsid if sys.platform != "win32" else None,
                )
                self.start_time = time.time()
                log(f"📦 开始录制 {round_name}  PID: {self.process.pid}")
                return True
            except Exception as e:
                log(f"❌ 启动失败: {e}")
                return False

    def stop_recording(self):
        with self._lock:
            if self.process is None:
                return False
            if self.process.poll() is None:
                log(f"⏹  停止录制 轮次-{self.round_number:03d}...")
                try:
                    if sys.platform == "win32":
                        self.process.terminate()
                    else:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGINT)
                    try:
                        self.process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        self.process.kill()
                        self.process.wait()
                except ProcessLookupError:
                    pass

                duration = time.time() - self.start_time if self.start_time else 0
                bag_size = self._get_bag_size()
                log(f"💾 已保存: {self.bag_dir}/")
                log(f"📊 轮次-{self.round_number:03d}: {duration:.0f}秒, {bytes_to_size_str(bag_size)}")

            self.process = None
            self.bag_dir = None
            return True

    def _get_bag_size(self):
        if not self.bag_dir or not os.path.exists(self.bag_dir):
            return 0
        total = 0
        for dirpath, _, filenames in os.walk(self.bag_dir):
            for f in filenames:
                try:
                    total += os.path.getsize(os.path.join(dirpath, f))
                except OSError:
                    pass
        return total

    def cleanup(self):
        self.stop_recording()


# ═══════════════════════════════════════════════
# ROS2 监听节点（rclpy 订阅 /goal_pose）
# ═══════════════════════════════════════════════

class NavStatusListener(Node):
    """
    订阅 /navigate_to_pose/_action/status，Nav2 收到导航目标时触发 rosbag 录制。
    超时无新状态 → 停止录制。
    这个比 /goal_pose 更精确：只有 Nav2 真正在执行导航时才会发布状态更新。
    """

    # 连续无状态更新超过此秒数 → 停止录制
    IDLE_TIMEOUT = 10.0

    def __init__(self, recorder, dry_run=False):
        super().__init__("rosbag_trigger")
        self.recorder = recorder
        self.dry_run = dry_run
        self._last_status_time = 0.0
        self._is_recording = False

        # 订阅导航动作状态（Nav2 收到目标后持续发布状态更新）
        self.sub = self.create_subscription(
            GoalStatusArray, "/navigate_to_pose/_action/status",
            self.on_status, 10
        )

        # 定时器：每秒检查是否需要停止录制
        self.timer = self.create_timer(1.0, self.timer_callback)

        if self.dry_run:
            log("🟡 预览模式（不录制）")
        else:
            log("🎯 已订阅导航状态，等待 Nav2 执行导航...")

    def on_status(self, msg):
        """收到导航状态更新"""
        if not msg.status_list:
            return

        # 检查是否有活跃的目标（状态 1=ACCEPTED, 2=EXECUTING, 4=SUCCEEDED）
        has_active = False
        for s in msg.status_list:
            if s.status in (1, 2, 4):
                has_active = True
                break

        if not has_active:
            return

        self._last_status_time = time.time()

        if self.dry_run:
            return

        if not self._is_recording:
            self._is_recording = True
            log(f"🎯 Nav2 开始执行导航 → 开始录制")
            self.recorder.start_recording()

    def timer_callback(self):
        """每秒检查：超时无状态 → 停止录制"""
        if not self._is_recording:
            return

        elapsed = time.time() - self._last_status_time
        if elapsed > self.IDLE_TIMEOUT:
            log(f"🔇 {self.IDLE_TIMEOUT}秒无导航活动，停止录制")
            self._is_recording = False
            self.recorder.stop_recording()
            log(f"⏳ 待机中... 等待下一次导航...")


# ═══════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="📦  rosbag 录制器 — rclpy 订阅 /goal_pose，收到目标自动开始录制"
    )
    parser.add_argument("--dir", default=None, help="本次录制目录名（默认: 录制-MMDD_HHMMSS）")
    parser.add_argument("--parent", default=None, help="录制的父目录（默认: ~/racecar/path_records/）")
    parser.add_argument("--topics", default=None, help="录制的话题，逗号分隔")
    parser.add_argument("--all", action="store_true", help="录制所有话题")
    parser.add_argument("--duration", type=float, default=None, help="单轮最长录制时长（秒）")
    parser.add_argument("--max-size", type=int, default=500, help="单个 bag 文件最大体积 MB")
    parser.add_argument("--compress", action="store_true", help="启用 zstd 压缩")
    parser.add_argument("--no-save", action="store_true", help="预览模式")
    return parser.parse_args()


def main():
    args = parse_args()

    session_name = args.dir or format_session_dirname()
    parent_dir = args.parent or os.path.join(
        os.path.expanduser("~"), "racecar", "path_records"
    )

    if args.all:
        record_topics = []
        record_all = True
        topic_display = "所有话题 (-a)"
    elif args.topics:
        record_topics = [t.strip() for t in args.topics.split(",") if t.strip()]
        record_all = False
        topic_display = " ".join(record_topics)
    else:
        record_topics = RosbagRecorder.DEFAULT_TOPICS
        record_all = False
        topic_display = " ".join(record_topics)

    save_dir = make_session_dir(parent_dir, session_name) if not args.no_save else None

    # 启动横幅
    print("=" * 60)
    print("📦  rosbag 录制器 — rclpy 订阅触发")
    print("   与 plan_listener.py 互补共存")
    if save_dir:
        print(f"   💾 录制目录: {save_dir}/")
    print(f"   📋 录制话题: {topic_display}")
    print(f"   🎯 触发方式: 订阅导航动作状态，收到导航目标自动录制")
    print(f"   ⏳ 待机中...")
    if args.compress:
        print("   🔒 压缩: zstd")
    print("=" * 60)

    # 预览模式
    if args.no_save:
        rclpy.init()
        node = NavStatusListener(recorder=None, dry_run=True)
        try:
            rclpy.spin(node)
        except KeyboardInterrupt:
            pass
        except rclpy.executors.ExternalShutdownException:
            pass
        finally:
            try:
                node.destroy_node()
                rclpy.shutdown()
            except (rclpy._rclpy_pybind11.RCLError, RuntimeError):
                pass
        return

    # 初始化 rclpy
    rclpy.init()

    # 创建录制管理器
    recorder = RosbagRecorder(
        save_dir=save_dir,
        topics=record_topics if not record_all else None,
        record_all=record_all,
        max_duration=args.duration,
        max_size_mb=args.max_size,
        enable_compress=args.compress,
    )

    # 创建监听节点
    node = NavStatusListener(recorder=recorder)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        log("👋 收到停止信号")
    except rclpy.executors.ExternalShutdownException:
        pass
    finally:
        recorder.cleanup()
        try:
            node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass
        log(f"✅ 录制器已退出")
        if save_dir:
            log(f"💾 文件保存在: {save_dir}/")


if __name__ == "__main__":
    main()
