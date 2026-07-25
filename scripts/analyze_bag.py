#!/usr/bin/env python3
"""
rosbag 导航性能分析脚本
使用 rosbags 0.11.x API 解析 ROS2 bag
"""

import sys
import math
import os
from pathlib import Path
from collections import Counter

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import get_typestore, Stores

# 全局类型存储
TS = get_typestore(Stores.ROS2_HUMBLE)


# ============================================================
# 1. 提取话题数据
# ============================================================

def extract_odometry(bag_path):
    """提取里程计轨迹"""
    trajectory = []
    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():
            if connection.topic == '/odom_combined':
                msg = TS.deserialize_cdr(rawdata, connection.msgtype)
                pos = msg.pose.pose.position
                orient = msg.pose.pose.orientation
                lin = msg.twist.twist.linear
                ang = msg.twist.twist.angular

                # 四元数 → yaw
                qx, qy, qz, qw = orient.x, orient.y, orient.z, orient.w
                siny_cosp = 2.0 * (qw * qz + qx * qy)
                cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
                yaw = math.atan2(siny_cosp, cosy_cosp)

                trajectory.append({
                    'stamp_nsec': timestamp,
                    'stamp_sec': timestamp / 1e9,
                    'x': pos.x,
                    'y': pos.y,
                    'vx': lin.x,
                    'vy': lin.y,
                    'wz': ang.z,
                    'yaw': yaw,
                })
    return trajectory


def get_bag_info(bag_path):
    """获取 bag 基本信息"""
    topic_counts = {}
    timestamps = []
    with Reader(bag_path) as reader:
        for conn, ts, raw in reader.messages():
            topic_counts[conn.topic] = topic_counts.get(conn.topic, 0) + 1
            timestamps.append(ts)
    duration_ns = max(timestamps) - min(timestamps) if len(timestamps) > 1 else 0
    return {
        'topic_counts': topic_counts,
        'total_messages': len(timestamps),
        'duration_ns': duration_ns,
        'duration_sec': round(duration_ns / 1e9, 1),
    }


# ============================================================
# 2. 计算轨迹特征
# ============================================================

def compute_trajectory_features(trajectory):
    """计算轨迹各项特征"""
    n = len(trajectory)
    if n < 2:
        return {'error': '轨迹点太少'}

    # 时间范围
    t_start = trajectory[0]['stamp_sec']
    t_end = trajectory[-1]['stamp_sec']
    duration = t_end - t_start

    # 逐点段距离、速度
    for i in range(1, n):
        dt = trajectory[i]['stamp_sec'] - trajectory[i-1]['stamp_sec']
        if dt > 0:
            dx = trajectory[i]['x'] - trajectory[i-1]['x']
            dy = trajectory[i]['y'] - trajectory[i-1]['y']
            trajectory[i]['seg_dist'] = math.hypot(dx, dy)
            trajectory[i]['seg_vel'] = trajectory[i]['seg_dist'] / dt
            trajectory[i]['dt'] = dt
        else:
            trajectory[i]['seg_dist'] = 0.0
            trajectory[i]['seg_vel'] = 0.0
            trajectory[i]['dt'] = 0

    # 跳过第一点（没有 seg_dist）
    traj = trajectory[1:]
    seg_dists = [p['seg_dist'] for p in traj]
    seg_vels = [p['seg_vel'] for p in traj]
    seg_dts = [p['dt'] for p in traj]

    total_length = sum(seg_dists)

    # 起点终点直线距离
    start_pt = trajectory[0]
    end_pt = trajectory[-1]
    straight_dist = math.hypot(
        end_pt['x'] - start_pt['x'],
        end_pt['y'] - start_pt['y']
    )
    detour_ratio = total_length / straight_dist if straight_dist > 0 else float('inf')

    # 速度统计
    vels = [abs(p['seg_vel']) for p in traj if p['seg_vel'] > 0.001]
    avg_vel = float(np.mean(vels)) if vels else 0.0
    max_vel = float(np.max(vels)) if vels else 0.0
    vel_std = float(np.std(vels)) if len(vels) > 2 else 0.0
    vel_cv = vel_std / avg_vel if avg_vel > 0.05 else 0.0

    # 角速度统计
    wz_abs = [abs(p['wz']) for p in trajectory]
    avg_wz = float(np.mean(wz_abs))
    max_wz = float(np.max(wz_abs))

    # 方向变化（曲折度）
    total_angle_change = 0.0
    sharp_turns = 0
    for i in range(2, n):
        dx1 = trajectory[i-1]['x'] - trajectory[i-2]['x']
        dy1 = trajectory[i-1]['y'] - trajectory[i-2]['y']
        dx2 = trajectory[i]['x'] - trajectory[i-1]['x']
        dy2 = trajectory[i]['y'] - trajectory[i-1]['y']
        angle1 = math.atan2(dy1, dx1)
        angle2 = math.atan2(dy2, dx2)
        d_angle = abs(angle2 - angle1)
        if d_angle > math.pi:
            d_angle = 2 * math.pi - d_angle
        total_angle_change += d_angle
        if math.degrees(d_angle) > 15:
            sharp_turns += 1

    # 零速停顿检测
    stops = 0
    in_stop = False
    for p in traj:
        if p['seg_vel'] < 0.01:
            if not in_stop:
                stops += 1
                in_stop = True
        else:
            in_stop = False

    # 采样率
    avg_dt = float(np.mean(seg_dts)) if seg_dts else 0
    sample_rate = 1.0 / avg_dt if avg_dt > 0 else 0

    return {
        'duration_sec': round(duration, 2),
        'sample_count': n,
        'sample_rate_hz': round(sample_rate, 1),
        'total_length_m': round(total_length, 3),
        'straight_dist_m': round(straight_dist, 3),
        'detour_ratio': round(detour_ratio, 3),
        'avg_velocity_mps': round(avg_vel, 3),
        'max_velocity_mps': round(max_vel, 3),
        'avg_angular_vel_radps': round(avg_wz, 3),
        'max_angular_vel_radps': round(max_wz, 3),
        'velocity_std_mps': round(vel_std, 3),
        'velocity_cv': round(vel_cv, 3),
        'total_angle_change_deg': round(math.degrees(total_angle_change), 1),
        'sharp_turn_count': sharp_turns,
        'stop_count': stops,
        'start_x': round(start_pt['x'], 3),
        'start_y': round(start_pt['y'], 3),
        'end_x': round(end_pt['x'], 3),
        'end_y': round(end_pt['y'], 3),
    }


# ============================================================
# 3. 轨迹异常检测
# ============================================================

def detect_anomalies(trajectory):
    """检测轨迹异常"""
    anomalies = []
    n = len(trajectory)

    # ① 位置跳跃（可能是定位漂移）
    for i in range(1, n):
        dt = trajectory[i]['stamp_sec'] - trajectory[i-1]['stamp_sec']
        if dt > 0:
            dx = trajectory[i]['x'] - trajectory[i-1]['x']
            dy = trajectory[i]['y'] - trajectory[i-1]['y']
            dist = math.hypot(dx, dy)
            speed = dist / dt
            if speed > 1.5:  # 瞬间速度 > 1.5m/s 算异常跳跃
                anomalies.append({
                    'type': 'position_jump',
                    'severity': 'high' if speed > 3.0 else 'medium',
                    'time_sec': round(trajectory[i]['stamp_sec'], 2),
                    'speed_mps': round(speed, 2),
                    'from': (round(trajectory[i-1]['x'], 2), round(trajectory[i-1]['y'], 2)),
                    'to': (round(trajectory[i]['x'], 2), round(trajectory[i]['y'], 2)),
                })

    # ② 速度突变
    for i in range(2, n):
        if 'seg_vel' in trajectory[i] and 'seg_vel' in trajectory[i-1]:
            dv = abs(trajectory[i]['seg_vel'] - trajectory[i-1]['seg_vel'])
            if dv > 0.5:
                anomalies.append({
                    'type': 'velocity_jerk',
                    'severity': 'medium',
                    'time_sec': round(trajectory[i]['stamp_sec'], 2),
                    'delta_v': round(dv, 2),
                })

    # ③ 原地旋转（高角速度 + 低线速度）
    for p in trajectory:
        if abs(p['wz']) > 0.3 and 'seg_vel' in p and p.get('seg_vel', 99) < 0.02:
            anomalies.append({
                'type': 'spin_in_place',
                'severity': 'low',
                'time_sec': round(p['stamp_sec'], 2),
                'wz': round(p['wz'], 2),
            })

    # 去重：同类型且时间相近的异常只保留第一条
    deduped = []
    seen_keys = set()
    for a in anomalies:
        key = f"{a['type']}_{round(a['time_sec'])}"
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(a)

    return deduped[:30]


# ============================================================
# 4. 综合诊断
# ============================================================

def diagnose(bag_info, features, anomalies):
    """综合诊断"""
    diagnoses = []
    suggestions = []

    # —— 曲折比 ——
    dr = features['detour_ratio']
    if dr == float('inf') or dr == 0:
        pass
    elif dr > 1.5:
        diagnoses.append(('❌', f"曲折比 {dr}x，路径明显绕远"))
        suggestions.append("🔧 增加 planner_server.GridBased.cost_penalty 代价惩罚系数")
    elif dr > 1.2:
        diagnoses.append(('⚠️', f"曲折比 {dr}x，轻微绕路"))
    else:
        diagnoses.append(('✅', f"曲折比 {dr}x，路径直接"))

    # —— 速度 ——
    if features['max_velocity_mps'] < 0.05:
        diagnoses.append(('❌', f"最大速度 {features['max_velocity_mps']}m/s，几乎未移动"))
    elif features['avg_velocity_mps'] < 0.1:
        diagnoses.append(('⚠️', f"平均速度 {features['avg_velocity_mps']}m/s，偏慢，建议检查 desired_linear_vel"))
        suggestions.append("🔧 增大 controller_server.FollowPath.desired_linear_vel")
    elif features['avg_velocity_mps'] < 0.3:
        diagnoses.append(('📊', f"平均速度 {features['avg_velocity_mps']}m/s，中低速行驶"))
    else:
        diagnoses.append(('✅', f"平均速度 {features['avg_velocity_mps']}m/s，速度正常"))

    # —— 速度波动 ——
    if features['velocity_cv'] > 1.0:
        diagnoses.append(('❌', f"速度变异系数 {features['velocity_cv']}，速度严重波动"))
        suggestions.append("🔧 调整 controller_server 的 max_linear_accel / max_linear_decel")
    elif features['velocity_cv'] > 0.6:
        diagnoses.append(('⚠️', f"速度变异系数 {features['velocity_cv']}，有速度波动"))

    # —— 急弯 ——
    if features['sharp_turn_count'] > 8:
        diagnoses.append(('⚠️', f"急弯 {features['sharp_turn_count']} 次，路径不够平滑"))
        suggestions.append("🔧 增大 lookahead_dist 或调整 smoothness_weight")
    elif features['sharp_turn_count'] > 3:
        diagnoses.append(('📊', f"急弯 {features['sharp_turn_count']} 次"))

    # —— 角速度 ——
    if features['max_angular_vel_radps'] > 2.0:
        diagnoses.append(('⚠️', f"最大角速度 {features['max_angular_vel_radps']}rad/s，转弯偏急"))

    # —— 异常 ——
    jump_count = len([a for a in anomalies if a['type'] == 'position_jump'])
    if jump_count > 0:
        diagnoses.append(('❌', f"检测到 {jump_count} 处位置跳跃（可能定位漂移）"))
        suggestions.append("🔧 检查 EKF 协方差参数或 AMCL 定位稳定性")

    spin_count = len([a for a in anomalies if a['type'] == 'spin_in_place'])
    if spin_count > 5:
        diagnoses.append(('⚠️', f"检测到 {spin_count} 次原地旋转"))

    # —— 缺话题提醒 ——
    missing = []
    if bag_info['topic_counts'].get('/plan', 0) == 0:
        missing.append('/plan')
    if bag_info['topic_counts'].get('/car_cmd_vel', 0) == 0:
        missing.append('/car_cmd_vel')
    if missing:
        diagnoses.append(('📊', f"缺少 {', '.join(missing)} 话题，部分分析跳过"))
        if '/plan' in missing:
            suggestions.append("📝 录制时确认已包含 /plan 话题以获得完整分析")

    return diagnoses, suggestions


# ============================================================
# 5. 主程序
# ============================================================

def format_table(rows, header=None):
    """简易表格格式化"""
    col_widths = []
    for row in rows:
        for i, cell in enumerate(row):
            while len(col_widths) <= i:
                col_widths.append(0)
            col_widths[i] = max(col_widths[i], len(str(cell)))
    lines = []
    if header:
        hdr = ' | '.join(h.ljust(col_widths[i]) for i, h in enumerate(header))
        lines.append(hdr)
        lines.append('-|-'.join('-' * col_widths[i] for i in range(len(col_widths))))
    for row in rows:
        lines.append(' | '.join(str(c).ljust(col_widths[i]) for i, c in enumerate(row)))
    return '\n'.join(lines)


def main(bag_path):
    # 获取绝对路径
    bag_path = str(Path(bag_path).resolve())
    print("═══════════════════════════════════════════")
    print(f" 🗺️  导航性能分析报告 (Rosbag)")
    print(f"    文件: {bag_path}")
    print("═══════════════════════════════════════════")

    # ===== Bag 基本信息 =====
    bag_info = get_bag_info(bag_path)
    print(f"\n📋 Bag 基本信息")
    print(f"  时长: {bag_info['duration_sec']}s")
    print(f"  消息总数: {bag_info['total_messages']}")
    for topic, count in sorted(bag_info['topic_counts'].items()):
        icon = '✅' if count > 0 else '⬜'
        print(f"  {icon} {topic}: {count} 条")

    # ===== 检测缺话题 =====
    missing_flag = False
    for t in ['/plan', '/car_cmd_vel', '/odom_combined']:
        if bag_info['topic_counts'].get(t, 0) == 0:
            if t == '/odom_combined':
                print("\n❌ 缺少核心话题 /odom_combined，无法分析")
                return
            print(f"\n⚠️ 缺少 {t} 话题，相关分析将跳过")
            missing_flag = True

    # ===== 提取数据 =====
    print(f"\n📡 提取数据...")
    trajectory = extract_odometry(bag_path)
    print(f"  /odom_combined: {len(trajectory)} 条消息 ✓")

    if len(trajectory) < 5:
        print("\n❌ 轨迹数据不足（<5条），无法分析")
        return

    # ===== 轨迹特征 =====
    features = compute_trajectory_features(trajectory)

    print(f"\n📊 实际轨迹分析")
    print(f"  轨迹点数:        {features['sample_count']}")
    print(f"  采样率:          {features['sample_rate_hz']} Hz")
    print(f"  时长:            {features['duration_sec']}s")
    print(f"  总行驶距离:      {features['total_length_m']} m")
    print(f"  起点:            ({features['start_x']:.3f}, {features['start_y']:.3f})")

    # 直线距离和曲折比
    if features['straight_dist_m'] > 0:
        print(f"  起点→终点直线:   {features['straight_dist_m']} m")
        print(f"  曲折比:          {features['detour_ratio']}x")
    else:
        print(f"  起点→终点直线:   0 m（起点终点重合）")

    print(f"  终点:            ({features['end_x']:.3f}, {features['end_y']:.3f})")

    # 速度
    print(f"\n📊 速度分析")
    print(f"  平均速度:      {features['avg_velocity_mps']} m/s")
    print(f"  最大速度:      {features['max_velocity_mps']} m/s")
    print(f"  速度标准差:    {features['velocity_std_mps']} m/s")
    print(f"  速度变异系数:  {features['velocity_cv']}")

    print(f"\n📊 转向分析")
    print(f"  平均角速度:      {features['avg_angular_vel_radps']} rad/s")
    print(f"  最大角速度:      {features['max_angular_vel_radps']} rad/s")
    print(f"  总方向变化:      {features['total_angle_change_deg']}°")
    print(f"  急弯次数(>15°): {features['sharp_turn_count']}")
    print(f"  停等次数:        {features['stop_count']}")

    # ===== 异常检测 =====
    anomalies = detect_anomalies(trajectory)

    if anomalies:
        print(f"\n⚠️ 异常检测（共 {len(anomalies)} 条）")
        atypes = Counter(a['type'] for a in anomalies)
        type_names = {
            'position_jump': '位置跳跃',
            'velocity_jerk': '速度突变',
            'spin_in_place': '原地旋转',
        }
        for atype, count in atypes.most_common():
            print(f"  {type_names.get(atype, atype)}: {count} 处")
        # 显示前几条
        print("  详情（前5条）：")
        for a in anomalies[:5]:
            if a['type'] == 'position_jump':
                print(f"    ⚡ t={a['time_sec']:.1f}s  跳跃 {a['speed_mps']}m/s  {a['from']}→{a['to']}")
            elif a['type'] == 'velocity_jerk':
                print(f"    ⚡ t={a['time_sec']:.1f}s  速度突变 Δv={a['delta_v']}m/s")
            elif a['type'] == 'spin_in_place':
                print(f"    🔄 t={a['time_sec']:.1f}s  原地旋转 ωz={a['wz']}rad/s")
    else:
        print(f"\n✅ 未检测到明显异常")

    # ===== 综合诊断 =====
    diagnoses, suggestions = diagnose(bag_info, features, anomalies)

    print(f"\n🔍 诊断结论")
    for level, msg in diagnoses:
        print(f"  {level} {msg}")

    if suggestions:
        print(f"\n🔧 调参建议（按优先级）")
        for i, s in enumerate(suggestions, 1):
            print(f"  {i}. {s}")

    # ===== 话题缺失备注 =====
    if missing_flag:
        print(f"\n📝 备注")
        print(f"  缺少 /plan 话题：跳过路径质量分析和跟踪误差分析")
        print(f"  缺少 /car_cmd_vel 话题：跳过速度指令响应分析")
        print(f"  下次录制建议包含以上话题以获得完整分析")

    print("\n═══════════════════════════════════════════")


if __name__ == '__main__':
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        print("用法: python analyze_bag.py <bag_path>")
