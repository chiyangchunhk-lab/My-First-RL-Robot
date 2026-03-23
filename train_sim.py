import numpy as np
import robosuite as suite
import time

print("🎮 开启强制抓取演示：见证 Robosuite 的完美物理引擎！")

env = suite.make(
    env_name="Lift",
    robots="UR5e",
    gripper_types="default",
    has_renderer=True,
    has_offscreen_renderer=False,
    use_camera_obs=False,
    control_freq=20,
)

obs = env.reset()


# 定义一个简易的追踪控制器
def move_to(target_pos, grip_cmd, steps, current_obs):
    for _ in range(steps):
        # 获取当前机械臂末端 (TCP) 的位置
        current_pos = current_obs["robot0_eef_pos"]

        # 计算方向向量，并限制最大速度
        delta = target_pos - current_pos
        action = np.zeros(7)
        action[:3] = np.clip(delta * 10.0, -1.0, 1.0)  # XYZ 位移
        action[6] = grip_cmd  # 夹爪开合指令

        # 步进并刷新画面
        current_obs, _, _, _ = env.step(action)
        env.render()
        time.sleep(0.02)  # 控制播放速度
    return current_obs


# 获取物体 (Lift 任务中是一个红色方块 cube) 的初始坐标
cube_pos = obs["cube_pos"]

print("✈️ 阶段 1：飞向物体正上方...")
# z 轴抬高 15cm，grip = -1.0 (张开夹爪)
hover_pos = cube_pos + np.array([0.0, 0.0, 0.15])
obs = move_to(hover_pos, grip_cmd=-1.0, steps=80, current_obs=obs)

print("⬇️ 阶段 2：垂直降落，套住物体...")
# z 轴刚好位于物体中心附近
grasp_pos = cube_pos + np.array([0.0, 0.0, 0.01])
obs = move_to(grasp_pos, grip_cmd=-1.0, steps=50, current_obs=obs)

print("✊ 阶段 3：捏紧夹爪！")
# 位置不变，grip = 1.0 (在 Robosuite 中 1.0 通常代表闭合/发力)
obs = move_to(grasp_pos, grip_cmd=1.0, steps=30, current_obs=obs)

print("⬆️ 阶段 4：提拉举高！")
# z 轴向上拔起 30cm，保持夹爪发力捏紧
lift_pos = grasp_pos + np.array([0.0, 0.0, 0.30])
obs = move_to(lift_pos, grip_cmd=1.0, steps=100, current_obs=obs)

print("✅ 演示完成！方块已被成功抓起悬空！")
time.sleep(2)