import os
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

# ==========================================
# 1. 物理环境 XML (带 TCP Site)
# ==========================================
full_xml = """
<mujoco model="ur5e_rl_grasping_xyz">
    <include file="ur5e.xml"/>
    <option timestep="0.002" integrator="RK4" gravity="0 0 -9.81" solver="Newton" cone="elliptic" impratio="10"/>
    <default>
        <geom condim="6" friction="2 0.05 0.0001" solref="0.01 1" solimp="0.9 0.95 0.001" margin="0.002"/>
    </default>
    <worldbody>
        <light pos="0 0 2" dir="0 0 -1" directional="true"/>
        <geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>

        <body name="gripper_base" pos="0 0.3 0.4">
            <freejoint/> 
            <geom type="cylinder" pos="0 0 0.025" size="0.03 0.025" mass="0.1" rgba="0.1 0.1 0.1 1"/>
            <geom type="box" pos="0 0 0.05" size="0.02 0.06 0.01" mass="0.2" rgba="0.2 0.2 0.2 1"/>

            <site name="tcp" pos="0 0 0.12" size="0.01" rgba="0 1 0 0.5"/>

            <body name="left_finger" pos="0 0.05 0.06">
                <joint name="left_finger_joint" type="slide" axis="0 1 0" range="-0.04 0" limited="true" damping="2"/>
                <geom name="left_finger_geom" type="box" pos="0 0 0.06" size="0.015 0.01 0.06" mass="0.1" rgba="0.3 0.3 0.3 1"/>
            </body>
            <body name="right_finger" pos="0 -0.05 0.06">
                <joint name="right_finger_joint" type="slide" axis="0 -1 0" range="-0.04 0" limited="true" damping="2"/>
                <geom name="right_finger_geom" type="box" pos="0 0 0.06" size="0.015 0.01 0.06" mass="0.1" rgba="0.3 0.3 0.3 1"/>
            </body>
        </body>

        <body name="cup" pos="10 10 10">
            <freejoint/> 
            <inertial pos="0 0 0" mass="0.1" diaginertia="0.0001 0.0001 0.0001"/>
            <geom name="cup_geom" type="cylinder" size="0.025 0.06" rgba="0.8 0.2 0.2 1"/>
        </body>
    </worldbody>

    <equality>
        <weld body1="wrist_3_link" body2="gripper_base" relpose="0 0 0 0.707 0 0 -0.707" solref="0.005 1"/>
    </equality>

    <actuator>
        <position name="left_finger_act" joint="left_finger_joint" kp="1000" forcerange="-50 50" ctrlrange="-0.04 0"/>
        <position name="right_finger_act" joint="right_finger_joint" kp="1000" forcerange="-50 50" ctrlrange="-0.04 0"/>
    </actuator>
</mujoco>
"""


# ==========================================
# 2. 强化学习环境定义
# ==========================================
class UR5eXYZGraspEnv(gym.Env):
    def __init__(self):
        super(UR5eXYZGraspEnv, self).__init__()

        current_dir = os.path.dirname(os.path.abspath(__file__))
        ur5e_dir = os.path.join(current_dir, "mujoco_menagerie", "universal_robots_ur5e")
        original_cwd = os.getcwd()
        os.chdir(ur5e_dir)
        try:
            self.model = mujoco.MjModel.from_xml_string(full_xml)
        finally:
            os.chdir(original_cwd)

        self.data = mujoco.MjData(self.model)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        # 观测空间：6(臂) + 2(爪) + 3(TCP位置) + 3(杯子位置) = 14维
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(14,), dtype=np.float32)

        self.default_arm_pose = np.array([-1.57, -1.57, 1.57, -1.57, -1.57, 0.0])
        self.max_steps = 300
        self.current_step = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        mujoco.mj_resetData(self.model, self.data)

        # 🌟 修改 1：先设置为没有任何噪声的绝对完美姿态
        self.data.qpos[:6] = self.default_arm_pose
        mujoco.mj_kinematics(self.model, self.data)

        # 在完美状态下，记录此时 tcp 的旋转矩阵
        tcp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.init_tcp_xmat = self.data.site_xmat[tcp_id].copy()

        # 记录完之后，再加入随机扰动，增加 AI 训练难度
        self.data.qpos[:6] += np.random.uniform(-0.05, 0.05, 6)
        self.data.ctrl[:6] = self.data.qpos[:6]

        mujoco.mj_kinematics(self.model, self.data)

        wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")
        gripper_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_base")
        gripper_jnt_id = self.model.body_jntadr[gripper_id]
        gripper_qpos_adr = self.model.jnt_qposadr[gripper_jnt_id]
        self.data.qpos[gripper_qpos_adr: gripper_qpos_adr + 3] = self.data.xpos[wrist_id]

        cup_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cup")
        cup_jnt_id = self.model.body_jntadr[cup_id]
        cup_qpos_adr = self.model.jnt_qposadr[cup_jnt_id]

        random_x = np.random.uniform(-0.1, 0.1)
        random_y = np.random.uniform(0.4, 0.6)
        self.data.qpos[cup_qpos_adr: cup_qpos_adr + 3] = [random_x, random_y, 0.05]

        mujoco.mj_forward(self.model, self.data)

        # 🌟 新增：记住 TCP 初始的完美姿态（旋转矩阵）
        tcp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        self.init_tcp_xmat = self.data.site_xmat[tcp_id].copy()

        return self._get_obs(), {}

    def _get_obs(self):
        arm_qpos = self.data.qpos[:6]
        gripper_qpos = self.data.qpos[6:8]

        # 🌟 核心修改：获取 TCP 的绝对坐标，而不是基座
        tcp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        tcp_pos = self.data.site_xpos[tcp_id]

        cup_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cup")
        cup_pos = self.data.xpos[cup_id]

        return np.concatenate([arm_qpos, gripper_qpos, tcp_pos, cup_pos]).astype(np.float32)

    def step(self, action):
        self.current_step += 1

        dx = action[:3] * 0.01

        # 1. 获取手腕的雅可比
        wrist_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "wrist_3_link")
        jacp_wrist = np.zeros((3, self.model.nv))
        jacr_wrist = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp_wrist, jacr_wrist, wrist_id)

        J_p_w = jacp_wrist[:, :6]
        J_r_w = jacr_wrist[:, :6]

        # 2. 伴随变换：平移雅可比到 TCP
        tcp_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        wrist_pos = self.data.xpos[wrist_id]
        tcp_pos = self.data.site_xpos[tcp_id]
        r = tcp_pos - wrist_pos

        def skew(v):
            return np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])

        J_p = J_p_w - skew(r) @ J_r_w
        J_r = J_r_w

        # 3. 计算姿态误差
        quat_curr = np.zeros(4)
        quat_target = np.zeros(4)
        mujoco.mju_mat2Quat(quat_curr, self.data.site_xmat[tcp_id])
        mujoco.mju_mat2Quat(quat_target, self.init_tcp_xmat)

        rot_err = np.zeros(3)
        mujoco.mju_subQuat(rot_err, quat_target, quat_curr)

        # 💉 镇定剂一：降低姿态修正的急躁程度 (从 0.05 降到 0.02)
        drot = rot_err * 0.02

        # ==========================================
        # 🌟 核心魔法：平滑的 6D 融合控制
        # ==========================================
        # 直接把位置和姿态拼成 6 维
        J_6d = np.vstack([J_p, J_r])
        twist_6d = np.concatenate([dx, drot])

        # 💉 镇定剂二：加大阻尼 (lambda_sq 从 0.01 加到 0.05)，允许微小误差换取绝对平滑
        lambda_sq = 0.05
        J_T = J_6d.T
        dq = J_T @ np.linalg.inv(J_6d @ J_T + lambda_sq * np.eye(6)) @ twist_6d

        # 💉 镇定剂三：物理限速器！绝不允许单步关节瞬间抽搐超过 0.1 弧度
        dq = np.clip(dq, -0.1, 0.1)

        self.data.ctrl[:6] += dq

        # ===== 下面的夹爪控制 mapped_grip 和 reward 计算保持不变 =====
        grip_cmd = np.clip(action[3], -1.0, 1.0)
        # ===== 🌟 修改 2：极其符合人类直觉的夹爪映射 =====
        # action[3] 范围是 [-1.0, 1.0]
        # 真实夹爪范围是 [-0.04(闭合), 0.0(张开)]
        # 当 action=1.0 (期望张开) -> (1.0 - 1.0) * 0.02 = 0.0 (真张开了)
        # 当 action=-1.0 (期望闭合) -> (-1.0 - 1.0) * 0.02 = -0.04 (真闭合了)

        mapped_grip = (action[3] - 1.0) * 0.02
        mapped_grip = np.clip(mapped_grip, -0.04, 0.0)  # 上个双保险

        self.data.ctrl[6] = mapped_grip
        self.data.ctrl[7] = mapped_grip

        for _ in range(10):
            mujoco.mj_step(self.model, self.data)
        # ... 后续 reward 代码保持不变 ...

        # 获取状态与位置
        obs = self._get_obs()
        tcp_pos = obs[8:11]
        cup_pos = obs[11:14]

        # ==========================================
        # 🌟 核心奖励逻辑重构：分阶段引导
        # ==========================================
        reward = 0.0
        distance = np.linalg.norm(tcp_pos - cup_pos)

        # 基础惩罚：防止无意义的乱动“跳舞”
        reward -= 0.02 * np.sum(np.square(action[:3]))

        # 【阶段一：靠近】距离大于 5cm 时
        if distance > 0.05:
            reward += np.exp(-10.0 * distance)  # 距离越近，奖励按指数增加
            if action[3] > 0:  # 鼓励在这个阶段保持爪子张开
                reward += 0.1

        # 【阶段二：对齐与抓取】距离进入 5cm 以内
        else:
            reward += 2.0  # 完美对齐大奖
            if action[3] < 0:  # 对齐后开始收紧爪子
                reward += 1.0

                # 【阶段三：举高】只有对齐且收紧的情况下，才开始算高度奖励
                if cup_pos[2] > 0.06:
                    reward += 10.0 + (cup_pos[2] - 0.06) * 500.0

        # 判断回合结束
        terminated = False
        truncated = False

        if cup_pos[2] > 0.2:  # 成功抓起目标高度
            reward += 1000.0
            terminated = True

        if self.current_step >= self.max_steps:
            truncated = True

        return obs, float(reward), terminated, truncated, {}


# ==========================================
# 3. 环境本地单体测试 (随机动作验证)
# ==========================================
if __name__ == "__main__":
    print("🛠️ 正在进行环境独立测试 (随机动作提取)...")
    import time
    import mujoco.viewer

    env = UR5eXYZGraspEnv()
    obs, _ = env.reset()

    print("✅ 环境初始化成功！观测空间维度:", obs.shape)
    print("✅ 动作空间维度:", env.action_space.shape)

    # 开启 Viewer 看一下随机动作下环境会不会崩溃
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        for step in range(1000):
            if not viewer.is_running():
                break

            step_start = time.time()

            # 瞎动：从动作空间里随机抽一个动作
            action = env.action_space.sample()

            # 步进物理环境
            obs, reward, terminated, truncated, info = env.step(action)
            viewer.sync()

            if terminated or truncated:
                print(f"🔄 回合结束重置 (Terminated: {terminated}, Truncated: {truncated})")
                obs, _ = env.reset()

            # 保持大概的物理刷新率
            time_until_next_step = 0.02 - (time.time() - step_start)
            if time_until_next_step > 0:
                time.sleep(time_until_next_step)