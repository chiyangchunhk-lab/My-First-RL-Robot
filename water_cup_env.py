import gymnasium as gym
import numpy as np


class WaterCupEnv(gym.Env):
    def __init__(self):
        super().__init__()
        # 初始化上一帧的动作和速度，用于计算“急刹车”
        self.last_action = np.zeros(3)
        self.last_velocity = np.zeros(3)

    def step(self, action):
        """
        机械臂执行一次动作后的物理反馈
        """
        # 1. 让物理引擎执行这个动作推演一帧（比如 0.01 秒）
        # physics_engine.step(action)

        # 2. 从物理引擎读取最新的传感器数据
        gripper_force = 12.0  # 假设当前夹爪压力是 12 N
        cup_z_axis = [0.1, 0, 0.99]  # 假设杯口当前的朝向向量（[0,0,1]是完美朝上）
        current_velocity = [0.5, 0.1, 0]  # 假设当前的移动速度

        # ==========================================
        # 核心战场：计算你刚才提出的 3 大约束奖励 (Reward)
        # ==========================================
        reward = 0.0
        done = False

        # 约束 1：杯子不能碎 (力控阈值)
        # 如果力气大于 10N，疯狂扣分并结束回合
        if gripper_force > 10.0:
            reward -= 500.0
            done = True
            print("失败：杯子被捏碎了！")
        else:
            reward += 10.0  # 力量刚好，给小奖励

        # 约束 2：杯口方向不能偏离 (姿态惩罚)
        # 计算当前杯口向量与完美朝上向量 [0,0,1] 的点乘。越接近 1 越完美。
        perfect_up_vector = np.array([0, 0, 1])
        tilt_alignment = np.dot(cup_z_axis, perfect_up_vector)

        if tilt_alignment < 0.95:  # 倾斜角太大了
            reward -= (1.0 - tilt_alignment) * 100

            # 约束 3：水不能洒 (平滑度与加速度惩罚)
        # 加速度 = 当前速度 - 上一帧速度。如果速度突变（急跳度极大），狠狠扣分
        acceleration = np.linalg.norm(np.array(current_velocity) - self.last_velocity)

        if acceleration > 0.5:  # 出现了急刹车或猛起步
            reward -= acceleration * 50

        # 还要惩罚电机输出指令的剧烈抖动（保护硬件）
        action_jerk = np.linalg.norm(action - self.last_action)
        reward -= action_jerk * 10

        # 更新上一帧的数据，留给下一次循环使用
        self.last_action = action
        self.last_velocity = current_velocity

        # 获取最新的状态数据，传给 AI 大脑
        observation = self._get_obs()

        return observation, reward, done, False, {}

    def _get_obs(self):
        """
        真正的观测值：把物理世界的坐标和状态，打包喂给神经网络
        """
        # 1. 本体感觉 (Proprioception)：机械臂自己当前什么姿势？
        # 假设是 3 自由度机械臂，获取 3 个关节的当前角度 (弧度)
        joint_angles = self.physics_engine.get_joint_angles()
        # 获取 3 个关节当前的角速度
        joint_velocities = self.physics_engine.get_joint_velocities()

        # 2. 空间感知：手抓到哪了？
        # 获取夹爪的末端三维坐标 [x, y, z]
        gripper_pos = self.physics_engine.get_gripper_position()

        # 3. 目标感知：杯子在哪？
        # 获取杯子的三维坐标 [x, y, z]
        cup_pos = self.physics_engine.get_cup_position()

        # 4. 相对特征 (Feature Engineering)：这是让 AI 学得更快的秘诀
        # 直接告诉它夹爪距离杯子还有多远的三维向量
        relative_pos = cup_pos - gripper_pos

        # 5. 核心：将所有维度的数据拼接成一个一维浮点数数组
        observation = np.concatenate([
            joint_angles,  # 3 个数
            joint_velocities,  # 3 个数
            gripper_pos,  # 3 个数
            relative_pos  # 3 个数
        ]).astype(np.float32)

        # 最终返回的是一个长度为 12 的精确一维数组
        return observation


from stable_baselines3 import PPO

# 1. 实例化你刚才亲手打造的“游乐场”（包含不碎、不歪、不洒的规则）
env = WaterCupEnv()

# 2. 召唤 AI 大脑（PPO 算法），并把它和你的环境绑定！
# "MlpPolicy" 意味着我们要用一个多层感知机（简单的神经网络）来当它的大脑
model = PPO("MlpPolicy", env, verbose=1)

print("🚀 开始训练！机器人在虚拟宇宙中开始试错...")

# 3. 核心魔法：让它在虚拟世界里疯狂试错 10 万次！
model.learn(total_timesteps=100000)

# 4. 修炼完成！把训练好的神经网络权重（它的肌肉记忆）保存下来
model.save("robot_cup_brain")

print("✅ 训练完成，大脑已保存！")