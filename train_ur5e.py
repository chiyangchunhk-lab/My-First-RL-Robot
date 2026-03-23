import os
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import mujoco
import mujoco.viewer
import time
from stable_baselines3 import PPO


class UR5eEnv(gym.Env):
    def __init__(self):
        super().__init__()

        # 1. 精准加载官方的 UR5e 模型
        current_dir = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(current_dir, "mujoco_menagerie", "universal_robots_ur5e", "scene.xml")
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # 2. 升维：6 个电机，PPO 输出范围 [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(6,), dtype=np.float32)

        # 3. 升维：观察空间包含 6 个角度 + 6 个角速度 = 12 个浮点数
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(12,), dtype=np.float32)

        self.last_action = np.zeros(6)

        # 🎯 设定目标姿态：“眼镜蛇”抬起动作的 6 个关节弧度
        # 底座不动，大臂往后仰，小臂往前探，手腕平举
        self.target_qpos = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])

    def reset(self, seed=None):
        mujoco.mj_resetData(self.model, self.data)

        # 打破平衡：在目标姿态附近，给 6 个关节都加上随机的初始抖动
        self.data.qpos[:6] = self.target_qpos + np.random.uniform(-0.2, 0.2, size=6)

        self.last_action = np.zeros(6)
        return self._get_obs(), {}

    def step(self, action):
        # ⚡ 工业力矩放大！把 [-1, 1] 的 AI 信号放大 50 倍，变成真实电机的扭矩
        scaled_action = action * 50.0
        self.data.ctrl[:6] = scaled_action

        mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        current_qpos = obs[0:6]
        current_qvel = obs[6:12]

        # 🧠 六维度的奖励函数
        # 1. 距离惩罚：当前 6 个关节角度，与目标角度的差距总和
        distance_penalty = np.sum(np.abs(current_qpos - self.target_qpos))

        # 2. 速度惩罚：所有关节的转速越快越扣分（鼓励停稳）
        velocity_penalty = np.sum(np.abs(current_qvel)) * 0.1

        # 3. 发抖惩罚：6 个电机的电流突变都要被扣分
        jitter_penalty = np.sum(np.abs(action - self.last_action)) * 0.5

        reward = -distance_penalty - velocity_penalty - jitter_penalty
        self.last_action = action

        done = False
        if self.data.time > 4.0:  # 每次尝试坚持 4 秒
            done = True

        return obs, reward, done, False, {}

    def _get_obs(self):
        # 拼装 12 维数据：前 6 个是角度，后 6 个是速度
        return np.concatenate([self.data.qpos[:6], self.data.qvel[:6]]).astype(np.float32)


if __name__ == "__main__":
    env = UR5eEnv()

    print("==================================================")
    print("🧠 正在进行 6 轴工业臂的高维矩阵推演 (可能需要 1-2 分钟)...")
    print("==================================================")

    # 工业级的控制需要更多的试错次数，这里设定为 20 万步
    model = PPO("MlpPolicy", env, verbose=0)
    model.learn(total_timesteps=200000)
    model.save("ur5e_cobra_pose")
    print("✅ 20万次试错完成！高维肌肉记忆已固化。")

    # ==========================================
    # 验收开盲盒环节
    # ==========================================
    print("🚀 启动 3D 画面，请观看银色巨兽的舞动...")
    trained_model = PPO.load("ur5e_cobra_pose")
    obs, _ = env.reset()

    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            # 拿出最强实力展示
            action, _states = trained_model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)

            viewer.sync()
            time.sleep(0.01)

            if done:
                obs, _ = env.reset()