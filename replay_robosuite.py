import gymnasium as gym
from stable_baselines3 import SAC
import time
import gymnasium_robotics

print("🔄 1. 搭建带全景玻璃的实况舞台 (Pusher-v5)...")
# 直接开启 human 渲染模式
env = gym.make("FetchPush-v4", render_mode="human")

print("🧠 2. 从硬盘唤醒沉睡的 AI 大脑...")
# 直接读取硬盘里的 zip 文件（不需要写 .zip 后缀，SB3 会自动找）
# 注意：这里用的是 SAC.load()，瞬间复活！
model = SAC.load("sac_fetch_push")

print("🎬 3. 放映开始！(按 Ctrl+C 随时退出)")
obs, _ = env.reset()

# 随便你循环多少次，想看多久看多久
for i in range(2000):
    # 🎯 极其关键：deterministic=True！
    # 告诉它：“考试了！收起你的好奇心，用你 15 万步学到的绝对最优解来操作！”
    action, _states = model.predict(obs, deterministic=True)

    # 机械臂执行动作
    obs, reward, terminated, truncated, info = env.step(action)
    env.render()

    # 控制播放帧率（太快了你会看不清它是怎么发力的）
    time.sleep(0.02)

    # 如果超时或者违规，重新摆放圆柱体再推一次
    if terminated or truncated:
        obs, _ = env.reset()

env.close()