import gymnasium as gym
from stable_baselines3 import SAC
import time
import gymnasium_robotics

print("🟢 1. 跨入 3D 时代：载入 7 自由度 Fetch 机械臂...")
# 🌟 修改点 1：使用官方推荐的新驼峰命名法，并加上版本号 v2
# 🌟 最新版终极召唤术：把 Dense 变成参数！
env = gym.make("FetchPush-v4", reward_type="dense")

print("🧠 2. 召唤能看懂“字典”的超级大脑...")
# 🌟 修改点 2：极其关键！把 "MlpPolicy" 换成 "MultiInputPolicy"！
# 因为环境现在吐出的是包含 observation 和 goal 的字典，老规矩不顶用了！
model = SAC(
    "MultiInputPolicy",
    env,
    verbose=1,
    device="cpu",
    ent_coef=0.1,  # 依然保留一点野性
    seed=42
)

print("🔥 3. 3D 空间试错空间极大，开始漫长的炼丹 (先跑 5 万步看看效果)...")
model.learn(total_timesteps=50_000)

print("💾 训练完成！保存 3D 大脑...")
model.save("sac_fetch_push")

print("🎬 4. 验收成果：3D 推箱子实况！")
# 🌟 同样地，把奖励类型和渲染模式一起传进去
test_env = gym.make("FetchPush-v4", reward_type="dense", render_mode="human")
obs, _ = test_env.reset()

for i in range(1000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    test_env.render()
    time.sleep(0.02)

    if terminated or truncated:
        obs, _ = test_env.reset()

test_env.close()