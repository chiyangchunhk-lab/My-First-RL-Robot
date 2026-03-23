import gymnasium as gym
# 🌟 1. 换掉 PPO，请出 SAC
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
import time

print("🟢 1. 初始化倒立摆环境...")
env = gym.make("Pendulum-v1")

print("🧠 2. 召唤连续控制真神：SAC 大脑 (CPU 优化版)...")
model = SAC(
    "MlpPolicy",
    env,
    verbose=1,                # 🌟 必须改成 1！让它打印进度，不然太让人心慌了
    device="cpu",             # 🌟 明确告诉 PyTorch 只用 CPU，别去瞎找显卡浪费时间
    train_freq=(10, "step"),  # 🌟 减负核心：每在环境里走 10 步，才触发一次学习
    gradient_steps=2,         # 🌟 减负核心：每次学习只更新 2 次网络（默认是跟步数一样多）
    seed=42
)

print("🔥 3. SAC 极速炼丹中！(只需 1万5千步！预计耗时：15秒)")
start_time = time.time()
# 🌟 3. 步数暴降到 15000 步
model.learn(total_timesteps=60_000)
print(f"✅ 训练完成！耗时: {time.time() - start_time:.1f} 秒")

print("📊 4. 考试时间：评估它的真实水平...")
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=5)
print(f"🎯 平均得分: {mean_reward:.2f} +/- {std_reward:.2f}")

print("🎬 5. 放映时间：亲眼看看什么是绝对的稳健！")
test_env = gym.make("Pendulum-v1", render_mode="human")
obs, _ = test_env.reset()

for i in range(500):
    # SAC 的 predict 同样适用
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = test_env.step(action)
    test_env.render()
    time.sleep(0.02)

    if terminated or truncated:
        obs, _ = test_env.reset()

test_env.close()