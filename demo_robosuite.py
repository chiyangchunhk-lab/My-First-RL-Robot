import os
import robosuite as suite
from robosuite.wrappers import GymWrapper
from stable_baselines3 import PPO

if __name__ == "__main__":
    print("🤖 正在初始化 Robosuite 工业级训练环境...")

    # 1. 创建原生 Robosuite 环境
    # ⚠️ 注意：训练时我们把 has_renderer 设为 False，这样能在后台光速演算！
    raw_env = suite.make(
        env_name="Lift",
        robots="UR5e",
        gripper_types="default",
        has_renderer=False,  # 训练时不显示画面，速度提升百倍
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,  # 🌟 开启内置的“完美分阶段奖励 (Dense Reward)”
        control_freq=20,
    )

    # 2. 转换器魔法：把 Robosuite 变成 SB3 认识的 Gym 环境
    # 我们告诉它：把机械臂自身的本体感觉 (proprio-state) 和杯子的状态 (object-state) 提取出来给 AI 看
    env = GymWrapper(
        raw_env,
        keys=["robot0_proprio-state", "object-state"]
    )

    print("🧠 环境包装完成！正在初始化 PPO 大脑...")

    # 3. 准备 Tensorboard 监控
    log_dir = "./robosuite_tensorboard/"
    os.makedirs(log_dir, exist_ok=True)

    # 4. 创建 PPO 模型
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log=log_dir
    )

    print("🔥 开始降维打击！这次有顶级物理控制器的加持，它很快就能学会！")

    # 开始训练！因为有优秀的内置奖励，跑个 20万步 应该就有明显效果了
    model.learn(
        total_timesteps=200_000,
        tb_log_name="PPO_Robosuite_Run"
    )

    # 保存模型
    model.save("ur5e_robosuite_brain")
    print("✅ 训练完成，模型已保存！")