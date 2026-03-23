import numpy as np
import robosuite as suite
from robosuite.wrappers import GymWrapper
from stable_baselines3 import PPO

if __name__ == "__main__":
    print("🤖 初始化带有 3D 渲染的 Robosuite 环境...")

    # 1. 创建原生环境 (🌟 核心区别：开启画面)
    raw_env = suite.make(
        env_name="Lift",
        robots="UR5e",
        gripper_types="default",
        has_renderer=True,  # 这里必须是 True 才能看到画面
        has_offscreen_renderer=False,
        use_camera_obs=False,
        reward_shaping=True,
        control_freq=20,
    )

    # 2. 必须用和训练时一模一样的 Wrapper 包装，否则脑子会不认识眼睛看到的东西
    env = GymWrapper(
        raw_env,
        keys=["robot0_proprio-state", "object-state"]
    )

    print("🧠 正在加载训练好的 PPO 大脑...")
    # 3. 加载模型 (注意这里的名字要和你训练脚本里 save 的名字对上)
    model_path = "ur5e_robosuite_brain"
    try:
        model = PPO.load(model_path)
        print("✅ 大脑加载成功！")
    except Exception as e:
        print(f"❌ 找不到模型文件，请确认训练是否已经生成了 {model_path}.zip")
        exit()

    print("🎬 Action！开始回放...")

    # 4. 连续回放 5 局看看效果
    for episode in range(5):
        print(f"🔄 第 {episode + 1} 局开始！")

        # 兼容处理不同的 gym 版本重置返回值
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]

        done = False

        while not done:
            # 让大脑思考动作 (deterministic=True 保证它拿出最优解)
            action, _states = model.predict(obs, deterministic=True)

            # 执行动作
            step_result = env.step(action)

            # 兼容处理不同的 gym 版本步进返回值
            if len(step_result) == 4:
                obs, reward, done, info = step_result
            else:
                obs, reward, terminated, truncated, info = step_result
                done = terminated or truncated

            # 刷新画面
            env.render()