import mujoco
import mujoco.viewer
import time

# 1. 用 XML 定义我们的三维物理世界 (加入了 actuator 电机！)
world_xml = """
<mujoco>
  <compiler angle="degree"/> 
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>

    <geom type="plane" size="1 1 0.1" rgba="0.9 0.9 0.9 1"/> 

    <body pos="0.5 0 0.5"> 
      <freejoint/> 
      <geom type="cylinder" size="0.05 0.1" mass="0.2" rgba="0.2 0.5 0.8 1"/>
    </body>

    <body pos="0 0 0.1">
      <geom type="cylinder" size="0.08 0.05" rgba="0.1 0.1 0.1 1"/>

      <body pos="0 0 0.05">
        <joint name="shoulder_joint" type="hinge" axis="0 1 0"/>
        <geom type="capsule" size="0.04 0.3" pos="0 0 0.3" rgba="0.8 0.2 0.2 1"/>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="shoulder_motor" joint="shoulder_joint" ctrlrange="-10 10"/>
  </actuator>
  </mujoco>
"""

# 2. 把 XML 字符串编译成底层 C++ 的物理模型
model = mujoco.MjModel.from_xml_string(world_xml)
data = mujoco.MjData(model)

# 3. 召唤 3D 可视化窗口！
print("🚀 启动 3D 仿真环境...")
with mujoco.viewer.launch_passive(model, data) as viewer:
    # 物理时间的主循环
    while viewer.is_running():
        # 给第 0 号电机（我们刚装上的 shoulder_motor）通上 2.0 牛顿米的力气！
        # 此时 data.ctrl[0] 就有合法位置了
        data.ctrl[0] = 2.0

        # 让时间往前推演
        mujoco.mj_step(model, data)

        # 渲染画面
        viewer.sync()

        # 放慢速度
        time.sleep(0.01)