import time
import numpy as np

import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("./mujoco_menagerie/franka_emika_panda/scene.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data) as viewer:
    t0 = time.time()
    while viewer.is_running():
        t = time.time() - t0
        data.qpos[0] = 0.8 * np.sin(t)
        mujoco.mj_forward(model, data)
        viewer.sync()
        time.sleep(model.opt.timestep)