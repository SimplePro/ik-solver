from robot import RobotArm
from ik import PseudoInverseSolver, DLSSolver, Target, PoseTarget, PositionTarget
from viewer import MujocoViewer

if __name__ == '__main__':
    xml_path = "./mujoco_menagerie/franka_emika_panda/scene.xml"
    panda_robot = RobotArm.from_mujoco(xml_path=xml_path, ee_body="hand")
    target = PositionTarget([0.3, 0.5, 1.0])

    result = panda_robot.solve(target)

    viewer = MujocoViewer(xml_path, panda_robot.joints_name)
    viewer.play(result.q_history, target)