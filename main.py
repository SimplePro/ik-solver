from robot import RobotArm
from ik import PseudoInverseSolver, DLSSolver, Target, PoseTarget, PositionTarget
from viewer import MujocoViewer

if __name__ == '__main__':
    xml_path = "./mujoco_menagerie/franka_emika_panda/scene.xml"
    panda_robot = RobotArm.from_mujoco(xml_path=xml_path, ee_body="hand")
    targets = [
        PositionTarget([0.3, 0.6, 0.4]),
        PositionTarget([0.5, 0.0, 0.8]),
        PositionTarget([0.3, -0.6, 0.4])
    ]

    panda_robot.solver = DLSSolver()
    results = [panda_robot.solve(t) for t in targets]

    viewer = MujocoViewer(xml_path, panda_robot.joints_name, fast=True)
    viewer.play_results(results, targets, label="DLSSolver")