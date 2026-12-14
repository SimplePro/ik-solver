from robot import RobotArm
from ik import DLSSolver, PositionTarget, PoseTarget
from viewer import MujocoViewer

DOWN = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]   # gripper pointing down

if __name__ == '__main__':
    xml_path, ee_body = "./mujoco_menagerie/franka_fr3/scene.xml", "fr3_link7"
    # xml_path, ee_body = "./mujoco_menagerie/universal_robots_ur5e/scene.xml", "wrist_3_link"

    robot = RobotArm.from_mujoco(xml_path=xml_path, ee_body=ee_body)
    robot.solver = DLSSolver()

    targets = [
        PositionTarget([0.3, 0.5, 0.4]),
        PoseTarget([0.5, 0.0, 0.4], DOWN),
        PositionTarget([0.5, 0.0, 0.7]),
        PoseTarget([0.5, -0.3, 0.4], DOWN),
    ]
    results = [robot.solve(t) for t in targets]
    print(type(robot.solver).__name__, [r.iterations for r in results],
          "success" if all(r.success for r in results) else "FAILED")

    viewer = MujocoViewer(xml_path, robot.joints_name, fast=True, ee_body=ee_body)
    viewer.play_results(results, targets, label=type(robot.solver).__name__, duration=3)