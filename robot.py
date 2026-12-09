import numpy as np
import numpy.typing as npt

import geometry
from ik import Solver, DLSSolver, Target, IKResult

class Joint:

    def __init__(
        self,
        name: str,
        axis: npt.ArrayLike,
        pos: npt.ArrayLike,
        limit: npt.ArrayLike,
        parent: str | None
    ):
        """

        axis, pos: base coordinates, when all angle zero. (PoE)

        """
        self._axis = geometry.to_array(axis, (3, )) 

        if np.linalg.norm(self.axis) < 1e-9:
            raise ValueError("axis cannot be zero vector.")

        self._axis /= np.linalg.norm(self._axis) # normalize
        self._axis.flags.writeable = False

        self._pos = geometry.to_array(pos, (3, ))
        self._pos.flags.writeable = False

        self._limit = geometry.to_array(limit, (2, )) 
        if self.limit[0] >= self.limit[1]:
            raise ValueError("limit[0] must be less than limit[1]")
        self._limit.flags.writeable = False

        self._name = name
        self._parent = parent

        self.angle = float(np.clip(0.0, self.limit[0], self.limit[1]))

        self._screw = np.concatenate((self.axis, np.cross(self.pos, self.axis)))
        self._screw.flags.writeable = False

    @property
    def axis(self) -> geometry.ARRAY:
        return self._axis

    @property
    def pos(self) -> geometry.ARRAY:
        return self._pos

    @property
    def limit(self) -> geometry.ARRAY:
        return self._limit

    @property
    def name(self) -> str:
        return self._name

    @property
    def parent(self) -> str | None:
        return self._parent

    @property
    def screw(self) -> geometry.ARRAY:
        return self._screw

    @property
    def angle(self) -> float:
        return self._angle

    @angle.setter
    def angle(self, value: float):
        if value < self.limit[0] or value > self.limit[1]:
            raise ValueError(f"angle must be bigger than limit[0]({self.limit[0]}) and smaller than limit[1]({self.limit[1]})")
        
        self._angle = value


class RobotArm:

    def __init__(
        self,
        home_pose: npt.ArrayLike   
    ):

        self._M = geometry.to_array(home_pose, (4, 4))    
        self._M.flags.writeable = False

        self._joints: list[Joint] = []
        self._solver: Solver = DLSSolver()

    @property
    def M(self) -> geometry.ARRAY:
        return self._M

    @property
    def joints_name(self) -> list:
        return [joint.name for joint in self._joints]

    @property
    def solver(self) -> Solver:
        return self._solver
    
    @solver.setter
    def solver(self, value: Solver):
        if not isinstance(value, Solver):
            raise TypeError("value must be Solver type.")

        self._solver = value

    @property
    def dof(self) -> int:
        return len(self._joints)

    @property
    def limits(self) -> geometry.ARRAY:
        return np.array([joint.limit for joint in self._joints])

    @property
    def q(self) -> geometry.ARRAY:
        return np.array([joint.angle for joint in self._joints], dtype=geometry.FLOAT)

    @q.setter
    def q(self, angles: npt.ArrayLike):
        angles = geometry.to_array(angles, (self.dof, ))

        for i in range(len(self._joints)):
            self._joints[i].angle = angles[i]


    def add_joint(
        self,
        name: str,
        axis: npt.ArrayLike,
        pos: npt.ArrayLike,
        limit: npt.ArrayLike,
        parent=None
    ):

        if name in self.joints_name:
            raise ValueError(f"{name} is already added.")

        if len(self.joints_name) == 0:
            if parent != None:
                raise ValueError("first joint's parent must be None.")

        elif parent != self.joints_name[-1]:
            raise ValueError(f"{name}'s parent must be {self.joints_name[-1]}")

        self._joints.append(
            Joint(name, axis, pos, limit, parent)
        )

    def fk(self, q: npt.ArrayLike):
        q = geometry.to_array(q, (self.dof, ))
        T = np.identity(4, dtype=geometry.FLOAT)

        for joint, theta in zip(self._joints, q):
            T = np.matmul(T, geometry.exp_screw(joint.screw, theta))

        T = np.matmul(T, self.M)
        return T

    @classmethod
    def from_mujoco(cls, xml_path: str, ee_body: str, home_key: str | None = "home") -> "RobotArm":
        import mujoco   # MuJoCo는 여기서만 필요하므로 함수 안에서 import

        model = mujoco.MjModel.from_xml_path(xml_path)
        data = mujoco.MjData(model)
        data.qpos[:] = 0                    # 모든 각도 0 = 기준 자세
        mujoco.mj_forward(model, data)

        ee = data.body(ee_body)
        arm = cls(geometry.make_transform(ee.xmat.reshape(3, 3), ee.xpos))   # M

        parent = None
        qpos_ids = []
        for i in range(model.njnt):
            if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_HINGE:
                continue                    # 손가락(slide 관절) 등은 제외
            name = model.joint(i).name
            arm.add_joint(
                name,
                axis=data.joint(i).xaxis,   # 월드 기준 축 (로컬 axis 아님)
                pos=data.joint(i).xanchor,  # 월드 기준 축 위의 점
                limit=model.jnt_range[i],
                parent=parent,
            )
            parent = name
            qpos_ids.append(model.jnt_qposadr[i])

        if home_key is not None and model.nkey > 0:
            arm.q = model.key(home_key).qpos[qpos_ids]
        return arm

    def jacobian(self, q: npt.ArrayLike) -> geometry.ARRAY:
        q = geometry.to_array(q, (self.dof, ))
        J = np.zeros((6, self.dof), dtype=geometry.FLOAT)

        T = np.identity(4, dtype=geometry.FLOAT)

        w = []
        anchors = []

        for i, joint in enumerate(self._joints):
            R = T[:3, :3] # (3, 3)
            p = T[:3, 3] # (3, )
            w.append(R @ joint.axis)
            anchors.append(R @ joint.pos + p)

            T = T @ geometry.exp_screw(joint.screw, q[i])

        p_ee = (T @ self.M)[:3, 3]

        for i in range(self.dof):
            J[:3, i] = np.cross(w[i], p_ee - anchors[i])
            J[3:, i] = w[i]
        
        return J

    def solve(self, target: Target, q0=None) -> IKResult:
        result = self.solver.solve(self, target, q0)
        if result.success:
            self.q = result.q

        return result