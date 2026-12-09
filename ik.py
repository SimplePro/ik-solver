from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import numpy as np
import numpy.typing as npt

import geometry

class Target(ABC):

    @abstractmethod
    def error(self, T: geometry.ARRAY) -> geometry.ARRAY:
        pass

    @abstractmethod 
    def select_rows(self, J: geometry.ARRAY) -> geometry.ARRAY:
        pass

class PositionTarget(Target):
    def __init__(self, position: npt.ArrayLike):
        self._position = geometry.to_array(position, (3, ))
        self._position.flags.writeable = False

    @property
    def position(self) -> geometry.ARRAY:
        return self._position

    def error(self, T: geometry.ARRAY) -> geometry.ARRAY:
        return self.position - T[:3, 3]

    def select_rows(self, J: geometry.ARRAY) -> geometry.ARRAY:
        return J[:3]

class PoseTarget(Target):
    def __init__(self, position: npt.ArrayLike, rotation: npt.ArrayLike):
        self._position = geometry.to_array(position, (3, ))
        self._position.flags.writeable = False

        self._rotation = geometry.to_array(rotation, (3, 3))
        self._rotation.flags.writeable = False
    
    @property
    def position(self) -> geometry.ARRAY:
        return self._position
    
    @property
    def rotation(self) -> geometry.ARRAY:
        return self._rotation

    def error(self, T: geometry.ARRAY) -> geometry.ARRAY:
        return np.concatenate((
            self.position - T[:3, 3], 
            geometry.log_so3(self.rotation @ T[:3, :3].T
            )), axis=0)

    def select_rows(self, J: geometry.ARRAY) -> geometry.ARRAY:
        return J

@dataclass
class IKResult:
    q: geometry.ARRAY
    success: bool = False
    iterations: int = 0
    error_history: list[float] = field(default_factory=list)
    q_history: list[geometry.ARRAY] = field(default_factory=list)

class Solver(ABC):
    def __init__(self, max_iter=200, tol=1e-5, restarts=0, seed=None):
        self.max_iter = max_iter
        self.tol = tol
        self.restarts = restarts
        self.seed = seed
        self._rng = np.random.default_rng(self.seed)

    def solve(self, arm, target, q0=None) -> IKResult:
        q_start = arm.q if q0 is None else geometry.to_array(q0, (arm.dof,))

        result = self._run(arm, target, q_start)

        lo, hi = arm.limits[:, 0], arm.limits[:, 1]

        for i in range(self.restarts):
            if result.success:
                return result

            result = self._run(arm, target, self._rng.uniform(lo, hi))

        return result
    
    def _run(self, arm, target, q_start) -> IKResult:
        result = IKResult(q_start)

        q = q_start
        lo, hi = arm.limits[:, 0], arm.limits[:, 1]

        for i in range(self.max_iter):
            e = target.error(arm.fk(q))
            err = np.linalg.norm(e)

            result.error_history.append(err)
            result.q_history.append(q.copy())

            if err < self.tol:
                result.iterations = i
                result.q = q
                result.success = True
                return result
            
            J = target.select_rows(arm.jacobian(q))
            q = np.clip(q + self.compute_step(J, e), lo, hi)

        result.iterations = i
        result.q = q
        result.success = False
        return result


    @abstractmethod
    def compute_step(self, J, e) -> geometry.ARRAY:
        pass

class PseudoInverseSolver(Solver):
    def compute_step(self, J: geometry.ARRAY, e: geometry.ARRAY) -> geometry.ARRAY:
        return np.linalg.pinv(J) @ e

class DLSSolver(Solver):
    def __init__(self, damping=0.05, **kwargs):
        self.damping = damping
        super().__init__(**kwargs)
    
    def compute_step(self, J: geometry.ARRAY, e: geometry.ARRAY) -> geometry.ARRAY:
        return J.T @ np.linalg.solve(J@J.T + self.damping**2 * np.identity(J.shape[0], dtype=geometry.FLOAT), e)