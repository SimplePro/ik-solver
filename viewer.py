import time

import numpy as np
import numpy.typing as npt
import mujoco
import mujoco.viewer

from ik import Target


class MujocoViewer:
    """MuJoCo 창에 로봇 자세와 목표를 보여준다. 계산은 하지 않고 표시만 한다."""

    def __init__(self, xml_path: str, joint_names: list[str], fast: bool = False):
        self._model = mujoco.MjModel.from_xml_path(xml_path)
        self._data = mujoco.MjData(self._model)
        # 관절 이름 → qpos 인덱스 (손가락 관절은 건드리지 않음)
        self._qpos_ids = [self._model.joint(name).qposadr[0] for name in joint_names]
        if fast:   # GPU가 없는 환경(WSL 등)에서 렌더링 부담을 줄임
            self._model.light_castshadow[:] = False
            self._model.mat_reflectance[:] = 0

    def show(self, q: npt.ArrayLike, target: Target | None = None) -> None:
        """한 자세를 보여주고, 창을 닫을 때까지 유지한다."""
        self.play([q], target)

    def play(self, q_history: list, target: Target | None = None,
             seconds_per_step: float = 0.4, fps: float = 60, hold: float = 0.8) -> None:
        """IK 과정(q_history)을 부드럽게 재생하고, 마지막 자세를 창을 닫을 때까지 유지한다.

        seconds_per_step: IK 반복 한 번을 몇 초에 걸쳐 보여줄지
        hold: 시작 자세를 움직이기 전에 보여주는 시간(초)
        """
        frames = self._interpolate(q_history, max(1, round(seconds_per_step * fps)))
        frames = [frames[0]] * round(hold * fps) + frames

        self._set_pose(frames[0])
        with mujoco.viewer.launch_passive(self._model, self._data) as viewer:
            with viewer.lock():
                self._draw_target(viewer.user_scn, target)

            for q in frames:
                if not viewer.is_running():
                    return
                start = time.perf_counter()
                with viewer.lock():
                    self._set_pose(q)
                viewer.sync()
                # 그리는 데 걸린 시간을 빼고 기다려서 일정한 속도 유지
                time.sleep(max(0.0, 1 / fps - (time.perf_counter() - start)))

            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)

    # ---- 내부용 ----
    @staticmethod
    def _interpolate(q_history: list, n: int) -> list:
        """연속한 두 자세 사이를 n개 프레임으로 부드럽게 잇는다 (smoothstep)."""
        qs = [np.asarray(q, dtype=float) for q in q_history]
        frames = [qs[0]]
        for a, b in zip(qs, qs[1:]):
            for k in range(1, n + 1):
                t = k / n
                t = t * t * (3 - 2 * t)        # 출발과 도착에서 천천히
                frames.append((1 - t) * a + t * b)
        return frames

    def _set_pose(self, q: npt.ArrayLike) -> None:
        self._data.qpos[self._qpos_ids] = q
        mujoco.mj_forward(self._model, self._data)   # 물리 진행 없이 자세만 반영

    def _draw_target(self, scn: mujoco.MjvScene, target: Target | None) -> None:
        scn.ngeom = 0
        if target is None:
            return
        pos = np.asarray(target.position, dtype=float)
        self._add_sphere(scn, pos, radius=0.03, rgba=[0.9, 0.2, 0.2, 0.6])

        R = getattr(target, "rotation", None)          # PoseTarget이면 목표 좌표축도 그림
        if R is not None:
            colors = [[0.9, 0.2, 0.2, 1], [0.2, 0.8, 0.3, 1], [0.2, 0.4, 0.95, 1]]
            for k in range(3):
                self._add_line(scn, pos, pos + 0.12 * R[:, k], colors[k])

    @staticmethod
    def _add_sphere(scn, pos, radius, rgba) -> None:
        mujoco.mjv_initGeom(
            scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([radius, 0, 0]), pos, np.eye(3).flatten(), np.array(rgba, np.float32),
        )
        scn.ngeom += 1

    @staticmethod
    def _add_line(scn, start, end, rgba, width=0.006) -> None:
        geom = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(
            geom, mujoco.mjtGeom.mjGEOM_CAPSULE,
            np.zeros(3), np.zeros(3), np.eye(3).flatten(), np.array(rgba, np.float32),
        )
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_CAPSULE, width, start, end)
        scn.ngeom += 1