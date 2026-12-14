import time
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import mujoco
import mujoco.viewer

from ik import Target, PositionTarget, PoseTarget, IKResult


@dataclass
class _Segment:
    """재생할 구간 하나 = 목표 하나를 찾아가는 과정."""
    qs: list                          # 반복마다의 관절 각도
    target: Target | None
    errors: list[float] | None = None
    success: bool | None = None       # None이면 성공 여부를 표시하지 않음


# 목표 구 색깔
_RED = [0.9, 0.2, 0.2, 0.7]           # 지금 찾는 목표
_GREEN = [0.2, 0.8, 0.3, 0.7]         # 도달한 목표
_GRAY = [0.6, 0.6, 0.6, 0.3]          # 아직 차례가 안 온 목표
_AXIS_COLORS = [[0.9, 0.2, 0.2, 1], [0.2, 0.8, 0.3, 1], [0.2, 0.4, 0.95, 1]]   # x, y, z 축


class MujocoViewer:
    """MuJoCo 창에 로봇 자세와 목표를 보여준다. 계산은 하지 않고 표시만 한다."""

    def __init__(self, xml_path: str, joint_names: list[str], fast: bool = False,
                 show_ui: bool = False, ee_body: str | None = None):
        """fast: 그림자·반사를 꺼서 렌더링을 가볍게 (GPU가 없는 WSL 등)
        show_ui: MuJoCo 좌우 메뉴 패널을 보일지
        ee_body: 주면 PoseTarget을 찾는 동안 손끝 좌표축도 그림 (목표 좌표축과 겹치면 성공)
        """
        self._show_ui = show_ui
        self._model = mujoco.MjModel.from_xml_path(xml_path)
        self._data = mujoco.MjData(self._model)
        self._ee_id = None if ee_body is None else self._model.body(ee_body).id
        # 관절 이름 → qpos 인덱스 (손가락 관절은 건드리지 않음)
        self._qpos_ids = [self._model.joint(name).qposadr[0] for name in joint_names]
        if fast:
            self._model.light_castshadow[:] = False
            self._model.mat_reflectance[:] = 0

    # ---- 공개 메서드 ----
    def show(self, q: npt.ArrayLike, target: Target | None = None) -> None:
        """한 자세를 보여주고, 창을 닫을 때까지 유지한다."""
        self.play([q], target)

    def play(self, q_history: list, target: Target | None = None, **kwargs) -> None:
        """자세 목록(q_history)을 재생한다. 화면에 글자는 띄우지 않는다."""
        self._play([_Segment([np.asarray(q, float) for q in q_history], target)], None, **kwargs)

    def play_result(self, result: IKResult, target: Target | None = None,
                    label: str | None = None, **kwargs) -> None:
        """IKResult 하나를 재생하면서 반복 횟수·오차·성공 여부를 화면에 표시한다."""
        self.play_results([result], [target], label, **kwargs)

    def play_results(self, results: list[IKResult], targets: list[Target],
                     label: str | None = None, **kwargs) -> None:
        """여러 목표를 차례로 찾아간 결과들을 이어서 재생한다.

        results[i]는 targets[i]를 푼 결과여야 한다.
        label: 화면 왼쪽 위에 띄울 이름 (예: solver 클래스 이름)
        kwargs: duration(구간당 재생 시간, None이면 반복 횟수에 비례),
                fps, hold(시작 전 멈춤), pause(구간 사이 멈춤)
        """
        if len(results) != len(targets):
            raise ValueError("results와 targets의 개수가 같아야 합니다.")
        segments = [_Segment([np.asarray(q, float) for q in r.q_history], t,
                             r.error_history, r.success)
                    for r, t in zip(results, targets)]
        self._play(segments, label, **kwargs)

    # ---- 내부용 ----
    def _play(self, segments: list[_Segment], label: str | None,
              duration: float | None = None, fps: float = 60,
              hold: float = 0.8, pause: float = 0.6) -> None:
        # 프레임 = (자세, 구간 번호, 반복 번호, 그 구간이 끝났는지)
        frames = [(segments[0].qs[0], 0, 0, False)] * round(hold * fps)
        for i, seg in enumerate(segments):
            n = len(seg.qs) - 1
            seconds = duration if duration is not None else float(np.clip(0.05 * n, 3.0, 8.0))
            frames += [(q, i, k, False) for q, k in self._interpolate(seg.qs, round(seconds * fps))]
            if i < len(segments) - 1:      # 다음 목표로 가기 전 잠깐 멈춤
                frames += [(seg.qs[-1], i, n, True)] * round(pause * fps)

        self._set_pose(frames[0][0])
        try:
            self._loop(segments, frames, label, fps)
        except KeyboardInterrupt:          # 터미널에서 Ctrl+C로 창 닫기
            pass

    def _loop(self, segments, frames, label, fps) -> None:
        with mujoco.viewer.launch_passive(self._model, self._data,
                                          show_left_ui=self._show_ui,
                                          show_right_ui=self._show_ui) as viewer:
            text = None                    # 지금 화면에 떠 있는 글자
            t0 = time.perf_counter()
            while True:
                if not viewer.is_running():
                    return
                start = time.perf_counter()
                # 흐른 시간으로 보여줄 프레임을 고름 → 렌더링이 느려도 재생 시간은 그대로
                idx = int((start - t0) * fps)
                if idx >= len(frames):
                    break
                q, i, k, finished = frames[idx]
                with viewer.lock():
                    self._set_pose(q)
                    self._draw_scene(viewer.user_scn, segments, i, finished)
                # 글자는 바뀔 때만 다시 띄움 (set_texts는 느리고, 내부에서 lock을 잡으므로 lock 밖에서 호출)
                new_text = self._info_text(label, segments, i, k, finished)
                if new_text != text:
                    self._show_text(viewer, new_text)
                    text = new_text
                viewer.sync()
                # 그리는 데 걸린 시간을 빼고 기다려서 일정한 속도 유지
                time.sleep(max(0.0, 1 / fps - (time.perf_counter() - start)))

            last = len(segments) - 1
            with viewer.lock():
                self._set_pose(frames[-1][0])    # 마지막 프레임을 건너뛰었어도 최종 자세로
                self._draw_scene(viewer.user_scn, segments, last, True)
            self._show_text(viewer, self._info_text(label, segments, last,
                                                    len(segments[last].qs) - 1, True))
            while viewer.is_running():
                viewer.sync()
                time.sleep(0.02)

    @staticmethod
    def _interpolate(qs: list, n_frames: int) -> list:
        """자세 목록 전체를 n_frames개 프레임으로 고르게 잇는다.

        각 프레임은 (자세, 그 프레임이 속한 반복 번호)이다.
        """
        if len(qs) == 1:
            return [(qs[0], 0)]
        n_frames = max(n_frames, 2)
        frames = []
        for f in range(n_frames):
            s = f / (n_frames - 1) * (len(qs) - 1)   # 반복 번호를 실수로 (0 ~ N)
            i = min(int(s), len(qs) - 2)
            t = s - i
            frames.append(((1 - t) * qs[i] + t * qs[i + 1], round(s)))
        return frames

    def _set_pose(self, q: npt.ArrayLike) -> None:
        self._data.qpos[self._qpos_ids] = q
        mujoco.mj_forward(self._model, self._data)   # 물리 진행 없이 자세만 반영

    @staticmethod
    def _info_text(label, segments, i, k, finished) -> tuple[str, str] | None:
        """화면 왼쪽 위에 띄울 (이름 열, 값 열). 띄울 것이 없으면 None."""
        seg = segments[i]
        if label is None and seg.errors is None:
            return None
        rows = []
        if label is not None:
            rows.append(("solver", label))
        if len(segments) > 1:
            rows.append(("target", f"{i + 1} / {len(segments)}"))
        rows.append(("iteration", f"{k} / {len(seg.qs) - 1}"))
        if seg.errors is not None:
            rows.append(("error", f"{seg.errors[k]:.2e}"))
        if finished and seg.success is not None:
            rows.append(("result", "SUCCESS" if seg.success else "FAILED"))
        names, values = zip(*rows)
        return "\n".join(names), "\n".join(values)

    @staticmethod
    def _show_text(viewer, text: tuple[str, str] | None) -> None:
        if text is not None:
            viewer.set_texts((mujoco.mjtFontScale.mjFONTSCALE_150,
                              mujoco.mjtGridPos.mjGRID_TOPLEFT, *text))

    def _draw_scene(self, scn: mujoco.MjvScene, segments, current: int, finished: bool) -> None:
        """모든 목표를 그리고, 지금 목표가 PoseTarget이면 손끝 좌표축도 그린다."""
        scn.ngeom = 0
        self._draw_targets(scn, segments, current, finished)
        if self._ee_id is not None and isinstance(segments[current].target, PoseTarget):
            pos = self._data.xpos[self._ee_id]
            R = self._data.xmat[self._ee_id].reshape(3, 3)
            for k in range(3):
                self._add_line(scn, pos, pos + 0.08 * R[:, k], _AXIS_COLORS[k], width=0.004)

    def _draw_targets(self, scn: mujoco.MjvScene, segments, current: int, finished: bool) -> None:
        """모든 목표를 그린다. 도달=초록, 지금 찾는 중=빨강, 남은 것=회색."""
        for j, seg in enumerate(segments):
            if j < current or (j == current and finished and seg.success):
                color = _GREEN
            elif j == current:
                color = _RED
            else:
                color = _GRAY
            self._draw_target(scn, seg.target, color)

    def _draw_target(self, scn: mujoco.MjvScene, target: Target | None, color) -> None:
        if not isinstance(target, (PositionTarget, PoseTarget)):
            return                                       # 위치가 없는 목표는 그리지 않음
        pos = np.asarray(target.position, dtype=float)
        self._add_sphere(scn, pos, radius=0.03, rgba=color)

        if isinstance(target, PoseTarget):               # 목표 자세의 좌표축도 그림
            for k in range(3):
                self._add_line(scn, pos, pos + 0.12 * target.rotation[:, k], _AXIS_COLORS[k])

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
