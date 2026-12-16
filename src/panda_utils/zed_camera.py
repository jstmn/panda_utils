"""Grab rectified stereo pairs (and optionally depth) from ZED cameras with the ZED Python SDK (pyzed), no ROS.

Adapted from Mpc-4-Manipulation's src/mpcm/hardware/zed_camera.py. Needs ZED SDK 5.6 (CUDA 12) in /usr/local/zed and
the matching pyzed wheel, which is not on PyPI (README, Installation). Import this module only where a camera is opened.

Settings follow the ZED ROS wrapper config the rig used before (~/Desktop/ros2_ws/zed_tools/launch_all.sh), so K
matches what extrinsics were calibrated with: GRAB_FPS, self-calibration on, no flip. Both images are rectified (the
wrapper's rgb/image_rect_color is the left one), K is the rectified left camera's, and stamp_ns is the image timestamp
(TIME_REFERENCE.IMAGE: host wall clock, ns since the Unix epoch), as the wrapper stamped its headers. Left and right come
from one grab, so they always share a stamp. Depth, when enabled (`depth_mode`, a ZED_DEPTH_MODES name), is the ZED's
own, registered to the left image, as uint16 millimetres with invalid pixels 0. Default NEURAL, as the ROS wrapper used;
SDK 5 deprecates PERFORMANCE, QUALITY and ULTRA.

A ZED camera can be opened by one process at a time, so the ZED ROS wrapper must not be running
(`bash scripts/stop_zed.sh`).

A camera read alongside other work (teleop, a control loop) is grabbed in its own process: ZedGrabberProcess, which
shares only its newest frame through shared memory, so grabbing (and depth) never competes with the caller for the GIL.
(pyzed 4.2's grab() held the GIL while waiting for a frame, which first motivated this; 5.6 releases it.)
"""

from __future__ import annotations

import multiprocessing as mp
import queue
import signal
import time
import traceback
from dataclasses import dataclass

import numpy as np
import pyzed.sl as sl

GRAB_FPS = 30
ZED_DEPTH_MODES = ("NEURAL_LIGHT", "NEURAL", "NEURAL_PLUS", "PERFORMANCE", "QUALITY", "ULTRA")
DEFAULT_DEPTH_MODE = "NEURAL"
# Image size (height, width) of each ZED grab resolution
ZED_RESOLUTIONS = {"HD2K": (1242, 2208), "HD1080": (1080, 1920), "HD720": (720, 1280), "VGA": (376, 672)}
GRABBER_OPEN_TIMEOUT_S = 30.0
GRABBER_FRAME_TIMEOUT_S = 5.0
GRABBER_STOP_TIMEOUT_S = 5.0


@dataclass(frozen=True)
class ZedSpec:
    serial: int
    model: sl.MODEL


# Serials from ~/Desktop/ros2_ws/zed_tools/launch_all.sh's spec()
ZED_CAMERAS = {
    "zed": ZedSpec(serial=18838, model=sl.MODEL.ZED),
    "zed2i": ZedSpec(serial=33386243, model=sl.MODEL.ZED2i),
    "zedm": ZedSpec(serial=15137730, model=sl.MODEL.ZED_M),
}


@dataclass(frozen=True)
class StereoFrame:
    """One grab of a ZED camera."""

    camera: str
    stamp_ns: int
    left_rgb: np.ndarray
    """(H, W, 3) uint8 RGB, rectified."""
    right_rgb: np.ndarray
    """(H, W, 3) uint8 RGB, rectified onto the left image's rows."""
    depth_mm: np.ndarray | None
    """(H, W) uint16 millimetres registered to left_rgb (0 = invalid); None when the camera was opened without depth."""


@dataclass(frozen=True)
class ZedCalibration:
    K: np.ndarray
    """(3, 3) rectified left camera matrix, from the ZED SDK's calibration."""
    baseline_m: float
    """Distance between the rectified cameras."""
    camera_info: dict[str, dict]
    """ROS CameraInfo fields of the rectified images, keyed left, right (and depth_noisy with depth). Rectified, so no
    distortion; right's p[3] = -fx * baseline (ROS stereo convention)."""


def _camera_info_dict(width: int, height: int, cam, tx: float) -> dict:
    """ROS sensor_msgs/CameraInfo fields (as panda_utils wrote them from the ROS wrapper) for a rectified camera."""
    fx, fy, cx, cy = float(cam.fx), float(cam.fy), float(cam.cx), float(cam.cy)
    return {
        "height": height,
        "width": width,
        "distortion_model": "plumb_bob",
        "d": [0.0] * 5,
        "k": [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0],
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [fx, 0.0, cx, tx, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
        "binning_x": 0,
        "binning_y": 0,
        "roi": {"x_offset": 0, "y_offset": 0, "height": 0, "width": 0, "do_rectify": False},
    }


def depth_m_to_mm(depth_m: np.ndarray) -> np.ndarray:
    """float32 metres (NaN / inf where invalid) -> uint16 millimetres (0 where invalid)."""
    depth_m = np.nan_to_num(depth_m, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(depth_m * 1000.0, 0, np.iinfo(np.uint16).max).astype(np.uint16)


class ZedCamera:
    """One opened ZED camera, at `resolution` (a ZED_RESOLUTIONS name, e.g. VGA or HD720). `grab` blocks until the
    camera's next frame (GRAB_FPS) and returns it. Use it directly only in a process that does nothing else time
    critical (see the module docstring); otherwise use ZedGrabberProcess."""

    def __init__(self, camera: str, resolution: str, depth_mode: str | None = None):
        assert camera in ZED_CAMERAS, f"unknown camera {camera!r}; known: {tuple(ZED_CAMERAS)}"
        assert resolution in ZED_RESOLUTIONS, f"unknown resolution {resolution!r}; known: {tuple(ZED_RESOLUTIONS)}"
        assert depth_mode is None or depth_mode in ZED_DEPTH_MODES, f"unknown depth mode {depth_mode!r}"
        grab_resolution = getattr(sl.RESOLUTION, resolution)
        spec = ZED_CAMERAS[camera]
        self.camera = camera
        self.depth = depth_mode is not None
        self._zed = sl.Camera()
        init = sl.InitParameters()
        init.set_from_serial_number(spec.serial)
        init.camera_resolution = grab_resolution
        init.camera_fps = GRAB_FPS
        init.camera_image_flip = sl.FLIP_MODE.OFF
        init.camera_disable_self_calib = False
        init.depth_mode = getattr(sl.DEPTH_MODE, depth_mode) if self.depth else sl.DEPTH_MODE.NONE
        init.coordinate_units = sl.UNIT.METER
        status = self._zed.open(init)
        assert status == sl.ERROR_CODE.SUCCESS, (
            f"{camera} (serial {spec.serial}): open failed: {status}. Is it plugged in, and does another process hold "
            "it? The ZED ROS wrapper does: stop it with `bash scripts/stop_zed.sh`."
        )
        info = self._zed.get_camera_information()
        assert info.camera_model == spec.model, f"{camera}: serial {spec.serial} is a {info.camera_model}"
        config = info.camera_configuration
        width, height = config.resolution.width, config.resolution.height
        assert (height, width) == ZED_RESOLUTIONS[resolution], (
            f"{camera}: opened at {width}x{height}, expected {resolution} "
            f"{ZED_RESOLUTIONS[resolution][1]}x{ZED_RESOLUTIONS[resolution][0]}"
        )
        assert config.fps == GRAB_FPS, f"{camera}: opened at {config.fps} fps, expected {GRAB_FPS}"
        calibration = config.calibration_parameters
        left, right = calibration.left_cam, calibration.right_cam
        baseline_m = float(calibration.get_camera_baseline())
        assert 0.0 < baseline_m < 1.0, f"{camera}: baseline {baseline_m} m; is coordinate_units METER?"
        camera_info = {
            "left": _camera_info_dict(width, height, left, 0.0),
            "right": _camera_info_dict(width, height, right, -float(right.fx) * baseline_m),
        }
        if self.depth:
            camera_info["depth_noisy"] = camera_info["left"]
        self.calibration = ZedCalibration(
            K=np.array([[left.fx, 0.0, left.cx], [0.0, left.fy, left.cy], [0.0, 0.0, 1.0]], dtype=np.float64),
            baseline_m=baseline_m,
            camera_info=camera_info,
        )
        self._runtime = sl.RuntimeParameters()
        self._left, self._right, self._depth = sl.Mat(), sl.Mat(), sl.Mat()
        print(
            f"{camera}: opened serial {spec.serial} at {width}x{height} {GRAB_FPS} fps, "
            f"baseline {baseline_m * 100:.2f} cm, depth {depth_mode or 'off'}",
            flush=True,
        )

    def close(self) -> None:
        """Release the camera, so another process can open it."""
        self._zed.close()

    def grab(self) -> StereoFrame:
        status = self._zed.grab(self._runtime)
        assert status == sl.ERROR_CODE.SUCCESS, f"{self.camera}: grab failed: {status}"
        for mat, view in ((self._left, sl.VIEW.LEFT), (self._right, sl.VIEW.RIGHT)):
            status = self._zed.retrieve_image(mat, view)
            assert status == sl.ERROR_CODE.SUCCESS, f"{self.camera}: retrieve_image({view}) failed: {status}"
        depth_mm = None
        if self.depth:
            status = self._zed.retrieve_measure(self._depth, sl.MEASURE.DEPTH)
            assert status == sl.ERROR_CODE.SUCCESS, f"{self.camera}: retrieve_measure(DEPTH) failed: {status}"
            depth_mm = depth_m_to_mm(self._depth.get_data())
        stamp_ns = self._zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
        # get_data() views the Mat's memory, which the next retrieve overwrites; the BGRA -> RGB indexing copies.
        return StereoFrame(
            camera=self.camera,
            stamp_ns=int(stamp_ns),
            left_rgb=self._left.get_data()[:, :, [2, 1, 0]],
            right_rgb=self._right.get_data()[:, :, [2, 1, 0]],
            depth_mm=depth_mm,
        )


def _frame_views(buffer, height: int, width: int, depth: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """(left, right, depth) numpy views onto a grabber's shared frame buffer."""
    raw = np.frombuffer(buffer, dtype=np.uint8)
    n_rgb = height * width * 3
    left = raw[:n_rgb].reshape(height, width, 3)
    right = raw[n_rgb : 2 * n_rgb].reshape(height, width, 3)
    depth_view = raw[2 * n_rgb :].view(np.uint16).reshape(height, width) if depth else None
    return left, right, depth_view


def _run_grabber(camera, resolution, depth_mode, buffer, lock, stamp_ns, messages, stop) -> None:
    """The grabber process: open the camera, report its calibration (or the error) on `messages`, then copy every grab
    into `buffer` / `stamp_ns` under `lock` until `stop` is set."""
    # Ctrl-C goes to the whole process group; the parent stops this process itself, through `stop`.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        zed = ZedCamera(camera, resolution, depth_mode)
    except BaseException:  # noqa: BLE001 - reported to the parent, which raises it
        messages.put(("error", traceback.format_exc()))
        return
    messages.put(("ok", zed.calibration))
    left, right, depth_view = _frame_views(buffer, *ZED_RESOLUTIONS[resolution], depth_mode is not None)
    try:
        while not stop.is_set():
            frame = zed.grab()
            with lock:
                left[:] = frame.left_rgb
                right[:] = frame.right_rgb
                if depth_view is not None:
                    depth_view[:] = frame.depth_mm
                stamp_ns.value = frame.stamp_ns
    finally:
        zed.close()


class ZedGrabberProcess:
    """A ZED camera grabbed in its own process, keeping its newest frame for `newest()`. The constructor returns once
    the camera is open and its first frame has arrived. Open several cameras one after another (as constructing them
    in turn does): the ZED SDK locks a file while it opens a camera, and parallel opens can fail."""

    def __init__(self, camera: str, resolution: str, depth_mode: str | None = None):
        assert camera in ZED_CAMERAS, f"unknown camera {camera!r}; known: {tuple(ZED_CAMERAS)}"
        assert resolution in ZED_RESOLUTIONS, f"unknown resolution {resolution!r}; known: {tuple(ZED_RESOLUTIONS)}"
        assert depth_mode is None or depth_mode in ZED_DEPTH_MODES, f"unknown depth mode {depth_mode!r}"
        self.camera = camera
        self.resolution = resolution
        self.depth = depth = depth_mode is not None
        height, width = ZED_RESOLUTIONS[resolution]
        # spawn, not fork: a forked child would inherit the parent's threads and any CUDA state
        ctx = mp.get_context("spawn")
        size = height * width * 3 * 2 + (height * width * 2 if depth else 0)
        self._buffer = ctx.RawArray("B", size)
        self._lock = ctx.Lock()
        self._stamp_ns = ctx.RawValue("q", 0)
        self._stop = ctx.Event()
        messages = ctx.Queue()
        self._process = ctx.Process(
            target=_run_grabber,
            args=(camera, resolution, depth_mode, self._buffer, self._lock, self._stamp_ns, messages, self._stop),
            name=f"zed_grabber_{camera}",
            daemon=True,
        )
        self._process.start()
        self._views = _frame_views(self._buffer, height, width, depth)
        try:
            kind, payload = messages.get(timeout=GRABBER_OPEN_TIMEOUT_S)
        except queue.Empty:
            self.close()
            raise RuntimeError(f"{camera}: not open within {GRABBER_OPEN_TIMEOUT_S:g} s") from None
        if kind == "error":
            self.close()
            raise RuntimeError(f"{camera}: the grabber process could not open the camera:\n{payload}")
        self.calibration: ZedCalibration = payload
        t_end = time.monotonic() + GRABBER_FRAME_TIMEOUT_S
        while self._stamp_ns.value == 0:
            self._assert_alive()
            if time.monotonic() > t_end:
                self.close()
                raise RuntimeError(f"{camera}: no frame within {GRABBER_FRAME_TIMEOUT_S:g} s of opening")
            time.sleep(0.01)

    def _assert_alive(self) -> None:
        assert self._process.is_alive(), (
            f"{self._process.name} exited with code {self._process.exitcode}; its traceback is printed above"
        )

    def newest(self, max_age_ms: float | None = None) -> StereoFrame:
        """A copy of the newest frame; with `max_age_ms`, it must be at most that old (host wall clock)."""
        self._assert_alive()
        left, right, depth = self._views
        with self._lock:
            stamp_ns = self._stamp_ns.value
            frame = StereoFrame(
                camera=self.camera,
                stamp_ns=stamp_ns,
                left_rgb=left.copy(),
                right_rgb=right.copy(),
                depth_mm=None if depth is None else depth.copy(),
            )
        if max_age_ms is not None:
            age_ms = (time.time_ns() - stamp_ns) / 1e6
            assert age_ms <= max_age_ms, f"the newest {self.camera} frame is {age_ms:.0f} ms old (limit {max_age_ms:g})"
        return frame

    def close(self) -> None:
        """Stop the grabber process, which releases the camera as it exits."""
        self._stop.set()
        self._process.join(GRABBER_STOP_TIMEOUT_S)
        if self._process.is_alive():
            self._process.terminate()
            self._process.join()
