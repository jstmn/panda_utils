"""Teleoperated demonstration logging with ZED cameras, read with the ZED SDK (pyzed). No ROS.

SpaceMouse teleop of the Panda (deoxys), with every ZED grabbed in its own process
(panda_utils.zed_camera.ZedGrabberProcess). Each demo is written in real2sim-toolkit's ManiSkill-style `obs/` stereo
layout (see ZedDataCollector.save): every camera is recorded as a rectified left/right RGB pair plus, unless disabled,
the ZED's own depth.

Notes:
  * Cameras are opened here, by serial (panda_utils.zed_camera.ZED_CAMERAS), at --zed_resolution and 30 fps, so the
    ZED ROS wrapper must NOT be running: it holds the cameras. Stop it with `bash scripts/stop_zed.sh`.
  * Depth is the ZED's own (--zed-depth-mode, default NEURAL), as uint16 millimetres. Needs ZED SDK 5.6 and its
    pyzed wheel (README, Installation).
  * Gripper is optional (--no-gripper). NOTE: this rig DOES have a Franka Hand -- verified
    2026-09-06, gripper-interface runs on the NUC and FrankaInterface.last_gripper_q reads
    0.0804 (fully open). Do NOT pass --no-gripper here: it drops the finger columns, and
    the Square task needs the grasp signal. The flag exists for a genuinely bare flange.
  * Does not import panda_utils.utils / .constants: both pull in ROS 1 (rospy) and open3d
    and are unimportable here. The few helpers needed are inlined below.

Robot must already be running on the NUC (see README_SETUP.md).

Usage:
    conda activate panda_utils

    python scripts/log_demonstration.py \
        --output_dir ~/Desktop/data/zed_demos --description raise_cube \
        --recording_rate_hz 15.0 --camera_ids zed zed2i zedm --zed_resolution VGA --no-depth --show-camera-feed

    python scripts/log_demonstration.py \
        --output_dir ~/Desktop/data/MPC_oct15 --description LiftPegUpright \
        --recording_rate_hz 15.0 --camera_ids zed2i zedm --zed_resolution VGA --no-depth-cameras zedm
"""

from __future__ import annotations

import argparse
import json
import os
import select
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

import cv2
import h5py
import numpy as np
from termcolor import cprint

from deoxys.experimental.motion_utils import reset_joints_to
from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse

from panda_utils.zed_camera import (
    DEFAULT_DEPTH_MODE, ZED_CAMERAS, ZED_DEPTH_MODES, ZED_RESOLUTIONS, ZedGrabberProcess,
)

# panda_utils.constants pulls in ROS 1; fall back to the measured values for this rig's
# SpaceNavigator (046d:c626). Keep in sync with panda_utils/constants.py.
try:
    from panda_utils.constants import SPACE_MOUSE_PRODUCT_ID, SPACE_MOUSE_VENDOR_ID
except Exception:  # noqa: BLE001 - any import error means the ROS 1 chain is unavailable
    SPACE_MOUSE_VENDOR_ID = 1133   # 0x046D
    SPACE_MOUSE_PRODUCT_ID = 50726  # 0xC626

CONTROLLER_TYPE = "OSC_POSE"

RESET_JOINT_POSITIONS = [0.09162008, -0.19826458, -0.01990020, -2.47322699, -0.01307074, 2.30396583, 0.84809397]

# Timing. One timestamp per sample per stream, aligned with obs/qpos. Two kinds of clock, and
# only timestamps on the same clock can be compared:
#   obs/sensor_data/<cam>/**timestamp_ms               host wall clock, float64 ms since the Unix epoch
#   obs/robot_arm_ns, obs/robot_gripper_ns             Franka's own clocks, int64 ns since they booted
# Internally everything is kept as int64 ns (time.time_ns(), ZED image stamps) until save().
# Human-readable start/end times are written in LOCAL_TZ, which handles PST/PDT itself.
LOCAL_TZ = ZoneInfo("America/Los_Angeles")
HOST_CLOCK = "host wall clock, ns since Unix epoch"
ROBOT_ARM_CLOCK = ("Franka controller (libfranka RobotState::time), ns since controller boot, "
                   "1 ms resolution. Only comparable with itself.")
ROBOT_GRIPPER_CLOCK = ("Franka gripper (libfranka GripperState::time), ns since gripper boot, "
                       "1 ms resolution. Only comparable with itself.")

MONTAGE_EVERY = 10  # save the preview montage PNG for every Nth sample only
TELEOP_HZ = 50.0


def ns_to_local_str(ns: int) -> str:
    """1792534323123456789 -> '2026-10-20T15:12:03.123-07:00 PDT'."""
    t = datetime.fromtimestamp(ns // 1_000_000_000, LOCAL_TZ).replace(microsecond=(ns // 1000) % 1_000_000)
    return f"{t.isoformat(timespec='milliseconds')} {t.tzname()}"


def stream_stats(stamps_ns: np.ndarray, sample_ns: np.ndarray | None = None) -> dict:
    """Rate / gap / repeat summary of one stream's per-sample timestamps.

    A repeat is the same message recorded on two consecutive samples (the logger takes the
    latest frame each tick and so outruns a slow stream). Age is how old the recorded message
    was when it was sampled, so is only computed for streams on the host clock.
    """
    gaps_ms = np.diff(stamps_ns) / 1e6
    span_s = (stamps_ns[-1] - stamps_ns[0]) / 1e9
    n_unique = len(np.unique(stamps_ns))
    stats = {
        "n": int(len(stamps_ns)),
        "rate_hz": round((n_unique - 1) / span_s, 2) if span_s > 0 else None,
        "max_gap_ms": round(float(gaps_ms.max()), 1) if len(gaps_ms) else None,
        "repeats": int((gaps_ms == 0).sum()),
    }
    if sample_ns is not None:
        age_ms = (sample_ns - stamps_ns) / 1e6
        stats["mean_age_ms"] = round(float(age_ms.mean()), 1)
        stats["max_age_ms"] = round(float(age_ms.max()), 1)
    return stats


FEED_WINDOW = "camera feed"


def combined_bgr(images: list[np.ndarray], camera_ids: list[str]) -> np.ndarray | None:
    """Labelled side-by-side BGR montage. `images` are RGB, one per camera."""
    if not images:
        return None
    target_h = min(img.shape[0] for img in images)
    panels = []
    for img, cam_id in zip(images, camera_ids):
        scale = target_h / img.shape[0]
        panel = cv2.resize(img, (int(img.shape[1] * scale), target_h))
        panel = cv2.cvtColor(panel, cv2.COLOR_RGB2BGR)
        cv2.putText(panel, cam_id, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
        panels.append(panel)
    return np.hstack(panels)


def save_combined_rgbs(images: list[np.ndarray], camera_ids: list[str], out_path: Path) -> None:
    """Write a labelled side-by-side montage of one timestep's RGB frames.

    Local reimplementation of panda_utils.utils.save_combined_rgbs (that module imports rospy).
    """
    montage = combined_bgr(images, camera_ids)
    if montage is not None:
        cv2.imwrite(str(out_path), montage)


class ZedDataCollector:
    """Opens each ZED in a grabber process and records samples of every camera's newest frame with joint states."""

    def __init__(self, output_dir: Path, description: str, camera_ids: list[str],
                 robot_interface: FrankaInterface, has_gripper: bool, zed_resolution: str,
                 depth_mode: str | None = DEFAULT_DEPTH_MODE, no_depth_cameras: set[str] | None = None):
        for cam_id in camera_ids:
            assert "_" not in cam_id, f"Camera id cannot contain underscore: {cam_id}"
            assert cam_id in ZED_CAMERAS, f"unknown camera {cam_id!r}; known: {sorted(ZED_CAMERAS)}"
        # Depth is per-camera, not global. The wrist ZED is an RGB policy input only, and its uint16
        # depth is by far the largest thing in the file; --no-depth-cameras zedm drops just that.
        skip = set(no_depth_cameras or ())
        unknown = skip - set(camera_ids)
        assert not unknown, f"--no-depth-cameras names cameras that are not recorded: {sorted(unknown)}"

        self.output_dir = output_dir / f"{description}__{datetime.now().strftime('%m-%d-%Y__%H-%M-%S')}"
        self._camera_ids = camera_ids
        self._robot = robot_interface
        self._has_gripper = has_gripper
        self._zed_resolution = zed_resolution
        self._depth_cams = set() if depth_mode is None else set(camera_ids) - skip
        self._is_recording = False

        # One process per camera, opened one after another (parallel ZED opens can fail).
        self._grabbers: dict[str, ZedGrabberProcess] = {}
        try:
            for cam_id in camera_ids:
                cprint(f"📷 Opening {cam_id}...", "cyan")
                self._grabbers[cam_id] = ZedGrabberProcess(
                    cam_id, zed_resolution, depth_mode if cam_id in self._depth_cams else None)
        except BaseException:
            self.close()
            raise
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.joint_q: list[np.ndarray] = []
        self.joint_dq: list[np.ndarray] = []
        self.sample_time_ns: list[int] = []
        self.robot_arm_ns: list[int] = []
        self.robot_gripper_ns: list[int] = []
        # Left, right and depth come from one grab, so one stamp per camera per sample.
        self.camera_data: dict[str, dict[str, list]] = {
            c: {"color_images": [], "right_images": [], "depth_images": [], "stamps_ns": []} for c in camera_ids}

    def close(self) -> None:
        """Stop every grabber process, releasing the cameras."""
        for grabber in self._grabbers.values():
            grabber.close()
        self._grabbers = {}

    # -- recording ---------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        return self._is_recording

    def start_recording(self) -> None:
        self._is_recording = True
        self.joint_q, self.joint_dq = [], []
        self.sample_time_ns, self.robot_arm_ns, self.robot_gripper_ns = [], [], []
        for data in self.camera_data.values():
            for images in data.values():
                images.clear()
        cprint("🎬 Started recording", "green")

    def stop_recording(self) -> None:
        self._is_recording = False
        cprint("⏹️  Stopped recording", "yellow")

    def record_sample(self) -> tuple[list[str], bool]:
        """Record one synchronised sample. Returns (cameras captured, joint state captured).

        All-or-nothing: joint state and every camera are committed together, or nothing is.
        A partial commit would leave joint_states_q longer than the image datasets, silently
        misaligning observations against actions in the saved HDF5.
        """
        if not self._is_recording:
            return [], False

        sample_ns = time.time_ns()

        # q, dq and the arm clock all come from ONE state message: last_q and last_dq each
        # re-read the newest message, so one arriving in between would mix two states.
        state = self._robot.last_state
        if state is None:
            return [], False
        q = list(state.q)
        dq = list(state.dq)
        arm_ns = state.time.toMSec * 1_000_000
        gripper_ns = None
        if self._has_gripper:
            if self._robot.gripper_state_buffer_size == 0:
                return [], False
            gripper = self._robot._gripper_state_buffer[-1]
            gripper_angle = float(gripper.width) / 2.0
            gripper_ns = gripper.time.toMSec * 1_000_000
            q += [gripper_angle, gripper_angle]
            dq += [0.0, 0.0]

        # Snapshot every camera before committing anything. A grabber whose process died is missing.
        frames = {}
        for cam_id, grabber in self._grabbers.items():
            try:
                frames[cam_id] = grabber.newest()
            except AssertionError as exc:
                cprint(f"❌ {exc}", "red")
        if len(frames) < len(self._camera_ids):
            return list(frames), False  # caller reports the missing cameras and stops

        self.joint_q.append(np.asarray(q, dtype=np.float64))
        self.joint_dq.append(np.asarray(dq, dtype=np.float64))
        self.sample_time_ns.append(sample_ns)
        self.robot_arm_ns.append(arm_ns)
        if gripper_ns is not None:
            self.robot_gripper_ns.append(gripper_ns)
        for cam_id, frame in frames.items():
            data = self.camera_data[cam_id]
            data["stamps_ns"].append(frame.stamp_ns)
            data["color_images"].append(frame.left_rgb)
            data["right_images"].append(frame.right_rgb)
            if frame.depth_mm is not None:
                data["depth_images"].append(frame.depth_mm)

        return list(frames), True

    def show_camera_feed(self) -> None:
        """Open (or refresh) one window with every camera's latest left RGB frame side by side."""
        images, ids = [], []
        for cam_id, grabber in self._grabbers.items():
            try:
                images.append(grabber.newest().left_rgb)
            except AssertionError:
                continue  # record_sample reports a dead grabber
            ids.append(cam_id)
        montage = combined_bgr(images, ids)
        if montage is None:
            return
        cv2.imshow(FEED_WINDOW, montage)
        cv2.waitKey(1)

    # -- saving ------------------------------------------------------------

    def save(self, traj_name: str) -> None:
        if len(self.joint_q) == 0:
            cprint("⚠️  0 joint states logged, nothing saved.", "red")
            return

        # e.g. traj_0__VGA.h5. Readers glob traj_*.h5 and parse the index with
        # stem.split("_")[1] or r"traj_(\d+)", both of which still work with the suffix.
        h5_path = self.output_dir / f"{traj_name}__{self._zed_resolution}.h5"
        # real2sim-toolkit's stereo layout ("Data format" in its README, checked by
        # r2st.utils.validate_noisy_depth_camera_group / validate_stereo_depth_camera_group).
        # Every dataset shares one frame index.
        #   obs/qpos, obs/qvel                                    (T,9) float64, (T,7) with --no-gripper
        #   obs/robot_arm_ns, obs/robot_gripper_ns                int64 on Franka's own clocks, `clock` attr
        #   obs/sensor_data/<cam>/timestamp_ms                    (T,) float64, sample tick (sample_time_ns / 1e6)
        #   obs/sensor_data/<cam>/left/rgb                        (T,H,W,3) uint8 rectified left RGB, gzip 1
        #   obs/sensor_data/<cam>/left/depth_noisy                (T,H,W) uint16 mm, the ZED's own depth,
        #                                                         registered to left/rgb, gzip 1
        #   obs/sensor_data/<cam>/right/rgb                       (T,H,W,3) uint8 rectified right RGB, gzip 1
        #   obs/sensor_data/<cam>/{left/rgb,left/depth_noisy,right/rgb}_timestamp_ms
        #                                                         (T,) float64, capture stamp of that frame.
        #                                                         left and right of a sample share one stamp.
        # All *timestamp_ms are host wall clock, ms since the Unix epoch. They carry no `clock`
        # attr because the toolkit expects plain float arrays there.
        with h5py.File(h5_path, "a") as f:
            q = np.array(self.joint_q)
            dq = np.array(self.joint_dq)
            f.create_dataset("obs/qpos", data=q)
            f.create_dataset("obs/qvel", data=dq)
            f.attrs["zed_resolution"] = self._zed_resolution

            # name -> (timestamps, clock, timestamps to measure age against)
            sample_ns = np.array(self.sample_time_ns, dtype=np.int64)
            streams = {"sample_time": (sample_ns, HOST_CLOCK, None),
                       "robot_arm": (np.array(self.robot_arm_ns, dtype=np.int64), ROBOT_ARM_CLOCK, None)}
            if self._has_gripper:
                streams["robot_gripper"] = (np.array(self.robot_gripper_ns, dtype=np.int64),
                                            ROBOT_GRIPPER_CLOCK, None)
            for name in ("robot_arm", "robot_gripper"):
                if name in streams:
                    stamps, clock, _ = streams[name]
                    f.create_dataset(f"obs/{name}_ns", data=stamps).attrs["clock"] = clock
            f.attrs["timezone"] = str(LOCAL_TZ)
            f.attrs["start_time_local"] = ns_to_local_str(int(sample_ns[0]))
            f.attrs["end_time_local"] = ns_to_local_str(int(sample_ns[-1]))
            f.attrs["duration_s"] = float(sample_ns[-1] - sample_ns[0]) / 1e9

            if self._has_gripper:
                gripper_q = q[:, -1]
                if gripper_q.max() - gripper_q.min() < 0.01:
                    cprint(f"ERROR: GRIPPER DOESN'T SEEM TO BE MOVING. "
                           f"RANGE: {gripper_q.max() - gripper_q.min()}", "red")
                    cprint("If the gripper was moving, restart the franka via https://172.16.0.2/desk/", "red")

            cprint("   compressing camera frames...", "white")
            for cam_id in self._camera_ids:
                data = self.camera_data[cam_id]
                if len(data["color_images"]) == 0:
                    continue
                group = f.create_group(f"obs/sensor_data/{cam_id}")
                group.create_dataset("timestamp_ms", data=sample_ns / 1e6)
                kinds = [("color", "left/rgb"), ("right", "right/rgb")]
                if cam_id in self._depth_cams:
                    kinds.append(("depth", "left/depth_noisy"))
                # Left, right and depth of a sample come from one grab, so they share its stamp.
                stamps = np.array(data["stamps_ns"], dtype=np.int64)
                for kind, name in kinds:
                    group.create_dataset(name, data=np.array(data[f"{kind}_images"]),
                                         compression="gzip", compression_opts=1)
                    group.create_dataset(f"{name}_timestamp_ms", data=stamps / 1e6)
                    streams[f"{cam_id}/{name}"] = (stamps, HOST_CLOCK, sample_ns)

        timing = {
            "timezone": str(LOCAL_TZ),
            "start_time_local": ns_to_local_str(self.sample_time_ns[0]),
            "end_time_local": ns_to_local_str(self.sample_time_ns[-1]),
            "duration_s": round((self.sample_time_ns[-1] - self.sample_time_ns[0]) / 1e9, 3),
            "streams": {name: {"clock": clock, **stream_stats(stamps, age_ref)}
                        for name, (stamps, clock, age_ref) in streams.items()},
        }
        with open(self.output_dir / f"{h5_path.stem}_timing.json", "w") as fh:
            json.dump(timing, fh, indent=2)
        cprint(f"\n⏱  {timing['start_time_local']} -> {timing['end_time_local']} "
               f"({timing['duration_s']:.1f} s)", "cyan")
        for name, st in timing["streams"].items():
            line = f"   {name:<24} {st['rate_hz']} Hz, max gap {st['max_gap_ms']} ms, {st['repeats']} repeats"
            if "mean_age_ms" in st:
                line += f", age {st['mean_age_ms']}/{st['max_age_ms']} ms (mean/max)"
            cprint(line, "white")

        # One <cam>_camera_info.json per camera, keyed left, right (and depth_noisy), in ROS CameraInfo
        # fields from the ZED SDK's rectified calibration. right p[3] = -fx * baseline (ROS stereo convention).
        for cam_id, grabber in self._grabbers.items():
            with open(self.output_dir / f"{cam_id}_camera_info.json", "w") as fh:
                json.dump(grabber.calibration.camera_info, fh, indent=2)

        # Sample montages, every MONTAGE_EVERY-th timestep, for eyeballing the demo afterwards.
        # Filenames keep the sample index, so a PNG still maps to its row in the HDF5.
        img_dir = self.output_dir / "images"
        img_dir.mkdir(exist_ok=True)
        cprint(f"\n📸 Saving sample images to {img_dir}...", "cyan")

        available = {c: self.camera_data[c]["color_images"] for c in self._camera_ids
                     if len(self.camera_data[c]["color_images"]) > 0}
        for cam_id in self._camera_ids:
            n_c = len(self.camera_data[cam_id]["color_images"])
            counts = [f"{n_c} left", f"{len(self.camera_data[cam_id]['right_images'])} right"]
            if cam_id in self._depth_cams:
                counts.append(f"{len(self.camera_data[cam_id]['depth_images'])} depth")
            else:
                counts.append("depth off")
            cprint(f"   Camera {cam_id}: {', '.join(counts)} images collected", "white")

        if available:
            num_samples = min(len(v) for v in available.values())
            ids = [c for c in self._camera_ids if c in available]
            saved = range(0, num_samples, MONTAGE_EVERY)
            for i in saved:
                save_combined_rgbs([available[c][i] for c in ids], ids,
                                   img_dir / f"combined_rgb__{traj_name}__{i:03d}.png")
            cprint(f"   Saved {len(saved)} combined RGB images as PNG (every {MONTAGE_EVERY}th of {num_samples})",
                   "white")

        cprint(f"💾 Saved {len(self.joint_q)} samples to {h5_path}", "green")


def hold_position(robot: FrankaInterface) -> None:
    """Zero-delta termination. The NUC otherwise keeps interpolating the last teleop goal."""
    gripper = float(robot.last_gripper_action)
    if gripper == 0.0:
        gripper = -1.0  # untouched; 0 would command a close
    try:
        robot.control(
            controller_type=CONTROLLER_TYPE,
            action=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, gripper],
            controller_cfg=get_default_controller_config(controller_type=CONTROLLER_TYPE),
            termination=True,
        )
    except Exception as exc:  # noqa: BLE001 - exiting must not raise
        cprint(f"Could not hold the arm on exit: {exc}", "yellow")


def teleop_control_thread_target(robot: FrankaInterface, device: SpaceMouse,
                                 should_continue: Callable[[], bool],
                                 should_run: Callable[[], bool]) -> None:
    controller_cfg = get_default_controller_config(controller_type=CONTROLLER_TYPE)
    period = 1.0 / TELEOP_HZ
    cprint("🎮 Teleop active - use SpaceMouse to control robot", "cyan")

    n_errors = 0
    while should_run():
        time.sleep(period)
        if not should_continue():
            continue
        try:
            action, _grasp = input2action(device=device, controller_type=CONTROLLER_TYPE)
            # input2action returns None whenever the SpaceMouse's reset flag is set, i.e.
            # the RIGHT button was pressed. Passing that straight through is what produced
            # "too many indices for array: array is 0-dimensional": deoxys wraps it with
            # np.array(None), which is a 0-d object array, then does action[0:3] *= ...
            # (franka_interface.py:284). Skipping the tick is the correct response -- a
            # reset request is not a motion command.
            if action is None:
                continue
            robot.control(controller_type=CONTROLLER_TYPE, action=action, controller_cfg=controller_cfg)
        except Exception as exc:  # noqa: BLE001 - never let one bad tick end teleop
            n_errors += 1
            # Breaking here used to strand the arm for the rest of the session: a single
            # transient fault killed the thread and nothing moved again. Report and carry
            # on, and only give up if it is clearly not transient.
            if n_errors <= 3 or n_errors % 100 == 0:
                cprint(f"Teleop error ({n_errors}): {exc}", "red")
                if n_errors == 1:
                    traceback.print_exc()
            if n_errors >= 500:
                cprint("Teleop: 500 consecutive errors, stopping teleop thread.", "red")
                break
        else:
            n_errors = 0


def call_while_refreshing(fn: Callable[[], None], refresh: Callable[[], None] | None) -> None:
    """Run `fn` here, or on a worker while `refresh` keeps the camera window alive.

    save() gzip-compresses every frame on the caller. Doing that on the OpenCV thread
    stops the Qt window from processing events, the desktop treats it as not responding,
    and Force Quit delivers SIGKILL — which leaves a half-written HDF5. The worker does
    the write; this thread only calls imshow / waitKey.
    """
    if refresh is None:
        fn()
        return
    errors: list[Exception] = []

    def _run() -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - re-raised on the GUI thread
            errors.append(exc)

    worker = threading.Thread(target=_run, name="save-demo")
    worker.start()
    try:
        while worker.is_alive():
            refresh()
            worker.join(0.03)
    finally:
        worker.join()
    if errors:
        raise errors[0]


def read_line(prompt: str, refresh: Callable[[], None] | None = None, poll_s: float = 0.03) -> str:
    """Read one stdin line. With `refresh`, keep calling it until Enter so a window stays live.

    Canonical-mode stdin only becomes readable once Enter is pressed, so this still waits for
    a full line; it just does not block inside input(), which would freeze cv2.imshow.
    """
    if refresh is None:
        return input(prompt)
    print(prompt, end="", flush=True)
    while True:
        refresh()
        if select.select([sys.stdin], [], [], poll_s)[0] == [sys.stdin]:
            # The whole line is readable once select fires (canonical mode). Read it in one call: reading one
            # character at a time leaves the rest of the line in sys.stdin's buffer, where select can't see it, so
            # "n" + Enter would never return.
            return sys.stdin.readline().rstrip("\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--description", type=str, default="")
    parser.add_argument("--recording_rate_hz", type=float, default=15.0)
    parser.add_argument("--camera_ids", type=str, nargs="*", default=[], choices=sorted(ZED_CAMERAS),
                        help="ZED cameras to open and record, by name (serials in panda_utils/zed_camera.py)")
    parser.add_argument("--zed_resolution", type=str, choices=sorted(ZED_RESOLUTIONS), default="VGA",
                        help="resolution every ZED is opened at (default %(default)s); saved as the HDF5 attr "
                             "'zed_resolution'.")
    parser.add_argument("--zed-depth-mode", type=str, choices=ZED_DEPTH_MODES, default=DEFAULT_DEPTH_MODE,
                        help="ZED SDK depth mode (default %(default)s). SDK 5 deprecates PERFORMANCE, QUALITY and ULTRA.")
    parser.add_argument("--interface-cfg", type=str, default=None)
    parser.add_argument("--vendor-id", type=int, default=SPACE_MOUSE_VENDOR_ID)
    parser.add_argument("--product-id", type=int, default=SPACE_MOUSE_PRODUCT_ID)
    parser.add_argument("--reset_joints", type=str, default="true")
    parser.add_argument("--run_teleop", type=str, default="true")
    parser.add_argument("--no-gripper", action="store_true",
                        help="rig has no gripper: do not wait for or record gripper state")
    parser.add_argument("--no-depth-cameras", type=str, nargs="*", default=None,
                        help="cameras to record WITHOUT depth, e.g. `--no-depth-cameras zedm`. "
                             "The wrist ZED is an RGB policy input only, and its depth is "
                             "most of the file size.")
    parser.add_argument("--no-depth", action="store_true",
                        help="compute and record no depth (stereo RGB + joints only)")
    parser.add_argument("--show-camera-feed", action="store_true",
                        help="open one window with every camera's latest RGB frame joined side by side")
    args = parser.parse_args()

    args.run_teleop = str(args.run_teleop).lower() == "true"
    args.reset_joints = str(args.reset_joints).lower() == "true"
    has_gripper = not args.no_gripper
    depth_mode = None if args.no_depth else args.zed_depth_mode
    no_depth_cameras = set(args.no_depth_cameras or ())
    camera_ids = list(args.camera_ids)
    if len(set(camera_ids)) != len(camera_ids):
        parser.error(f"--camera_ids has duplicates: {camera_ids}")
    if not camera_ids:
        cprint("No camera ids were provided! Only joint states will be recorded", "yellow")

    project_dir = Path(__file__).parent.parent
    interface_cfg = args.interface_cfg or f"{project_dir}/configs/charmander.yml"

    try:
        device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
        device.start_control()
    except OSError as exc:
        cprint(f"❌ Failed to initialize SpaceMouse: {exc}", "red")
        cprint("   Check the HID driver bind and udev rule - see README_SETUP.md", "red")
        return 1

    cprint("\n" + "=" * 60, "cyan")
    cprint("🤖 Demo Collection with Teleop (ZED SDK)", "cyan", attrs=["bold"])
    cprint("=" * 60, "cyan")
    cprint(f"Output   : {args.output_dir}", "white")
    cprint(f"Cameras  : {camera_ids or '(none)'}", "white")
    h, w = ZED_RESOLUTIONS[args.zed_resolution]
    cprint(f"ZED res  : {args.zed_resolution} ({w}x{h})", "white")
    if depth_mode is None:
        cprint("Depth    : DISABLED for every camera (--no-depth)", "white")
    else:
        per_cam = ", ".join(f"{c}:{'off' if c in no_depth_cameras else 'on'}" for c in camera_ids)
        cprint(f"Depth    : {depth_mode} | {per_cam}", "white")
    depthless = camera_ids if depth_mode is None else [c for c in camera_ids if c in no_depth_cameras]
    if depthless:
        cprint(f"⚠️  No depth for {depthless}: these obs/sensor_data groups will fail "
               "r2st.utils.validate_noisy_depth_camera_group.", "yellow")
    cprint(f"Gripper  : {'enabled' if has_gripper else 'DISABLED (--no-gripper)'}", "white")
    if args.show_camera_feed:
        cprint(f"Feed     : live window '{FEED_WINDOW}'", "white")
    cprint("=" * 60 + "\n", "cyan")

    cprint("🔗 Initializing robot interface...", "cyan")
    robot_interface = FrankaInterface(interface_cfg, use_visualizer=False)
    robot_interface._state_buffer = []

    deadline = time.time() + 10.0
    while time.time() < deadline:
        if robot_interface.last_q is not None and (not has_gripper or robot_interface.last_gripper_q is not None):
            break
        time.sleep(0.1)
    else:
        cprint("❌ Deoxys is not streaming robot state. Is franka-interface running on the NUC?", "red")
        robot_interface.close()
        return 1
    cprint("✅ Robot interface ready", "green")

    try:
        collector = ZedDataCollector(Path(args.output_dir).expanduser(), args.description, camera_ids,
                                     robot_interface, has_gripper, args.zed_resolution, depth_mode=depth_mode,
                                     no_depth_cameras=no_depth_cameras)
    except (AssertionError, RuntimeError) as exc:
        cprint(f"❌ Could not open the cameras: {exc}", "red")
        cprint("   Is the ZED ROS wrapper still holding them? bash scripts/stop_zed.sh", "red")
        robot_interface.close()
        return 1
    cprint("✅ All cameras streaming", "green")

    running = True
    should_continue_flag = True
    demo_index = 0
    period = 1.0 / args.recording_rate_hz
    exit_code = 0
    refresh = collector.show_camera_feed if args.show_camera_feed else None

    try:
        if args.run_teleop:
            threading.Thread(
                target=teleop_control_thread_target,
                args=(robot_interface, device, lambda: should_continue_flag, lambda: running),
                name="teleop", daemon=True).start()

        while True:
            cprint(f"\n{'='*60}", "cyan")
            cprint(f"📝 DEMO #{demo_index}", "cyan", attrs=["bold"])
            cprint(f"{'='*60}", "cyan")

            if args.reset_joints:
                cprint("🔄 Resetting robot...", "yellow")
                should_continue_flag = False
                time.sleep(0.1)
                reset_joints_to(robot_interface, RESET_JOINT_POSITIONS)
                should_continue_flag = True

            read_line("\n▶️  Press ENTER to START recording demo...", refresh)
            collector.start_recording()
            print("\n⏸️  Press ENTER to STOP recording demo...")

            while True:
                if refresh is not None:
                    refresh()
                if select.select([sys.stdin], [], [], 0.0)[0] == [sys.stdin]:
                    if sys.stdin.read(1) == "\n":
                        collector.stop_recording()
                        break

                time.sleep(period)
                found_cams, joint_recorded = collector.record_sample()
                missing = [c for c in camera_ids if c not in found_cams]
                if missing:
                    kind = "RGBD" if collector._depth_cams else "RGB"
                    cprint(f"❌ {kind} data missing from: {missing}. Stopping.", "red")
                    collector.stop_recording()
                    exit_code = 1
                    break
                if not joint_recorded:
                    cprint("❌ Joint states missing. Stopping.", "red")
                    collector.stop_recording()
                    exit_code = 1
                    break

            cprint(f"💾 Saving data to {collector.output_dir}", "white")
            call_while_refreshing(lambda: collector.save(traj_name=f"traj_{demo_index}"), refresh)
            cprint(f"✅ Demo #{demo_index} complete!", "green")

            if exit_code:
                break
            if read_line("\n❓ Collect another demo? (y/n): ", refresh).strip().lower() != "y":
                break
            demo_index += 1
    except KeyboardInterrupt:
        cprint("\n⏹️  Interrupted", "yellow")
    finally:
        cprint(f"\n🏁 Collection complete! Total demos: {demo_index + 1}", "green", attrs=["bold"])
        # Stop teleop before the hold, and wait out any control() already in flight,
        # so a leftover SpaceMouse command cannot land after the termination.
        should_continue_flag = False
        running = False
        if args.run_teleop:
            time.sleep(0.2)
            hold_position(robot_interface)
        # Release the cameras before os._exit, which skips the grabber processes' cleanup.
        # os._exit because Qt's destroyAllWindows blocks the shell.
        collector.close()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


if __name__ == "__main__":
    sys.exit(main())
