"""SpaceMouse teleop for the Franka Panda. No ROS.

Requires:
  - deoxys interfaces running on the NUC (see README_SETUP.md)
  - SpaceMouse readable (udev rule / correct vendor/product IDs)

# Example usage:
python scripts/run_teleop.py --vendor-id 1133 --product-id 50726
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from deoxys.franka_interface import FrankaInterface
from deoxys.utils.config_utils import get_default_controller_config
from deoxys.utils.input_utils import input2action
from deoxys.utils.io_devices import SpaceMouse
from termcolor import cprint

# panda_utils.constants pulls in ROS 1 (rospy via panda_utils.utils). Same fallback as
# scripts/log_demonstration.py. Keep in sync with panda_utils/constants.py.
try:
    from panda_utils.constants import SPACE_MOUSE_PRODUCT_ID, SPACE_MOUSE_VENDOR_ID
except Exception:  # noqa: BLE001 - any import error means the ROS 1 chain is unavailable
    SPACE_MOUSE_VENDOR_ID = 1133  # 0x046D
    SPACE_MOUSE_PRODUCT_ID = 50726  # 0xC626

CONTROL_HZ = 50.0


def wait_for_deoxys_ready(robot_interface: FrankaInterface, timeout_s: float = 10.0) -> bool:
    """Wait until deoxys streams arm and gripper state."""
    deadline = time.time() + timeout_s
    failed_counter = 0
    while time.time() < deadline:
        arm_q = robot_interface.last_q
        last_gripper_q = robot_interface.last_gripper_q
        if arm_q is not None and last_gripper_q is not None:
            return True

        if failed_counter % 10 == 0:
            cprint(
                "Arm q or gripper angle isn't available. "
                f"Is deoxys running on the RT pc? last_gripper_q={last_gripper_q}, arm_q={arm_q}",
                "yellow",
            )
        failed_counter += 1
        time.sleep(1.0 / CONTROL_HZ)

    cprint(
        f"Failed to get arm q or gripper angle within {timeout_s:.0f}s.",
        "red",
    )
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interface-cfg", type=str)
    parser.add_argument("--controller-type", type=str, default="OSC_POSE")
    parser.add_argument("--vendor-id", type=int, default=SPACE_MOUSE_VENDOR_ID)
    parser.add_argument("--product-id", type=int, default=SPACE_MOUSE_PRODUCT_ID)
    args = parser.parse_args()

    project_dir = Path(__file__).parent.parent
    if args.interface_cfg is None:
        args.interface_cfg = f"{project_dir}/configs/charmander.yml"

    device = SpaceMouse(vendor_id=args.vendor_id, product_id=args.product_id)
    device.start_control()

    robot_interface = FrankaInterface(args.interface_cfg, use_visualizer=False)

    controller_type = args.controller_type
    controller_cfg = get_default_controller_config(controller_type=controller_type)
    robot_interface._state_buffer = []

    if not wait_for_deoxys_ready(robot_interface):
        robot_interface.close()
        return

    np.set_printoptions(precision=4, suppress=True, linewidth=200)

    try:
        while True:
            action, grasp = input2action(
                device=device,
                controller_type=controller_type,
            )
            # None while the SpaceMouse's reset (right) button is held: not a motion command
            if action is not None:
                robot_interface.control(
                    controller_type=controller_type,
                    action=action,
                    controller_cfg=controller_cfg,
                )
            time.sleep(1.0 / CONTROL_HZ)
    except KeyboardInterrupt:
        pass
    finally:
        cprint("Done, shutting down spacemouse control", "green")

        robot_interface.control(
            controller_type=controller_type,
            action=[0.0, 0.0, 0.0, 0.0, 0.0, 0.0] + [1.0],
            controller_cfg=controller_cfg,
            termination=True,
        )
        robot_interface.close()


if __name__ == "__main__":
    main()
