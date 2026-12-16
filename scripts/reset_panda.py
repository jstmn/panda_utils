"""Move the Panda to RESET_JOINT_POSITIONS. Needs deoxys running on the NUC (see README_SETUP.md).

python scripts/reset_panda.py
"""

from deoxys.experimental.motion_utils import reset_joints_to
from deoxys.franka_interface import FrankaInterface

from panda_utils.constants import DEFAULT_DEOXYS_INTERFACE_CFG
from panda_utils.deoxys_controller import RESET_JOINT_POSITIONS
from panda_utils.utils import wait_for_deoxys_ready

if __name__ == "__main__":
    robot_interface = FrankaInterface(DEFAULT_DEOXYS_INTERFACE_CFG, use_visualizer=False)
    wait_for_deoxys_ready(robot_interface)
    reset_joints_to(robot_interface, RESET_JOINT_POSITIONS)
