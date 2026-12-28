"""YAWNING TITAN as configured by the public "Beyond Rewards" repository. Nothing in the simulator is changed.

Runs in its own Python environment (gym 0.21, stable-baselines3 1.6.2), see envs/requirements-yt.txt.
`make` builds the published game mode (Minimal_network_gamemode.json) with the published decoy action set.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("YT_DIR", Path(__file__).resolve().parents[2] / "external" / "yt"))
for p in (ROOT / "YAWNING-TITAN" / "src", ROOT / "yawning_titan_training"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def make(shape="linear", n=5, order="Red_Blue", reward="simple_positive"):
    from Networks.Diamond_network import GenerateDiamondNetwork
    from Networks.N_node_generator import GenerateSubproblemNetwork
    from yawning_titan.envs.generic.core.blue_interface import BlueInterface
    from yawning_titan.envs.generic.core.network_interface import NetworkInterface
    from yawning_titan.envs.generic.core.red_interface import RedInterface
    from yawning_titan.envs.generic.generic_env import GenericNetworkEnv
    from yawning_titan.game_modes.game_mode import GameMode
    from yawning_titan.networks.network import Network
    c = json.loads((ROOT / "yawning_titan_training/Training/Minimal_network_gamemode.json").read_text())
    c["blue"]["action_set"]["place_decoy"] = "true"
    c["rewards"]["function"] = reward
    gm = GameMode.create(dict=c)
    net = Network.create(network_dict=(GenerateDiamondNetwork(num_nodes=n) if shape == "diamond" else GenerateSubproblemNetwork(num_nodes=n)).network)
    ni = NetworkInterface(game_mode=gm, network=net)
    ni.game_mode.blue.action_set.place_decoy.value = True       # as the published runner does
    return GenericNetworkEnv(red_agent=RedInterface(ni), blue_agent=BlueInterface(ni), network_interface=ni, agent_order=order)
