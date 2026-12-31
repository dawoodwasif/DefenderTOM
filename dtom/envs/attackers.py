"""Red agents for CAGE-4.

official  - the simulator's FiniteStateRedAgent, untouched.
repaired  - same agent with one lookup repaired. The released code records detected
            decoys under the *hostname* but looks them up by *IP address*, so what the
            attacker learns about deception never changes what it does. The repair makes
            the agent skip services it has identified as decoys, as its docstring says.
avoider   - repaired, and it also avoids hosts it believes carry a decoy and checks for
            decoys more often before exploiting. It is the attacker that models the
            defender. Its parameters were fixed before any defender was evaluated.
"""
from . import compat

compat.install()
from CybORG.Agents.SimpleAgents.FiniteStateRedAgent import FiniteStateRedAgent  # noqa: E402
from CybORG.Agents.SimpleAgents.FSMRedVariants import DiscoveryFSRed  # noqa: E402
from CybORG.Simulator.Actions.AbstractActions import ExploitRemoteService  # noqa: E402
from CybORG.Simulator.Actions.AbstractActions.ExploitRemoteService import PIDSelectiveExploitActionSelector  # noqa: E402


class SafePIDSelector(PIDSelectiveExploitActionSelector):
    """The official selector indexes `open_ports` as a dict, but it is a list; same rule, no crash."""

    def get_exploit_action(self, *, state, session, agent, ip_address, priority=None):
        host = state.hosts[state.ip_addresses[ip_address]]
        bad = {c.local_port for p in host.processes if p.pid in self.excluded_pids for c in p.connections}
        ports = state.sessions[agent][session].ports
        keep = ports[ip_address]
        ports[ip_address] = [p for p in keep if p not in bad]
        try:
            from CybORG.Simulator.Actions.AbstractActions.ExploitRemoteService import DefaultExploitActionSelector
            return DefaultExploitActionSelector().get_exploit_action(
                state=state, session=session, agent=agent, ip_address=ip_address, priority=priority)
        finally:
            ports[ip_address] = keep


class OfficialRed(FiniteStateRedAgent):
    pass


class RepairedRed(FiniteStateRedAgent):
    def get_action(self, observation, action_space):
        act = super().get_action(observation, action_space)
        if isinstance(act, ExploitRemoteService):
            d = self.host_states.get(str(act.ip_address), {})
            pids = self.host_service_decoy_status.get(d.get("hostname"))
            if pids:
                act.exploit_action_selector = SafePIDSelector(excluded_pids=pids)
        return act


class AvoiderRed(RepairedRed):
    AVOID = 0.9

    def _choose_host(self, host_options):
        flagged = [h for h in host_options if self.host_states[h]["hostname"] in self.host_service_decoy_status
                   and self.host_states[h]["state"] in ("K", "KD", "S", "SD")]
        rest = [h for h in host_options if h not in flagged]
        if flagged and rest and self.np_random.random() < self.AVOID:
            host_options = rest
        return super()._choose_host(host_options)

    def state_transitions_probability(self):
        m = super().state_transitions_probability()
        m["S"] = [0.1, None, None, 0.5, 0.4, None, None, None, None]
        m["SD"] = [None, None, None, 0.5, 0.5, None, None, None, None]
        return m


RED = {"official": OfficialRed, "repaired": RepairedRed, "avoider": AvoiderRed, "discovery": DiscoveryFSRed}
