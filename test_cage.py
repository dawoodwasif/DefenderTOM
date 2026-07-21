from defendertom.envs.cage4_wrapper import CAGE4Env

env = CAGE4Env(use_surrogate=False)
dobs, aobs = env.reset(seed=0)

print("Defender obs:", dobs.shape)
print("Attacker obs:", aobs.shape)

step = env.step(defender_action=0, attacker_action=0)

print("Reward:", step.defender_reward)
print("Terminated:", step.terminated)
print("Truncated:", step.truncated)
print("Info:", step.info)