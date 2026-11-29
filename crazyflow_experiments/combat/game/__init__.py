"""The combat game without a simulator: the rules shared by `CombatEnv` and the sim2real runtime.

Only `contract.py` exists so far. It depends on numpy alone, so anything that has to agree with a
trained actor can import it without JAX, Crazyflow or PyTorch.
"""
