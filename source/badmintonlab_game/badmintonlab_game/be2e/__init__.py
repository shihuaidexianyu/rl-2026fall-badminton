"""Clean-sheet end-to-end Booster T1 badminton core package (plan_ac.md).

Pure PyTorch by design (zero Isaac Sim imports) so every physics predictor,
observation scaler, action contract, reward primitive, network and PPO rule is
unit-testable in seconds and directly reusable inside TorchScript export.
"""
