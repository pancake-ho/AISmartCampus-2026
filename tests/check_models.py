"""Smoke-test supplied actor checkpoints without PyTorch or media assets."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from our_policy import ActorPolicy, MODEL_SNRS

if __name__ == "__main__":
    for snr in MODEL_SNRS:
        policy = ActorPolicy(str(ROOT / "models_tautrue" / f"actor_snr{snr}.npz"), mode="argmax")
        assert policy.tau_state == "true" and policy.reward_mode == "latency_aware"
        for state in ([4., 2.], [0., 0.], [20., 5.]):
            probabilities = policy.probs(state)
            for p, n in zip(probabilities, (20, 3, 2)):
                assert p.shape == (n,) and np.all(np.isfinite(p)) and np.all(p >= 0)
                assert np.isclose(p.sum(), 1.)
            a = policy.act(state)
            assert 1 <= a["k"] <= 20 and a["v"] in (.9, 1., 1.1) and a["x"] in (0, 1)
        print(f"PASS: {snr} dB actor ({policy.tau_state}, {policy.reward_mode})")
