"""Simulated power for a 2-point sensitivity difference (paired). Done AFTER testing: report it as post hoc."""
import numpy as np
rng = np.random.default_rng(2026)
for label, events in [("MIMIC test", 5780), ("NHAMCS test", 504)]:
    for discordant in (0.05, 0.10, 0.20):          # share of events where the two rules disagree
        p = [(discordant + .02) / 2, (discordant - .02) / 2, 1 - discordant]
        x = rng.multinomial(events, p, size=20000)
        z = (x[:, 0] - x[:, 1]) / np.sqrt(np.maximum(x[:, 0] + x[:, 1], 1))
        print(f"{label}: events {events}, discordance {discordant:.2f}, power {np.mean(np.abs(z) > 1.96):.2f}")
