# Random phase hides disparity sign in ideal linear mixing; 8-bit rounding reintroduces a cue

The two eye images use the same sinusoidal rows, shifted relative to one another. In one eye a linear mixture is a sinusoid whose complex amplitude multiplier is (1−f) + f exp(iδ), with leakage fraction f and phase offset δ. Reversing δ preserves the magnitude and reverses the phase of this multiplier. A corresponding rephasing of the random input gives exactly the same mixed row. Because row phases are independently uniform, both signs have the same ideal single-eye image distribution, assuming the observer does not know the seed. The maximum numerical discrepancy for the rephased pairs was below 2×10⁻¹³ gray levels.

Quantizing each displayed image before optical mixing broke this symmetry. At 0.5% simulated leakage, 24.3% of pixels in the paired opposite-sign, rephased views differed after final rounding. A one-eye matcher with the rendering model identified the sign on 128/128 presentations per eye across 64 seeds. It also achieved 100% at 1% and 5% mixing and tied on every zero-leakage presentation. Binocular matching recovered every tested row shift at all four levels. This covers a noiseless 8-bit simulation and a bounded search over shifts; it does not quantify human detectability or prove the intended depth percept.

**Pilot decision.** The continuous construction supplies a useful check on the simulator. Switching the stimulus to stripes is insufficient to remove the need for display-specific single-eye tests. Review emitted light, viewing geometry and binocular versus monocular behavior before recording EEG.

[Protocol](PROTOCOL.md) · [Numerical results](results.json) · [Simulation](run.py)
