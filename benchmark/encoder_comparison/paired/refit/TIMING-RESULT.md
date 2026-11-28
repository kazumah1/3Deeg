# Measured cost of one shared Neuro-3D encoder refit

The approved single A10G timing call completed in the kazuh workspace. The app stopped with zero running tasks. Only training and validation data entered the pilot. No full refit or held-out scoring ran.

| Measurement | Result |
|---|---:|
| Mean optimizer step, batch 128, 12 timed updates after 3 warm-ups | 0.0922 s |
| Validation readout, 610 examples | 1.52 s |
| Training-set readout, 3,050 examples | 1.46 s |
| PyTorch peak GPU memory reserved | 6.21 GiB |
| Core compute projected over 200 epochs | 24.4 min |
| Core compute projected at $1.3226/hour | $0.54 |

Projection assumes 47 updates and both readouts every epoch on one A10G, two CPU cores and 16 GiB. The workspace rates at measurement were $1.10 per GPU-hour, $0.04730 per CPU-core-hour and $0.008 per GiB-hour. Planning for up to 45 active minutes gives about $0.99 in compute. The additional time is an allowance for checkpoints, export, startup and variability, not a measured upper bound. Persistent storage, network charges and retries are outside that compute projection. The billing summary immediately after completion showed zero net billed; the final per-app credit posting was not yet verified.

[Measured timings](gpu-timing.json) · [Modal run](https://modal.com/apps/kazuh/main/ap-fSpun8m6IvFDenxIi30fsP)
