# Provisional causal reservoir example

The [configuration](../configs/reservoir.json) fixes three independent train, validation and test streams. Every symbol drives the xz quadrupole component for three RF periods at 180 Hz. The compensated pair starts on axis once per stream. The six states are the relative coordinates in L and relative velocities in wL, sampled at the end of each symbol. Ideal access to velocities is a simulation assumption. The integrator checks contact and spherical clearance at each step.

Training uses 1600 symbols after a 100-symbol washout. Validation and test contain 600 and 800 scored symbols. Standardization and intercepts use training statistics. A validation MSE selects a ridge coefficient per target, followed by one test pass. The controls use a six-state tanh echo-state network with fixed random weights and an instantaneous scalar input. They share the same readout protocol.

- Independent uniform symbols on [−1,1] drive recall of delays 1–10. Linear capacity sums positive held-out R². The degree-two proxy uses the ten second Legendre polynomials of individual lags and the product of lags 1 and 2. This is a truncated subset of nonlinear capacity. Clipping introduces finite-sample upward bias.
- Delayed XOR compares signs at lags 1 and 2. Parity counts positive symbols in the previous three positions modulo two. The decision threshold is 0.5.
- NARMA10 uses scaled inputs v=(u+1)/4 and targets y[t]=0.3y[t−1]+0.05y[t−1] sum(y[t−10:t])+1.5v[t−9]v[t]+0.1. Its initial ten values are zero.
- One-step forecasting uses a separate AR(2) sequence with coefficients 0.8 and −0.3 and uniform innovations in [−0.15,0.15]. The driver receives the current observation. The label is the next observation. NRMSE uses the test target standard deviation.

[Recorded metrics](../data/temporal-example/metrics.json) illustrate the pipeline on one seed combination. No multi-seed conclusion or ranking is warranted. Confirm washout, estimator bias, noise, horizon, convergence and the final task list under [WP2](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/5) before comparisons. This example is separate from the pilot.
