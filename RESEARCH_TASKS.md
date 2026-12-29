# Research tasks

## Follow-up after the [independent audit](reports/INDEPENDENT_AUDIT_RU.md)

|Owner to confirm|Open question|Acceptance evidence|
|---|---|---|
|Mark, WP2|Does the four-slot mask help on unseen loads at equal cost?|Fix one endpoint and camera budget before recording. Pair masked and unmasked streams. Retain device failures and an input-only control.|
|Experimental group, WP1 / WP8|Can the two arms and cap reproduce the command?|Measured transfer, differential phase, exposure delay, 3D calibration and approved operating envelope.|
|WP3|Does physical retuning transfer beyond symmetric features?|Compare raw coordinates, absolute separation and shape on held-out devices. Include dispersion and readout-only retraining.|
|WP5 / WP7|Can a second stimulus propagate after recovery?|Separate within-packet gap from refractory probe, track labelled velocities and require a control with no stimulus at the receiving cell.|
|WP5|Are irregular records sustained?|Independent directions, longer common-drive windows, contact detection and full-state periodicity. Record unresolved regimes as such.|

## Evidence and outstanding work

The [archive](reports/README.md) records completed numerical series. Issues track unanswered questions. Historical task descriptions below preserve their original hypotheses.

|Area|Available evidence|Remaining decision|
|---|---|---|
|WP1|[Audited comparisons](reports/AUDIT_V02_RU.md)|Independent reproduction and measured fields|
|WP2|[PRC](reports/PRC.md)|Transfer and matched measurement budgets|
|WP3|[V0.3 PNN](reports/PNN.md)|Independent coupling control and calibration|
|WP4–5|[Pulse timing](reports/SNN.md)|Bandwidth, repeatability, propagation (#33)|
|WP6–7|[Sensitivity](reports/V03_ROBUSTNESS_RU.md)|Feasible loading and device variation|
|WP8|[Proposed tests](reports/V03_EXPERIMENTAL_RU.md)|Geometry approval and measurements|

The issue tracker records status. Each parent closes after its subtasks. WP8 awaits approval. WP2 benchmarks remain provisional.

## [WP1 · Independently audit the atmospheric pilot](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/1)

### Scientific objective
Independently audit the atmospheric pilot

### Physical hypothesis
A stable pair retains its classification under independent integration

### Method
Reproduce the tag and compare force, ML and confinement audits

### Required outputs
Signed-off discrepancy register

### Completion criteria
All WP1 subtests are archived and discrepancies explained

### Dependencies
none

## [WP1.1 · Check forces and time convergence](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/2)

### Scientific objective
Check forces and time convergence

### Physical hypothesis
Reducing the step gives second-order convergence on stable orbits

### Method
Compare SI force signs, contact, gravity, free damping and DOP853 against RF splitting

### Required outputs
Trajectory errors and Floquet products

### Completion criteria
Report step ratios, tolerances and failures for identical initial states

### Dependencies
none

## [WP1.2 · Audit leakage and benchmark controls](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/3)

### Scientific objective
Audit leakage and benchmark controls

### Physical hypothesis
Anisotropy can account for some apparent gains from training

### Method
Freeze split hashes, trace feature construction and compare random settings with readout-only controls

### Required outputs
Recomputed metrics and split manifest

### Completion criteria
No training or selection reads test labels and uncertainty is reported by device

### Dependencies
none

## [WP1.3 · Bound field and charge feasibility](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/4)

### Scientific objective
Bound field and charge feasibility

### Physical hypothesis
Some numerically stable points exceed achievable compensation or surface fields

### Method
Screen charge retention, Reynolds and Knudsen numbers, field gradients and clearance by material

### Required outputs
SI feasibility map with measured and assumed limits separated

### Completion criteria
Every proposed operating point has an uncertainty and exclusion rationale

### Dependencies
#2

## [WP2 · Evaluate physical reservoir computation](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/5)

### Scientific objective
Evaluate physical reservoir computation

### Physical hypothesis
Fading correlations store useful input history in collective motion

### Method
Freeze the internal field and fit a regularized readout on causal time series

### Required outputs
Benchmark matrix with physical time and controls

### Completion criteria
Supervisor approves the suite and WP2 subtasks are reproducible

### Dependencies
#1

## [WP2.1 · Implement a causal RF reservoir](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/6)

### Scientific objective
Implement a causal RF reservoir

### Physical hypothesis
Driven coordinates forget the initial state after washout

### Method
Run continuous trajectories from two initial conditions with common random input and no resets

### Required outputs
State matrices, drive trace and loss mask

### Completion criteria
Alignment, washout convergence and absence of future features are tested

### Dependencies
#2

## [WP2.2 · Measure linear memory and nonlinear information capacity](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/7)

### Scientific objective
Measure linear memory and nonlinear information capacity

### Physical hypothesis
Nonlinear mixing trades off with linear delay recall

### Method
Use independent uniform inputs, delayed targets and orthogonal Legendre products with chronological splits

### Required outputs
Delay curves, truncated IPC by degree and effective rank

### Completion criteria
Document cutoff, finite-sample null, ridge selection and seed intervals

### Dependencies
#6

## [WP2.3 · Compare temporal tasks with digital reservoirs](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/8)

### Scientific objective
Compare temporal tasks with digital reservoirs

### Physical hypothesis
Collective modes may improve prediction relative to a matched echo state network

### Method
Propose NARMA10, delayed XOR, temporal parity and one-step time-series forecasting for supervisor approval

### Required outputs
NRMSE and balanced accuracy against ESN, persistence and delay taps

### Completion criteria
Approved tasks, horizons and budgets are fixed before testing and controls use equal input history

### Dependencies
#7

## [WP3 · Train physical parameters under field constraints](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/9)

### Scientific objective
Train physical parameters under field constraints

### Physical hypothesis
Training internal curvature can improve generalization for a fixed readout

### Method
Compare constrained field training to a frozen reservoir with equivalent input and measurement budgets

### Required outputs
Matched performance and uncertainty table

### Completion criteria
Report negative outcomes and all tuned degrees of freedom

### Dependencies
#1, #5

## [WP3.1 · Identify reachable interaction changes](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/10)

### Scientific objective
Identify reachable interaction changes

### Physical hypothesis
The accessible rank saturates at a channel-dependent ceiling

### Method
Compare analytic sensitivities with voltage perturbations at re-equilibrated minima

### Required outputs
Singular spectra and condition numbers in calibrated units

### Completion criteria
Step and noise dependence documented for multiple configurations

### Dependencies
#2

## [WP3.2 · Test transfer of learned settings](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/11)

### Scientific objective
Test transfer of learned settings

### Physical hypothesis
Distribution shift in charge or shape degrades trained margins

### Method
Hold out complete configurations and compare frozen, recalibrated and retrained models

### Required outputs
Transfer matrix and device-level intervals

### Completion criteria
No configuration leaks across selection and test sets

### Dependencies
#10, #8

## [WP4 · Parameterize spatiotemporal control](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/12)

### Scientific objective
Parameterize spatiotemporal control

### Physical hypothesis
Extra harmonic channels add independent responses within confinement bounds

### Method
Implement time-dependent Laplace-compatible potentials and test reachable states

### Required outputs
Configurable drive basis and stability maps

### Completion criteria
Every field passes Laplace and unit tests without locking in a trap design

### Dependencies
#1

## [WP4.1 · Compare RF amplitude, phase and frequency modulation](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/13)

### Scientific objective
Compare RF amplitude, phase and frequency modulation

### Physical hypothesis
Modulation timescale changes memory through micromotion

### Method
Integrate instantaneous frequency into phase and sweep AM, FM and relative channel phase at matched RMS

### Required outputs
Waveforms and bounded-response maps

### Completion criteria
Reproduce the constant-drive limit and report spectral leakage

### Dependencies
#2

## [WP4.2 · Evaluate harmonic and compensation channels](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/14)

### Scientific objective
Evaluate harmonic and compensation channels

### Physical hypothesis
Higher spatial harmonics may localize response while increasing escape risk

### Method
Vary independent harmonic basis functions, stray fields and compensation electrodes

### Required outputs
Control Jacobians and field envelopes

### Completion criteria
Document sensitivity to boundary assumptions and channel cross-talk

### Dependencies
#4, #10

## [WP5 · Relate nonlinear dynamics to computation](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/15)

### Scientific objective
Relate nonlinear dynamics to computation

### Physical hypothesis
Best generalization need not occur at the stability edge

### Method
Overlay independent dynamics maps and blinded task scores

### Required outputs
Joint regime and performance atlas

### Completion criteria
Stable, unstable and escaped trajectories distinguished and optimum tested

### Dependencies
#5, #12

## [WP5.1 · Resolve Lyapunov exponents and structural transitions](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/16)

### Scientific objective
Resolve Lyapunov exponents and structural transitions

### Physical hypothesis
Transients can mimic positive exponents near a soft mode

### Method
Integrate tangent dynamics with QR renormalization and bidirectional continuation

### Required outputs
Finite-time exponent curves and bifurcation diagrams

### Completion criteria
Convergence versus duration, step and seeds plus Floquet comparison are recorded

### Dependencies
#13

## [WP5.2 · Test the edge-of-stability hypothesis](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/17)

### Scientific objective
Test the edge-of-stability hypothesis

### Physical hypothesis
Noise may shift optimal performance into the regular regime

### Method
Compare matched operating points across the transition with held-out input traces

### Required outputs
Effect sizes and confidence intervals

### Completion criteria
Report confounding by loss, amplitude and relaxation time even for null effects

### Dependencies
#16, #8

## [WP6 · Quantify scaling with particle count](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/18)

### Scientific objective
Quantify scaling with particle count

### Physical hypothesis
Useful state dimension grows more slowly than particle count

### Method
Sweep N of 2, 4, 8, 16, 32, 64 and 128 and admit 256 or 512 only after physical screening

### Required outputs
Capacity and compute costs versus N

### Completion criteria
Compare matched channels and wall clearance across all admitted sizes

### Dependencies
#5, #12

## [WP6.1 · Determine confinement and computational cost](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/19)

### Scientific objective
Determine confinement and computational cost

### Physical hypothesis
Finite aperture limits useful N before memory is exhausted

### Method
Check nearest surfaces, pair spacing, escape rates and runtime of direct pair forces

### Required outputs
Feasible N table with CPU time and memory usage

### Completion criteria
Justify exclusion of any larger cluster before benchmark selection

### Dependencies
#4, #14

## [WP6.2 · Separate collective gains from extra measurements](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/20)

### Scientific objective
Separate collective gains from extra measurements

### Physical hypothesis
Interactions add predictive features beyond independent modes

### Method
Control state dimension and channel count while varying N and coupling in a confined reference

### Required outputs
Rank, memory and held-out task scores

### Completion criteria
Publish matched controls per N with multiple initial configurations

### Dependencies
#19, #8

## [WP7 · Quantify robustness of the learned and frozen systems](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/21)

### Scientific objective
Quantify robustness of the learned and frozen systems

### Physical hypothesis
Mismatch in specific charge dominates some measurement errors

### Method
Propagate device and time-dependent uncertainties through both architectures

### Required outputs
Tolerance budget and failure probabilities

### Completion criteria
Report uncertainty with devices as independent units

### Dependencies
#9, #18

## [WP7.1 · Model atmospheric dissipation and particle variability](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/22)

### Scientific objective
Model atmospheric dissipation and particle variability

### Physical hypothesis
Gravity converts charge and diameter mismatch into differential forcing

### Method
Vary diameter, charge, drag, temperature, airflow and gravity compensation jointly

### Required outputs
Sensitivity indices, contact and escape counts

### Completion criteria
Retain rejected runs and separate parameter spread from time noise

### Dependencies
#4

## [WP7.2 · Test readout noise and imperfect fields](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/23)

### Scientific objective
Test readout noise and imperfect fields

### Physical hypothesis
Calibration can recover only part of the loss from field errors

### Method
Inject camera error, voltage noise, drift and geometric defects with repeated trials per device

### Required outputs
Frozen versus recalibrated performance distributions

### Completion criteria
Hold out devices and state noise bandwidth and calibration budget

### Dependencies
#22, #11

## [WP8 · Validate a selected regime experimentally](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/24)

### Scientific objective
Validate a selected regime experimentally

### Physical hypothesis
A measured trap can reproduce a subset of predicted responses

### Method
Await experimental group approval before hardware work and pre-register comparison protocol

### Required outputs
Geometry, acquisition protocol and measured validation data

### Completion criteria
Group approves geometry and independent predictions are compared to measurements

### Dependencies
#21

## [WP8.1 · Import approved electrode geometry and calibrate fields](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/25)

### Scientific objective
Import approved electrode geometry and calibrate fields

### Physical hypothesis
Measured harmonic coefficients may differ from ideal controls

### Method
After design approval solve Laplace with actual boundaries and characterize voltage and frequency limits

### Required outputs
Versioned field maps and measured calibration matrix

### Completion criteria
Mesh convergence, voltage ranges and camera access are documented

### Dependencies
#14

## [WP8.2 · Record and validate particle trajectories](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/26)

### Scientific objective
Record and validate particle trajectories

### Physical hypothesis
A synchronized readout can distinguish the predicted modes

### Method
After authorization calibrate tracking and compare unseen drives to predictions with drift controls

### Required outputs
Time-aligned trajectories and residuals

### Completion criteria
Document tracking uncertainty, repeated devices and departures from the model

### Dependencies
#25, #21

## [REVIEW · Review evidence before publication](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/27)

### Scientific objective
Review evidence before publication

### Physical hypothesis
The observed effects may already be explained by existing models

### Method
Expand citation searches and independently review controls, limitations and reproducibility

### Required outputs
Evidence matrix and decision record

### Completion criteria
Resolve priority claims and document independent reproduction before any manuscript

### Dependencies
#1, #5, #9, #15, #18, #21, #24


## [WP1.4 · Validate finite-rod fields against measured electrode transfer functions](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/28)

### Scientific objective
Validate finite-rod fields against measured electrode transfer functions

### Physical hypothesis
The nominal five-electrode solution may shift the 2T band when the ends or shields change.

### Method
Compare measured harmonic coefficients, boundary-refined BEM and a second independent solver.

### Required outputs
Geometry residuals and uncertainty on radial curvature.

### Completion criteria
Archive boundary convergence and compare only against approved geometry.

### Dependencies
#4 and #25


## [WP2.4 · Replicate memory transfer after crystal reloading](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/29)

### Scientific objective
Replicate memory transfer after crystal reloading

### Physical hypothesis
Permutation-invariant readout improves transfer after reloading at fixed feature count.

### Method
Repeat transfer.py with independently simulated clouds and blinded real images. Compare with matched tracking and direct digital features.

### Required outputs
Paired intervals on MC, IPC and NARMA with tracking failures.

### Completion criteria
Test new initial states, projection errors, label loss and shift in charge distribution.

### Dependencies
#6 and #7


## [WP5.3 · Test the 2T phase bit under unsteady gas coupling](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/30)

### Scientific objective
Test the 2T phase bit under unsteady gas coupling

### Physical hypothesis
Frequency-dependent drag can move the locking band and spoil phase switching.

### Method
Compare local drag, Oseen sensitivity and frequency-dependent mobility across particle spacings. Separate external clock slip from intrinsic switching.

### Required outputs
Locking regions, hold errors, switching errors and observed shape amplitude.

### Completion criteria
Demonstrate multiple preparations and a fixed reference at both readout phases or record failure.

### Dependencies
#16 and #22


## [WP3.3 · Disentangle input gain from trainable physical coupling](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/31)

### Scientific objective
Disentangle input gain from trainable physical coupling

### Physical hypothesis
Optimizing the encoder may explain the apparent effect of internal training.

### Method
Repeat gain-only, field-only and joint searches on matched budgets and held-out devices. Include nonzero measurement noise.

### Required outputs
Ablation curves and paired generalization errors.

### Completion criteria
Report comparison with a fixed physical network and digital nonlinear regression with input scale controlled.

### Dependencies
#10 and #11


## [WP6.3 · Reassess the 512-particle cluster under finite-size and fluid effects](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/32)

### Scientific objective
Reassess the 512-particle cluster under finite-size and fluid effects

### Physical hypothesis
Survival in short trajectories can overstate usable capacity for dense loads.

### Method
Repeat aperture and big runs with independent loading, longer windows, denser time steps, image forces and gas coupling.

### Required outputs
Loss curves, exposure limits and memory versus tracking budget.

### Completion criteria
Classify preparation overlap separately from later collisions and out-of-map exits.

### Dependencies
#19 and #20

## [WP5.4 · Distinguish paired-pulse switching from a reusable spiking element](https://github.com/snejokzboxik/coulomb-neuromorphic-computing/issues/33)

Test whether residual motion integrates pulses yet prevents a full reset. Compare labelled positions and velocities for single, short-gap and long-gap trials, repeated stimulation and an unforced neighbour. Publish trajectories, failure masks and uncertainty across devices. Classify recovery and propagation separately, including negative outcomes. Depends on #2, #13, #22 and, for hardware, #25.
