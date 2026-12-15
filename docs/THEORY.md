# Theory: models, statistics and decision logic

This document derives everything the code implements. Section numbers are referenced from the source
(`synth.py`, `stats.py`, `analyze.py`, `bidir.py`, `budget.py`). Equations render on GitHub.

## 1. Conventions

* Distances in metres, losses in one-way dB, reflectances in dB (≤ 0).
* **5 log display.** OTDRs show $y = 5\log_{10}P$. Because the pulse travels to a feature and back, a
  one-way loss of $\ell$ dB appears as a step of $\ell$ dB in this display, and a fibre of attenuation
  $\alpha$ dB/km appears as a slope of $-\alpha$ dB/km. All traces, thresholds and reported losses use it.
* **OTDR equation.** For a rectangular probe pulse of duration $\tau$ and spatial length
  $W = c\tau/(2n_g)$, the back-scattered power at distance $z$ (launched peak power $P_0 = 1$) is

$$P_{bs}(z) = \mathrm{BSC}_\tau\,K(z)\,T^2(z),\qquad \mathrm{BSC}_\tau = \mathrm{BSC}_{1\,\mathrm{ns}}\cdot\frac{\tau}{1\,\mathrm{ns}}$$

  with $T^2(z) = 10^{-2A(z)/10}$ the round-trip transmission ($A$ = accumulated one-way loss in dB) and
  $K(z)$ the local back-scatter capture relative to the reference fibre. Typical G.652 values at 1550 nm are
  $\mathrm{BSC}_{1\,\mathrm{ns}} \approx -82$ dB (so $-52$ dB for 1 µs) and $n_g \approx 1.468$; they are
  parameters, not constants.

### 1.1 Why splice loss is direction dependent

At a splice between fibres 1 and 2 with true (reciprocal) loss $\ell$ the display changes by
$-\ell + \tfrac12(K_{2,\mathrm{dB}} - K_{1,\mathrm{dB}})$. Define $\delta = \tfrac12(K_{1,\mathrm{dB}} - K_{2,\mathrm{dB}})$
(`bsc_step_db`). Then the step seen from A is $\ell + \delta$ and from B it is $\ell - \delta$. A one-way
measurement is therefore wrong by $\delta$ (typically a few hundredths of a dB, sometimes more than
$\ell$, which shows up as a negative "gainer"), whereas

$$\hat\ell = \tfrac12(\ell_{AB} + \ell_{BA}),\qquad \hat\delta = \tfrac12(\ell_{AB} - \ell_{BA})$$

are unbiased (section 8).

## 2. Pulse and receiver response (`stats.step_response`, `stats.spike_response`)

The instrument output is the plateau profile averaged over the pulse length $W$ (a boxcar) and then
band-limited by the receiver, modelled as a Gaussian of standard deviation $s = f_{rx} W$
(`rx_fraction` = 0.15). With $\Phi$ the standard normal CDF, $\varphi$ its density and
$\psi(t) = t\Phi(t) + \varphi(t)$:

$$\text{step response: } C(u) = \frac{s}{W}\Big[\psi\!\big(\tfrac{u}{s}\big) - \psi\!\big(\tfrac{u-W}{s}\big)\Big],\qquad
\text{reflection: } q(u) = \Phi\!\big(\tfrac{u}{s}\big) - \Phi\!\big(\tfrac{u-W}{s}\big)$$

$C$ rises from 0 to 1 starting at the event's leading edge $u=0$; $q$ is a unit-height pulse of width
$W$ (the derivative of $C$ times $W$). The **event position** reported by FiberLens is the leading edge, as
on an OTDR cursor: it equals the true position of the feature.

## 3. Reflections

A reflective feature of reflectance $R$ (linear) at $z_e$ returns a pulse of height $R\,T^2(z_e^-)$
(reflection happens at the interface, before the event's own loss). The back-scatter just before the event is
$P_b = \mathrm{BSC}_\tau T^2(z_e^-)$, so with $A$ the fitted spike amplitude above the back-scatter base,

$$R_{dB} = \mathrm{BSC}_{\tau,dB} + 10\log_{10}\frac{A}{P_b}$$

(`analyze._spike_props`). The back-scatter *underneath* the pulse moves from the pre- to the post-event level
while the pulse crosses a lossy event; the base is therefore modelled as
$P_b(i)(1-C(i-z_e)) + P_a(i)\,C(i-z_e)$ with $P_b, P_a$ from the lines on both sides. Ignoring this
under-estimated weak reflections on lossy events by up to 3 dB (found by the validation suite).
The absolute accuracy is limited by the knowledge of $\mathrm{BSC}$ (±1 dB is added to the reported sigma).

**Saturation.** The synthetic receiver clips at `saturation_reflectance_db` and adds an exponential recovery
tail of the clipped excess. Strong reflections (open fibre end, $-14.4$ dB Fresnel) therefore read as lower
bounds; the analyser flags them when the instrument's saturation level is in the trace header.

## 4. Ghosts (`synth.py`, `analyze._flag_ghosts`)

A pulse can bounce between two reflective features $i < j$ (the OTDR port counts as $i$ with
`port_reflectance_db`). After reflecting at $j$, at $i$ and at $j$ again it reaches the detector with delay of
$4 z_j - 2 z_i$, so the ghost appears at the **mirror image of $i$ about $j$**:

$$z_g = 2z_j - z_i,\qquad P_g = R_j^2 R_i\;T^2(z_j^-)\;T_{ij}^2$$

(for $i$ = port, $z_g = 2z_j$). The analyser flags a reflective feature as `ghost_suspected` when it sits at
such a position (within pulse width + receiver tolerance), shows no significant loss and is weaker than its
parent. Ghosts beyond the fibre end are ignored because no back-scatter exists there.

## 5. Dynamic range and noise (`synth.noise_sigma`)

With RMS noise $\sigma_n$ (linear power, after the receiver) the dynamic range in the 5 log display is
$\mathrm{DR} = 5\log_{10}(\mathrm{BSC}_\tau/\sigma_n)$. Pulse energy scales with $\tau$ and averaging reduces the
noise as $1/\sqrt{t}$, so

$$\mathrm{DR}(\tau,t) = \mathrm{DR}_{ref} + 5\log_{10}\frac{\tau}{\tau_{ref}} + 2.5\log_{10}\frac{t}{t_{ref}}$$

The synthetic noise is Gaussian, coloured by the receiver response (correlated over ≈ $2.5 s$), with variance
$\sigma_n^2 + \nu\sigma_n P(z)$ (a signal-dependent, shot-noise-like term, $\nu$ = `shot_noise_factor`) and a
positive baseline offset $b = 3\sigma_n$ that the analyser must remove. In the dB display the per-sample noise
is $\sigma_{dB} \approx 2.17\,\sigma_P/P$, which grows along the trace as the signal decays; the
"SNR margin" of an event is $5\log_{10}(P_{bs}/\sigma_n)$.

## 6. Detection statistics (`analyze._scan`, `analyze._combo`)

### 6.1 Noise estimation (`stats.estimate_local_noise`)

Let $d_k(i) = y_{i+k} - 2y_i + y_{i-k}$. It cancels any local straight line, and an event touches it only over a
footprint of about $W + 2k$ samples, so a **low percentile of $|d_K|$ per block of at least twice the footprint,
median-filtered over neighbouring blocks**, gives the local SD even where events are dense or at the edge of the
usable range. With $K$ beyond the correlation length, $\mathrm{Var}(d_K) = 6\sigma^2$.

For smaller lags $\mathrm{Var}(d_k) = 2\sigma^2(3 - 4\rho_k + \rho_{2k})$. Using the robust ratio
$s_k = \mathrm{SD}(d_k)/\mathrm{SD}(d_K)$ this is solved by back-substitution from $k = K-1$ down to 1:

$$\rho_k = \tfrac14\big(3 + \rho_{2k} - 3s_k^2\big)$$

The **variance-inflation factor** is $V = 1 + 2\sum_k \rho_k$. This estimator has no small-sample bias; the
block-residual estimator it replaced under-estimated $V$ by a factor 1.6, which made reported uncertainties
about 30 % too small (found by the calibration study, `docs/VALIDATION.md`).
A floor of 1 mdB (`noise_floor_db`, the OTDR data resolution) is added in quadrature to $\sigma$.

### 6.2 Step (loss) statistic

For every sample $k$, gap half-width $g$ and window length $n_w$, ordinary least-squares lines are fitted to the
$n_w$ samples left of $k - g$ and right of $k + g$ (prefix sums give every window in $O(1)$,
`stats.PrefixRegression`). Both lines are extrapolated to $k$ and

$$\Delta(k) = \hat y_R(k) - \hat y_L(k),\qquad \mathrm{Var}\,\Delta = \sigma^2 V\,(h_L + h_R),\qquad
h(x) = \frac1n + \frac{(x-\bar x)^2}{S_{xx}},\qquad z = \Delta / \sqrt{\mathrm{Var}\,\Delta}$$

Under the null hypothesis (no event) $z$ is approximately $\mathcal N(0,1)$. The scalar $V$ is exact for windows
much longer than the correlation length and slightly conservative otherwise.

* **Scales.** $g \in \{g_0, 3g_0, 8g_0\}$ with $g_0 = \lceil W/2 + 4s\rceil + 2$ samples and
  $n_w \in \{\tfrac12,1,2,4,8,16\}\cdot\max(24, g_0)$, subject to $n_w \ge g$ (extrapolating a short window across
  a long gap is ill-conditioned). The smallest gap localises events precisely; wider gaps are needed next to
  strong reflections whose recovery tail makes near windows inconsistent.
* **Window consistency.** A window is used only if its residual RMS is within
  $1 + 3.5/\sqrt{2n/V}$ times $\sigma$. A step *inside* a window would otherwise bias the line.
* **Explained wide-gap runs.** A run of centres $a..b$ detected with gap $g$ can be caused by any event in
  $[a-g, b+g]$; it is discarded if a precisely localised feature already lies there.
* **Re-evaluation.** Features are re-tested from strong to weak with the whole span (gap and both windows) free
  of stronger events; this removes the side lobes that appear next to large steps.
* **Threshold.** $z \ge 5.5$ and $|\Delta| \ge 0.02$ dB, then **confirmation**: the final least-squares loss must
  satisfy $|\ell|/\sigma_\ell \ge 4$ (weak features are dropped and the sections re-fitted).

### 6.3 Reflection statistic

With the pulse shape $q$ sampled at the pixel pitch, the amplitude of $q$ above each of the two lines at the
candidate centre is $A_{L,R} = (q\!\star\!y - \hat y_{L,R}\sum q - \hat b_{L,R}\sum jq)/\sum q^2$, and
$z_{sp} = \min(z_L, z_R)$. A loss *ramp* is below one line and above the other, so it can never be mistaken for
a reflection. Near the end of the usable range only the left line exists and $z_L$ is used. The feature centre
is taken from the half-height point of the rising edge (the matched-filter plateau of a saturating reflection
extends into its tail and would shift the centre late).

## 7. Measurement

### 7.1 Least-squares approximation (LSA)

After grouping, each section between two events is fitted by a straight line (nearest ≤ 800 samples to the
event). The loss at the event leading edge $z_e$ is

$$\ell = \hat y_L(z_e) - \hat y_R(z_e),\qquad
\sigma_\ell^2 = \sigma_L^2 V h_L(z_e) + \sigma_R^2 V h_R(z_e) + \sigma_{floor}^2$$

where $\sigma_{floor}$ = 1 mdB. For sections with fewer than 40 samples the slope is fixed to the weighted median
attenuation of the long sections and only the intercept is fitted, adding $(z_e - \bar x)^2\sigma_{\hat\alpha}^2$
(flag `fixed_slope`). Fewer than 6 samples → the features form an `unresolved_cluster` that reports the total loss.

### 7.2 Position of a loss event

The leading edge is found by fitting the pulse-smoothed ramp (section 2) between the two lines in the power
domain; the uncertainty comes from the curvature of the $\chi^2$ and the distance-scale (index) uncertainty
is added ($7\cdot10^{-4}$ relative by default). A poor $\chi^2$ flags `poor_step_fit`.

### 7.3 Dead zones and recovery (`analyze._recover`)

After a reflection the trace is above the back-scatter line until the receiver recovers. The recovery point is
the last sample whose residual to the far-side line exceeds `recovery_tol_db` (0.05 dB) or $3\sigma$; the far
line is found by moving a window forward until it is consistent with a straight line. The distance to that point
is the attenuation dead zone; if it exceeds $2.5W$ the event is flagged
`extended_dead_zone(events_inside_cannot_be_resolved)` and the verifier will not trust a loss that could
contain a neighbouring event.

### 7.4 The far end

The usable range ends where the *median-filtered* smoothed signal stays below $6\sigma_n$ (ghosts beyond the
end are narrow and do not move it). The end feature is the first feature after which no back-scatter-like
section (straight, shallow, above the floor) exists; features beyond it (ghosts, recovery-tail artefacts) are
not events. A non-reflective end is located by the 50 % crossing of the drop relative to the extrapolated line.
`end_uncertain` is raised when less than 10× the noise remains at the end (it may be a dynamic-range limit).

## 8. Bidirectional analysis (`bidir.py`)

Events of the A→B and B→A analyses are matched by one-to-one assignment on position (reverse positions are
mapped with $z_A = L_f(1 - z_B/L_r)$ so a different index setting cancels). For a pair, $\hat\ell$ and
$\hat\delta$ follow from section 1.1 with $\sigma = \tfrac12\sqrt{\sigma_{AB}^2 + \sigma_{BA}^2}$.
An event found in one direction only is **measured at the mapped position in the other trace by guided LSA**
(`analyze.forced_loss`), even though it was below the detection threshold there; this is what makes weak splices
with a large $\delta$ measurable. The bias-free span loss is $\sum\hat\ell_i + \bar\alpha\,(L - z_1)$, because
the one-way span loss contains $\sum\delta_i$.

## 9. Minimum detectable loss

The smallest standard deviation of $\Delta$ over all valid scales at position $z$ gives
$\mathrm{MDL}(z) = z_{detect}\,\min \sigma_\Delta(z)$ (`AnalysisResult.mdl_at`). It rises towards the end of the
trace as the SNR falls and is used by the verifier to decide whether an expected, undetected splice is
*provably* below its limit.

## 10. Acceptance verdicts (`budget.py`)

For a value $x\pm s$ and an upper limit $L$ with $k$ = `decision_sigma` (default 2):
`PASS` if $x + ks \le L$, `FAIL` if $x - ks > L$, otherwise `MARGINAL`. The overall verdict is `FAIL` if any
check fails, else `INCONCLUSIVE` if anything is marginal or unverified, else `PASS`.

* A unidirectional splice loss has $0.05$ dB added in quadrature (unknown $\delta$), so a one-way 0.11 dB
  reading against a 0.10 dB limit is `MARGINAL`, not `FAIL`.
* An expected event that is not detected is `UNVERIFIED` if it lies in the launch dead zone, in the dead zone of
  another reflection, beyond the usable range or beyond the measured far end. It is a `FAIL` for a connector
  (a PC/UPC connector always reflects), and a `PASS` for a splice if the local MDL is below the loss limit.
* If no noise floor was found, `FAIL`s from global or unexpected-event checks are downgraded to `MARGINAL`
  because the usable range and far end are unreliable.
