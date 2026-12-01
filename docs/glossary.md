# Glossary

<!-- type: supporting -->

The terms the docstrings and pages use, one entry each; every entry links to a page that uses the term.

Band
:   The span of absolute frequencies that a dispersion table covers. See [Tabulated dispersion](howto/dispersion-table.md).

Chirp parameter
:   $C$, defined by the instantaneous frequency offset $C\,T/T_0^2$ of a pulse; $C>0$ is an up-chirp. See [Conventions](conventions.md).

Comb power
:   The through-port power $|\sqrt P\,\delta_{\mu0}-\sqrt\theta\,\tilde E_\mu|^2$ of comb line $\mu$, in W. See [A soliton microcomb](tutorials/soliton-comb.ipynb).

Continuation
:   A sequence of steady-state solves along a parameter, each started from the previous steady state. See [Follow a soliton in detuning](howto/continuation.md).

Coupled-mode parameters
:   The numbers $D_1$, $D_\mathrm{int}$ (or $D_k$), $g_0$, $\kappa_0$ and $\kappa_\mathrm{ex}$ at the pumped resonance, an exact rescaling of a resonator. See [Rings from D1, D2, κ](howto/coupled-mode.md).

Coupling
:   $\theta$, the fraction of power transferred between bus and resonator per pass of the coupler. See [The Lugiato–Lefever equation](theory/lle.md).

Detuning
:   The offset $\omega_0-\omega_p$ of the pumped resonance above the pump, in rad/s; positive is red-detuned (pump below resonance). See [The Lugiato–Lefever equation](theory/lle.md).

Detuning scan
:   A detuning that varies linearly in slow time between two given times and is held constant outside them. See [Soliton steps in a scan](tutorials/soliton-steps.ipynb).

Dispersion coefficients
:   The Taylor coefficients $\beta_k=\mathrm{d}^k\beta/\mathrm{d}\omega^k$ at the carrier, for $k\ge2$, in $\mathrm{s}^k$/m. See [The GNLSE](theory/gnlse.md).

Dispersion length
:   $L_D=T_0^2/|\beta_2|$, the distance over which dispersion changes a pulse of width $T_0$ appreciably. See [The GNLSE](theory/gnlse.md).

Dispersion table
:   Samples of the phase constant and power attenuation over a band of absolute angular frequencies. See [Tabulated dispersion](howto/dispersion-table.md).

Dispersive wave
:   A spectral peak of a soliton comb at the mode $\mu$ where the integrated dispersion cancels the detuning and drift terms. See [A soliton microcomb](tutorials/soliton-comb.ipynb).

Drift
:   $v$, the extra delay per round trip of a stationary intracavity pattern, as a fraction of the time window; positive when slower. See [The Lugiato–Lefever equation](theory/lle.md).

Energy spectral density
:   $|\tilde A(\Omega)|^2$ in J/Hz, the quantity to compare across codes; never compare complex spectra. See [Conventions](conventions.md).

Envelope
:   The slowly varying complex amplitude $A(z,T)$ of a mode about the carrier, with $|A|^2$ the cycle-averaged power in W. See [Conventions](conventions.md).

Fast time
:   $\tau$, time within one round trip, in the frame that repeats at the time window; it is the grid's time axis for a resonator. See [The Lugiato–Lefever equation](theory/lle.md).

Free spectral range
:   $D_1/2\pi=1/t_R$ in Hz, the spacing of the resonances at the pumped resonance. See [The Lugiato–Lefever equation](theory/lle.md).

Goldstone mode
:   The zero eigenvalue of a localised steady state's Jacobian, along $\partial_\tau E$, from translation symmetry. See [Steady states and Newton](theory/steady-state.md).

Grid
:   The paired periodic samples of retarded time (fast time in a resonator) and offset frequency, plus the carrier. See [Grid and accuracy](howto/grid-and-accuracy.md).

Group index
:   $n_g=c\beta_1$, the ratio of $c$ to the group velocity at the carrier; it sets the round-trip time $t_R=Ln_g/c$. See [Rings from D1, D2, κ](howto/coupled-mode.md).

Homogeneous state
:   A flat steady intracavity field, a root of the cubic in intracavity power; there are three branches inside the bistable range. See [Steady states and Newton](theory/steady-state.md).

Ikeda map
:   The round-trip map (propagation over $L$, then the coupler) that the mean-field LLE approximates to first order in the round-trip loss. See [LLE solitons and scans](validation/lle.md).

Integrated dispersion
:   $D_\mathrm{int}(\mu)$, the round-trip phase mismatch of comb line $\mu$ divided by $t_R$, in rad/s; positive is anomalous. See [Rings from D1, D2, κ](howto/coupled-mode.md).

Intracavity field
:   $E(t,\tau)$, the envelope circulating in the resonator just after the coupler, with $|E|^2$ in W. See [The Lugiato–Lefever equation](theory/lle.md).

Kerr shift per photon
:   $g_0=\hbar\omega_0\gamma L/t_R^2$ in rad/s, complex like $\gamma$; it uses the group index, not the phase index. See [Rings from D1, D2, κ](howto/coupled-mode.md).

Linear operator
:   $\hat D(\Omega)$, the dispersion and loss acting on the spectrum. See [The GNLSE](theory/gnlse.md).

Linewidth
:   $\kappa=\kappa_0+\kappa_\mathrm{ex}$, the loaded energy decay rate of a resonance in rad/s. See [The Lugiato–Lefever equation](theory/lle.md).

Mode index
:   $\mu$, the signed integer that labels resonances from the pumped one, with offset frequency $2\pi\mu/T_w$; $\mu>0$ is bluer. See [The Lugiato–Lefever equation](theory/lle.md).

Mode power
:   $|\tilde E_\mu|^2$ in W, the intracavity power in resonance $\mu$. See [A soliton microcomb](tutorials/soliton-comb.ipynb).

Nonlinear coefficient
:   The complex $\gamma$ in 1/(W m); the real part is the Kerr phase and the imaginary part is two-photon loss. See [Two-photon absorption](howto/two-photon-absorption.md).

Nonlinear length
:   $L_\mathrm{NL}=1/(\mathrm{Re}\,\gamma\,P_0)$, the distance over which the Kerr phase reaches one radian at peak power $P_0$. See [The GNLSE](theory/gnlse.md).

Normalised detuning
:   $\zeta_0=2(\omega_0-\omega_p)/\kappa$, the detuning in units of the half linewidth. See [The Lugiato–Lefever equation](theory/lle.md).

Normalised pump
:   $f=\sqrt{\mathrm{Re}\,\gamma L\theta P/\alpha_\mathrm{tot}^3}$, the pump amplitude in the units of the normalised LLE; $f=1$ is the modulation-instability threshold. See [The Lugiato–Lefever equation](theory/lle.md).

Offset frequency
:   $\Omega=\omega-\omega_0$; positive is bluer. See [Conventions](conventions.md).

Phase constant
:   The real $\beta(\omega)$ in rad/m: the phase a guided mode advances per length. See [Conventions](conventions.md).

Photon lifetime
:   $1/\kappa$, in s. See [The Lugiato–Lefever equation](theory/lle.md).

Photon number
:   $\sum_k|\tilde A_k|^2/\omega_k$ over the bins with $\omega_k>0$; Kerr, Raman and self-steepening together conserve it. See [The GNLSE](theory/gnlse.md).

Pinning template
:   The fixed field that a steady state is held against, so that it cannot slide in fast time. See [Steady states and Newton](theory/steady-state.md).

Planner
:   The gradient-free pass that chooses the step schedule from the local error estimate. See [Gradients through the solvers](theory/gradients.md).

Power attenuation
:   $\alpha$ in 1/m; the field decays at $\alpha/2$. See [Conventions](conventions.md).

Pulse energy
:   $\sum|A|^2\Delta t$ over the time window; Kerr and Raman without self-steepening conserve it. See [The GNLSE](theory/gnlse.md).

Pump
:   The continuous-wave input in the bus at $\omega_p$, with field $\sqrt P$ and power $P$ in W. See [The Lugiato–Lefever equation](theory/lle.md).

Pumped resonance
:   The resonance nearest the pump, at the carrier $\omega_0$; it has mode index 0. See [The Lugiato–Lefever equation](theory/lle.md).

Raman decay time
:   The longest decay time of a Raman response; a propagation's time window should be at least ten times it. See [Raman response](theory/raman.md).

Raman fraction
:   $f_R$, the share of $\mathrm{Re}\,\gamma$ carried by the delayed (nuclear) response; it never applies to $\mathrm{Im}\,\gamma$. See [Choose a Raman model](howto/raman-model.md).

Raman response
:   $h_R(t)$ or $\tilde H_R(\Omega)$, a causal real kernel with $\int h_R\,\mathrm{d}t=1$. See [Raman response](theory/raman.md).

Raman self-frequency shift
:   The red offset of a soliton's spectral centroid caused by the Raman response. See [Soliton fission and Raman shift](tutorials/raman-shift.ipynb).

Raman time
:   $T_R=f_R\int t\,h_R\,\mathrm{d}t$, the first moment of the delayed response. See [Raman response](theory/raman.md).

Reference radius
:   gfem's radius $R$ of the arc along which a bent mode's per-length values are given; a resonator built from it has $L=2\pi R$. See [Waveguides from gfem](howto/from-gfem.md).

Repetition rate
:   $f_\mathrm{rep}=(1-v)/T_w$ in Hz, the line spacing of the comb in the through port. See [A soliton microcomb](tutorials/soliton-comb.ipynb).

Replay
:   The propagation that retraces a given step schedule; it is the computation that gets differentiated. See [Gradients through the solvers](theory/gradients.md).

Resonator
:   A closed loop of waveguide coupled to a bus waveguide at one point coupler, described by its waveguide, round-trip length and coupling. See [The Lugiato–Lefever equation](theory/lle.md).

Retarded time
:   $T=t-\beta_1z$, time in the frame that moves at the carrier's group velocity. See [Conventions](conventions.md).

Round-trip length
:   $L$, the length of waveguide in one round trip, in m. See [The Lugiato–Lefever equation](theory/lle.md).

Round-trip loss
:   $\alpha_\mathrm{tot}=(\alpha L+\theta)/2$, the field loss per round trip. See [The Lugiato–Lefever equation](theory/lle.md).

Round-trip time
:   $t_R=L\beta_1=2\pi/D_1$, the group delay of one round trip at the carrier, in s. See [The Lugiato–Lefever equation](theory/lle.md).

Segment
:   The stretch of the evolution variable between two consecutive snapshots: $z$ along a waveguide, slow time in a resonator. See [Time stepping](theory/stepping.md).

Shock factor
:   $(1+\Omega/\omega_0)$, the factor on the nonlinear term in the spectrum that models self-steepening. See [The GNLSE](theory/gnlse.md).

Shock time
:   $\tau_\mathrm{shock}$, the coefficient of $\Omega$ in the shock factor; the default is $1/\omega_0$. See [The GNLSE](theory/gnlse.md).

Slow time
:   $t$, laboratory time over many round trips, in s. See [The Lugiato–Lefever equation](theory/lle.md).

Snapshot position
:   A $z$ (or, in a resonator, a slow time $t$) at which the envelope is saved; the last one is the propagation length. See [Time stepping](theory/stepping.md).

Soliton existence range
:   The detunings at a given normalised pump where a single dissipative Kerr soliton exists; it ends near $\zeta_0=\pi^2f^2/8$. See [LLE solitons and scans](validation/lle.md).

Soliton order
:   $N=\sqrt{L_D/L_\mathrm{NL}}$; the soliton period is $z_0=\frac{\pi}{2}L_D$. See [Soliton fission and Raman shift](tutorials/raman-shift.ipynb).

Soliton step
:   A drop in through-port transmission during a detuning scan, when the number of intracavity solitons changes. See [Soliton steps in a scan](tutorials/soliton-steps.ipynb).

Spectral width
:   The RMS width $\sqrt{\sum\mu^2|\tilde E_\mu|^2/\sum|\tilde E_\mu|^2}$ in modes; below $10^{-8}$ a steady state counts as flat. See [Steady states and Newton](theory/steady-state.md).

Spectrum
:   $\tilde A(\Omega)=\int A(T)e^{i\Omega T}\mathrm{d}T$ of an envelope; $|\tilde A|^2$ is energy per hertz. See [Conventions](conventions.md).

Steady-state residual
:   The largest entry of the stationary right-hand side and pinning row, relative to the largest per-mode sum of term sizes; dimensionless. See [Steady states and Newton](theory/steady-state.md).

Step budget
:   `max_steps`, the number of step slots available per segment. See [Grid and accuracy](howto/grid-and-accuracy.md).

Step block
:   A group of about $\sqrt{\mathtt{max\_steps}}$ consecutive step slots of one segment, which reverse mode stores and recomputes as a unit. See [Gradients through the solvers](theory/gradients.md).

Step schedule
:   The accepted step lengths of a propagation or evolution, stored as fractions of each segment's length. See [Gradients through the solvers](theory/gradients.md).

Table band
:   The angular-frequency interval $[\omega_\mathrm{min},\omega_\mathrm{max}]$ of a tabulated quantity; outside it $\beta$ continues linearly and $\alpha$ stays constant. See [Tabulated dispersion](howto/dispersion-table.md).

Taylor test
:   A check that $|J(x+\varepsilon v)-J(x)-\varepsilon\langle g,v\rangle|$ falls as $\varepsilon^2$, on a frozen step schedule. See [Gradients through the solvers](theory/gradients.md).

Threshold power
:   $P_\mathrm{th}=\alpha_\mathrm{tot}^3/(\mathrm{Re}\,\gamma L\theta)$ in W, the pump power at which modulation instability starts. See [The Lugiato–Lefever equation](theory/lle.md).

Through port
:   The bus output after the coupler, $E_\mathrm{out}=E_\mathrm{in}-\sqrt\theta\,E$. See [The Lugiato–Lefever equation](theory/lle.md).

Time window
:   The periodic span $T_w=N\Delta t$ of the grid. See [Grid and accuracy](howto/grid-and-accuracy.md).

Two-photon loss
:   $\mathrm{Im}\,\gamma\,P$, a field attenuation (the power decays at twice that rate); $2\,\mathrm{Im}\,\gamma=\beta_\mathrm{TPA}/A_\mathrm{eff}$. See [Two-photon absorption](howto/two-photon-absorption.md).

Vacuum noise
:   Half a photon per mode with random phase, used as an initial field. See [A soliton microcomb](tutorials/soliton-comb.ipynb).

Waveguide
:   The guiding medium per unit length (dispersion, power attenuation, nonlinear coefficient, Raman response, shock time), independent of the grid. See [The GNLSE](theory/gnlse.md).
