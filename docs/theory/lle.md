# The Lugiato–Lefever equation

<!-- type: theory -->

{py:obj}`kerrax.evolve` and {py:obj}`kerrax.steady_state` solve the mean-field
Lugiato-Lefever equation (LLE) of a pumped ring, written in SI units for the
spectrum $\tilde E_\mu$ of the intracavity field on the resonances $\mu$,

$$
t_R\frac{\partial\tilde E_\mu}{\partial t}=\Big[-\frac\theta2-i\delta_0
+L\hat D(\Omega_\mu)+i(t_R-T_w)\Omega_\mu\Big]\tilde E_\mu
+L\hat N_\mu(E)+\sqrt{\theta P}\,\delta_{\mu0},\qquad\Omega_\mu=\frac{2\pi\mu}{T_w}.
$$

$\hat D$ and $\hat N$ are the operators of [the GNLSE](gnlse.md), unchanged and
multiplied by the round-trip length $L$. This page defines each symbol, the
normalised form in which the soliton laws are written, and where the mean-field
equation stops holding. The numerical solution is on
[Steady states and Newton](steady-state.md) and [Time stepping](stepping.md).

## What is assumed

- One ring of length $L$, one point coupler with power coupling $\theta$ per
  pass, one mode family, one continuous-wave pump of power $P$.
- The field changes little in one round trip: the loss $\alpha L$, the
  coupling $\theta$, the detuning phase $|\delta_0|$, and the Kerr, Raman and
  shock phases accumulated per round trip are all small. Then the round-trip
  map can be replaced by a differential equation in slow time $t$.
- The dispersive phase of a round trip may be large, up to about $\pi$ over the
  occupied modes.
- The coupling is a scalar, and the loss is that of the waveguide.
- Dispersion is referenced to the pumped resonance $\omega_0$, not to the pump
  $\omega_p$.

## Conventions

- Detuning $\omega_0-\omega_p$ in rad/s, positive when the pump is red of the
  resonance; $\delta_0=t_R(\omega_0-\omega_p)$.
- The mode index $\mu$ is the signed FFT bin, positive towards blue.
- The intracavity field $E$ is in $\sqrt{\mathrm W}$ like the GNLSE envelope,
  and the mode power $|\tilde E_\mu|^2$ is in W with $\tilde E=\mathrm{ifft}(E)$.
- The pump field in the bus is $E_\mathrm{in}=\sqrt P$, real and positive; the
  through port is $E_\mathrm{out}=E_\mathrm{in}-\sqrt\theta\,E$.
- Dispersion is positive ($D_2>0$) when anomalous, $\beta_2<0$.

## The terms of the equation

**One bin per resonance.** The grid's $N$ points are $N$ resonances and its
window $T_w$ is the frame period, by default the round-trip time. The fast
time $\tau$ is the grid's time axis and the slow time $t$ counts round trips.
{py:obj}`kerrax.Resonator.grid` builds this grid, and the solvers refuse a
window with $|T_w/t_R-1|\ge1/N$: some bin would then sit nearer another
resonance than its own.

**Loss and detuning.** $-\theta/2$ is the coupling loss of the field, the
loss of the waveguide is the $-\alpha/2$ inside $\hat D$, and
$-i\delta_0$ is the detuning phase per round trip. The round-trip field
loss and the loaded linewidth are

$$
\alpha_\mathrm{tot}=\frac{\alpha L+\theta}2,\qquad
\kappa=\frac{2\alpha_\mathrm{tot}}{t_R}=\kappa_0+\kappa_\mathrm{ex},\quad
\kappa_0=\frac{\alpha L}{t_R},\ \kappa_\mathrm{ex}=\frac{\theta}{t_R}.
$$

**The frame term.** The physical round-trip time is $t_R=L\beta_1$, a traced
quantity, while $T_w$ is a fixed number of the grid. The term
$i(t_R-T_w)\Omega_\mu$ is the exact drift of the pattern across the window
that results from their difference. It vanishes at the design point and keeps
derivatives with respect to $L$ and the group index $n_g$ correct on a fixed
grid; without it a change of the free spectral range by a design variable
would be silently ignored.

**Round-trip dispersion.** With $D_1=2\pi/t_R$, the integrated dispersion is

$$
D_\mathrm{int}(\mu)=-\frac L{t_R}\big[\beta(\omega_0+\mu D_1)-\beta(\omega_0)-\beta_1\mu D_1\big],
\qquad D_2=-\frac{D_1^2\beta_2}{\beta_1}.
$$

**Coupled-mode numbers.** The coupled-mode description with $D_k$, $g_0$,
$\kappa_0$ and $\kappa_\mathrm{ex}$ is an exact rescaling of this equation:

$$
t_R=\frac{2\pi}{D_1},\quad n_g=\frac{ct_R}L,\quad
\beta_k=-\frac{t_RD_k}{LD_1^k},\quad
\gamma=\frac{g_0t_R^2}{\hbar\omega_0L},\quad
\alpha=\frac{\kappa_0t_R}L,\quad\theta=\kappa_\mathrm{ex}t_R .
$$

It is a constructor, {py:obj}`kerrax.Resonator.from_coupled_mode`; the equation
itself stays in round-trip form because a $D_\mathrm{int}$ measured on the
resonances equals the round-trip one only to first order in $\beta_2\Omega/\beta_1$.

## The normalised form

Keep only $\beta_2$ and the Kerr term, and set

$$
\psi=E\sqrt{\frac{\mathrm{Re}\,\gamma\,L}{\alpha_\mathrm{tot}}},\quad
\tau'=\frac{\alpha_\mathrm{tot}t}{t_R},\quad
\zeta_0=\frac{\delta_0}{\alpha_\mathrm{tot}}=\frac{2(\omega_0-\omega_p)}\kappa,\quad
d_2=\frac{D_2}\kappa=-\frac{L\beta_2D_1^2}{2\alpha_\mathrm{tot}},\quad
\phi=D_1\tau .
$$

The equation becomes

$$
\frac{\partial\psi}{\partial\tau'}=-(1+i\zeta_0)\psi+id_2\frac{\partial^2\psi}{\partial\phi^2}
+i|\psi|^2\psi+f,\qquad f^2=\frac{\mathrm{Re}\,\gamma\,L\,\theta P}{\alpha_\mathrm{tot}^3},
$$

the form of Coen et al. and Herr et al. {py:obj}`kerrax.Pump.from_normalised`
builds a pump from $f$ and $\zeta_0$. The threshold power is
$P_\mathrm{th}=\alpha_\mathrm{tot}^3/(\mathrm{Re}\,\gamma L\theta)$, where $f=1$.

**Flat states.** A homogeneous solution has $\rho=|\psi|^2$ with
$f^2=\rho[1+(\zeta_0-\rho)^2]$, a cubic. It has three real roots, the lower,
middle and upper branches, inside the bistable range, which exists for
$\zeta_0>\sqrt3$. {py:obj}`kerrax.homogeneous_state` solves the cubic with
two-photon loss included, where it reads
$(b^2+g^2)\rho^3+2(ab-dg)\rho^2+(a^2+d^2)\rho=\theta P$ with
$\rho=|E|^2$, $a=\alpha_\mathrm{tot}$, $b=L\,\mathrm{Im}\,\gamma$,
$g=L\,\mathrm{Re}\,\gamma$ and $d=\delta_0$.

**The soliton.** For anomalous dispersion and $\zeta_0>0$ the sech
approximation on the lower flat state is

$$
\psi\simeq\psi_\mathrm{bg}+\sqrt{2\zeta_0}\,\mathrm{sech}\!\big(\sqrt{\zeta_0/d_2}\,\phi\big)e^{i\phi_0},
\qquad\cos\phi_0=\frac{\sqrt{8\zeta_0}}{\pi f},
$$

so a soliton needs $f\ge\sqrt{8\zeta_0}/\pi$, that is $\zeta_0\le\pi^2f^2/8$.
{py:obj}`kerrax.soliton_ansatz` returns it as an initial guess. The test suite
walks a Newton soliton along $\zeta_0$ and finds the last solution within
$0.0132$ of $\pi^2f^2/8$ at $f^2=6$ and $f^2=12$, three times the largest
deviation measured, $0.0044$.

**Drift.** A localised pattern need not sit still in the frame of the grid.
Odd-order dispersion, Raman, shock and the frame term make it move by a delay
$v\,t_R$ per round trip, positive when slower, and the line spacing becomes
$f_\mathrm{rep}=(1-v)/T_w$ to first order in $v$.

## Where the mean-field equation holds

The mean-field LLE is the limit of the round-trip map
$E_{n+1}=\sqrt\theta E_\mathrm{in}+\sqrt{1-\theta}\,e^{-i\delta_0}\mathcal P_L[E_n]$,
with $\mathcal P_L$ the GNLSE propagation over $L$, as $\alpha_\mathrm{tot}\to0$
at fixed normalised parameters. The Ikeda test checks that the relative
difference of comb powers vanishes in proportion to $\alpha_\mathrm{tot}$
([LLE solitons and scans](../validation/lle.md)). kerrax does not check the
smallness conditions of the assumptions: they are the user's.

## Limits

- The pump offset is not in the equation. The drift of a localised state that
  it causes is omitted (a relative shift of the repetition rate of
  $1.6\times10^{-7}$ at $\zeta_0=30$); comb powers are unaffected.
- One continuous pump: no pulsed or multiple pumps.
- No thermal or free-carrier effects, no coupled mode families, no
  frequency-dependent coupling.
- A bound state of several solitons needs a time-stepped guess for
  Newton's method.

## References

- S. Coen, H. G. Randle, T. Sylvestre and M. Erkintalo, Opt. Lett. 38, 37
  (2013), [doi:10.1364/OL.38.000037](https://doi.org/10.1364/OL.38.000037).
- T. Herr et al., "Temporal solitons in optical microresonators", Nat.
  Photon. 8, 145 (2014),
  [doi:10.1038/nphoton.2013.343](https://doi.org/10.1038/nphoton.2013.343).
- C. Godey, I. V. Balakireva, A. Coillet and Y. K. Chembo, Phys. Rev. A 89,
  063814 (2014),
  [doi:10.1103/PhysRevA.89.063814](https://doi.org/10.1103/PhysRevA.89.063814).
- M. Karpov et al., Phys. Rev. Lett. 116, 103902 (2016),
  [doi:10.1103/PhysRevLett.116.103902](https://doi.org/10.1103/PhysRevLett.116.103902)
  and X. Yi et al., Opt. Lett. 41, 3419 (2016),
  [doi:10.1364/OL.41.003419](https://doi.org/10.1364/OL.41.003419): the
  generalised nonlinear operator in the round-trip equation.
