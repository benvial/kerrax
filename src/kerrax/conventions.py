r"""Conventions of kerrax: units, signs, Fourier transforms, precision, resonators.

This page is documentation only. Each section is self-contained.

1. Units
--------

SI throughout, no internal rescaling: $z$ in m, $T$ in s, $\Omega$ and
$\omega_0$ in rad/s, frequencies in Hz, wavelengths in m, $\beta_k$ in
s$^k$/m, $\gamma$ in 1/(W m), $\alpha$ in 1/m, the envelope $A$ in
$\sqrt{\mathrm{W}}$. Conversions: $1\ \mathrm{ps}^2/\mathrm{km}=10^{-27}\
\mathrm{s}^2/\mathrm{m}$, $1\ \mathrm{ps}^3/\mathrm{km}=10^{-39}\
\mathrm{s}^3/\mathrm{m}$; a loss in dB/m converts with ``alpha_from_db``.

2. Time dependence and envelope
-------------------------------

The physical field of one mode is
$\mathrm{Re}\{A(z,T)\,F(x,y)\,e^{i(\beta_0z-\omega_0t)}\}$, with $|A|^2$ the
cycle-averaged power in W. The equation is

$$
\frac{\partial A}{\partial z}=\hat DA+i\gamma\Big(1+\frac{i}{\omega_0}
\frac{\partial}{\partial T}\Big)\Big[A\big((1-f_R)|A|^2+f_R\,h_R*|A|^2\big)\Big],
$$

the convention of Agrawal and of Dudley, Genty and Coen (Rev. Mod. Phys. 78,
2006).

3. Retarded time
----------------

$T=t-\beta_1z$ with $\beta_1=\mathrm{Re}\,\mathrm{d}\beta/\mathrm{d}\omega$ at the
carrier $\omega_0$: the frame moves at the group velocity at the carrier. The
imaginary part of a complex slope is a loss slope and belongs in
$\alpha(\Omega)$, never in the frame. A Taylor dispersion starts at $\beta_2$;
a tabulated $\beta(\omega)$ has $\beta_0+\beta_1\Omega$ removed. In a resonator
the grid's time axis is the fast time $\tau$ instead (§12).

4. Fourier transform and spectra
--------------------------------

With $A(T)=\frac1{2\pi}\int\tilde A(\Omega)e^{-i\Omega T}\mathrm{d}\Omega$ the
forward transform is $\tilde A(\Omega)=\int A(T)e^{+i\Omega T}\mathrm{d}T$, whose
discrete kernel is that of ``ifft``. The public spectrum is

$$
\tilde A(\Omega_k)=N\,\Delta t\;\mathrm{ifft}(A)_k\,e^{i\Omega_kT_0},
$$

with $T_0$ the first time sample: the phase factor accounts for the centred
time grid, so a group delay read off the spectral phase is not off by half a
window. Units are $\sqrt{\mathrm{W}}\,$s and $|\tilde A|^2$ is the energy
spectral density in J/Hz, with $\int|A|^2\mathrm{d}T=\int|\tilde A|^2\mathrm{d}f$.
Per unit wavelength the density is $|\tilde A|^2c/\lambda^2$ in J/m.
$\Omega=\omega-\omega_0$, so $\Omega>0$ is bluer and
$\lambda=2\pi c/(\omega_0+\Omega)$. The solvers use the raw ``ifft`` and
``fft`` (the factor cancels), so complex spectra differ from other GNLSE codes
by that phase factor; power spectra agree.

5. Grid
-------

A ``Grid`` has $N$ points (any $N\ge2$; powers of two are fastest), a time
window $T_w$ and a carrier (vacuum wavelength, or a frequency through
``Grid.from_frequency``). Then $\Delta t=T_w/N$ (periodic, no end point),
$T_n=(n-\lfloor N/2\rfloor)\Delta t$ increasing with $T=0$ at index
$\lfloor N/2\rfloor$, $\Omega_k=2\pi\,\mathrm{fftfreq}(N,\Delta t)_k$ and
$\Delta\Omega=2\pi/T_w$. Every frequency-axis array (the axis itself, every
spectrum, a user's $\alpha(\Omega)$ on the grid) is in natural FFT order, so a
shift cannot be applied twice or to one side only; use ``numpy.fft.fftshift``
on both axis and data for plots. The grid may reach $\Omega\le-\omega_0$ (a
wide grid around a short carrier): absolute frequencies then go negative, the
wavelength axis is NaN there, and nothing is raised. For a resonator, $N$ is
the number of resonances and $T_w$ the frame period (§12).

6. Dispersion and loss
----------------------

$$
\hat D(\Omega)=i\big[\beta(\omega_0+\Omega)-\beta_0-\beta_1\Omega\big]
-\frac{\alpha(\Omega)}2=i\sum_{k\ge2}\frac{\beta_k}{k!}\Omega^k-\frac{\alpha(\Omega)}2,
$$

with $\alpha$ the power attenuation coefficient in 1/m. $\beta_2>0$ is normal
dispersion, $\beta_2<0$ anomalous. The Taylor sum is evaluated in Horner form
(a naive $\Omega^{20}$ overflows double precision on a wide grid).

Outside a tabulated band, $\beta$ continues linearly from each band edge (the
edge value and slope: no dispersion is invented, only a delay relative to the
frame), $\alpha$ holds its end value, and $\gamma$ is evaluated only at the
carrier, which must lie inside its table. No warning is raised for a grid wider
than a table; the propagation result reports the energy outside the band.

7. Kerr nonlinearity
--------------------

$\gamma$ is complex in 1/(W m): $\mathrm{Re}\,\gamma$ is the Kerr phase,
$\mathrm{Im}\,\gamma\ge0$ the two-photon loss. The self-steepening factor is
$(1+\Omega/\omega_0)$ in the spectrum, i.e. $1+\tau_\mathrm{shock}\Omega$ with
$\tau_\mathrm{shock}=1/\omega_0$ by default; it is clipped,
$\max(1+\tau_\mathrm{shock}\Omega,0)$, so spectral content at
$\omega_0+\Omega\le0$ (non-physical frequencies of a wide grid) cannot grow.
The Raman response multiplies the real part of $\gamma$ only, through the
fraction $f_R$; the two-photon loss is instantaneous.

The invariants to check a run against, for a lossless waveguide
($\alpha=0$, $\mathrm{Im}\,\gamma=0$) and up to the solver tolerance: with
self-steepening off ($\tau_\mathrm{shock}=0$) and no Raman the energy
$\int|A|^2\mathrm{d}T$ is conserved; with self-steepening on (the default) it
is the photon number
$\int|\tilde A|^2/(\omega_0+\Omega)\,\mathrm{d}\Omega$ that is conserved,
also with Raman, which hands energy to the medium (the energy of a Raman
soliton decreases while its photon number does not).

8. Precision
------------

Importing kerrax enables ``jax_enable_x64`` for the whole process, before any
kerrax array exists, and everything computes in float64/complex128: single
precision puts the spectral floor near $-130$ dB after $10^3$ steps (a
supercontinuum spans more than 100 dB) and SI dispersion coefficients underflow
in float32. If x64 is switched off afterwards, kerrax raises ``RuntimeError``
at call time rather than running in single precision.

9. Gradients of complex inputs
------------------------------

For a real loss $L$ and a complex leaf $z=x+iy$, ``jax.grad`` returns
$\partial L/\partial x-i\,\partial L/\partial y$, the conjugate of the ascent
direction; gradient descent is $z\leftarrow z-\eta\,\overline{g}$ (or split $z$
into real and imaginary parts). Differentiable inputs are real wherever the
physics is real ($\beta_k$, $\alpha$, lengths, pulse parameters); $\gamma$ may
be real or complex, and a real $\gamma$ has a real gradient. In a resonator the
complex leaves are $\gamma$ of its waveguide and $g_0$ of
``Resonator.from_coupled_mode``; the pump power, detuning, coupling, length and
group index are real.

10. Coming from $e^{+i\omega t}$ codes
--------------------------------------

A code in $e^{+i\omega t}$ (Kerr term $-i\gamma|E|^2E$) describes the same field
with $A_+=\overline A$:

- envelope $A_+(T)$ becomes $\overline{A_+(T)}$;
- spectrum (same $\Omega$ labels) $\tilde A_+(\Omega)$ becomes
  $\overline{\tilde A_+(\Omega)}$, and $|\tilde A|^2$ is unchanged;
- Kerr coefficient $\gamma_+$ ($\mathrm{Im}\,\gamma_+\le0$ for two-photon
  loss) becomes $\gamma=\overline{\gamma_+}$;
- real $\beta_k$, $\alpha$, $T$, $z$, $\omega_0$ are unchanged.

11. From gfem
-------------

gfem's mode results use $e^{+i\omega t}$ with complex $\beta_k$: real part
$\beta^{(k)}$, imaginary part $-\alpha_f^{(k)}$ ($\alpha_f$ the field
attenuation). kerrax's inputs are real: $\beta_k=\mathrm{Re}\,\beta_k^\mathrm{gfem}$,
$\beta_1=\mathrm{Re}\,n_g/c$, and the power attenuation is
$\alpha(\omega)=2\,\mathrm{Re}\,\gamma^\mathrm{gfem}(\omega)$ with Taylor
coefficients $-2\,\mathrm{Im}\,\beta_k^\mathrm{gfem}$. gfem's nonlinear
coefficient is already in the $e^{-i\omega t}$ convention: copy it, do not
conjugate.

12. Resonators: equation and grid
---------------------------------

$$
t_R\frac{\partial\tilde E_\mu}{\partial t}=\Big[-\frac\theta2-i\delta_0
+L\hat D(\Omega_\mu)+i(t_R-T_w)\Omega_\mu\Big]\tilde E_\mu
+L\hat N_\mu(E)+\sqrt{\theta P}\,\delta_{\mu0}.
$$

- $E(t,\tau)$ is the intracavity field just after the coupler in
  $\sqrt{\mathrm{W}}$, in slow time $t$ and fast time $\tau$ (a position within
  the round trip), both in s. $L\hat D$ and $L\hat N$ are §6 and §7 over one round
  trip; $t_R=L\beta_1$ is the physical round-trip time.
- The grid's $N$ bins are $N$ resonances. Its window $T_w$ is the frame period,
  by default $t_R$ (``Resonator.grid``), and its carrier is the pumped resonance
  $\omega_0$, never the pump.
- The term $i(t_R-T_w)\Omega_\mu$ keeps derivatives with respect to $L$ and $n_g$
  right on a fixed grid. A grid with $|T_w/t_R-1|\ge1/N$ is refused: some bin would
  sit nearer another resonance than its own.
- Mode powers are $|\tilde E_\mu|^2$ in W with $\tilde E=\mathrm{ifft}(E)$, so that
  $\sum_\mu|\tilde E_\mu|^2=\langle|E|^2\rangle_\tau$. This is a power per line,
  unlike the energy spectral density of §4: a periodic field has lines, not a
  density.
- The Raman convolution wraps around the round trip, which is physical: the window
  rule of §7 does not apply.

13. Resonators: signs
---------------------

- The detuning is $\omega_0-\omega_p$ in rad/s, positive when the pump is red of
  the resonance; $\delta_0=t_R(\omega_0-\omega_p)$.
- The mode index $\mu$ is the signed FFT bin, $\Omega_\mu=2\pi\mu/T_w$, so
  $\mu>0$ is bluer; natural FFT order everywhere.
- The round-trip integrated dispersion is
  $D_\mathrm{int}(\mu)=-\frac{L}{t_R}[\beta(\omega_0+\mu D_1)-\beta(\omega_0)
  -\beta_1\mu D_1]$ with $D_1=2\pi/t_R$, positive when anomalous;
  $D_2=-D_1^2\beta_2/\beta_1$.
- The pump field $E_\mathrm{in}=\sqrt P$ is real and positive, which fixes the
  absolute phase; the through port is $E_\mathrm{out}=E_\mathrm{in}-\sqrt\theta E$.
- The drift $v$ is the extra delay per round trip as a fraction of $t_R$, positive
  when slower, and the line spacing is $f_\mathrm{rep}=(1-v)/T_w$, first order in
  $v$.
- Codes in $e^{+i\omega t}$: §10 applies to $E$. Herr's $e^{+i\mu\phi}$ azimuth
  is $\phi=-D_1\tau$.

14. Resonators: losses, coupling, normalised numbers
----------------------------------------------------

- The round-trip field loss is $\alpha_\mathrm{tot}=(\alpha L+\theta)/2$ and the
  loaded linewidth $\kappa=2\alpha_\mathrm{tot}/t_R=\kappa_0+\kappa_\mathrm{ex}$,
  with $\kappa_0=\alpha L/t_R$ and $\kappa_\mathrm{ex}=\theta/t_R$, all at
  $\omega_0$. Critical coupling is $\theta=\alpha L$.
- From an intrinsic quality factor, $\kappa_0=\omega_0/Q_i$, i.e.
  $\alpha=\omega_0n_g/(cQ_i)$: kerrax takes $\alpha$, not $Q_i$.
- The normalised detuning is $\zeta_0=2(\omega_0-\omega_p)/\kappa$ and the
  normalised pump $f^2=\mathrm{Re}\,\gamma L\theta P/\alpha_\mathrm{tot}^3$, with
  the threshold power
  $P_\mathrm{th}=\alpha_\mathrm{tot}^3/(\mathrm{Re}\,\gamma L\theta)$ at $f=1$.
- A gradient is taken at fixed $P$, $\omega_0-\omega_p$, $\theta$, $\alpha$ and
  (Taylor dispersion) $n_g$: the laser follows the resonance. Through
  ``Pump.from_normalised`` it is taken at fixed $f$ and $\zeta_0$ instead.

15. Coupled-mode numbers and gfem rings
---------------------------------------

- Every rate and $D$ is in rad/s; only ``carrier_frequency`` and
  ``free_spectral_range`` are in Hz. Multiply values in GHz or MHz by
  $2\pi\times10^9$ or $2\pi\times10^6$.
- The rescaling is exact: $t_R=2\pi/D_1$, $n_g=ct_R/L$,
  $\beta_k=-t_RD_k/(LD_1^k)$, $\gamma=g_0t_R^2/(\hbar\omega_0L)$,
  $\alpha=\kappa_0t_R/L$ and $\theta=\kappa_\mathrm{ex}t_R$.
- $g_0=\hbar\omega_0c^2\gamma/(n_g^2L)$ uses the group index; a value quoted with
  the phase index $n_0$ is $g_0(n_g/n_0)^2$.
- A measured $D_\mathrm{int}$ (the resonance form $\omega_\mu-\omega_0-D_1\mu$) is
  taken as the round-trip one; they differ at $O(\beta_2\Omega/\beta_1)$, about
  $2\times10^{-3}$ relative on a 10 µm silicon ring.
- A gfem ring is ``Waveguide.from_gfem`` of the bent mode with
  $L=2\pi R_\mathrm{ref}$, the radius of the reference arc that its per-length
  values refer to. Design gradients need the table route.

16. Resonators: validity and model limits
-----------------------------------------

- The mean-field equation needs $\theta$, $\alpha L$, $|\delta_0|$, the
  per-round-trip Kerr phase $\mathrm{Re}\,\gamma L\max|E|^2$ and the Raman and
  shock phases all $\ll1$, and a dispersive phase $|L\hat D|\lesssim\pi$ over the
  occupied modes. These are not checked: they are the user's responsibility.
- The dispersion is referenced to $\omega_0$, not $\omega_p$, so the drift of a
  localised state caused by the pump offset is omitted (a relative shift of the
  repetition rate of $1.6\times10^{-7}$ at $\zeta_0=30$); comb powers are
  unaffected.
- One continuous-wave pump, a scalar coupling, no thermal effects and no coupled
  mode families. The step budget of ``evolve`` and the gauge of a steady state's
  derivative are documented there and in ``steady_state``.
"""
