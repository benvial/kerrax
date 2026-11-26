r"""Conventions of kerrax: units, signs, Fourier transforms, precision.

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
a tabulated $\beta(\omega)$ has $\beta_0+\beta_1\Omega$ removed.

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
wavelength axis is NaN there, and nothing is raised.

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
be real or complex, and a real $\gamma$ has a real gradient.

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
"""
