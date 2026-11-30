# The GNLSE

<!-- type: theory -->

{py:obj}`kerrax.propagate` integrates the generalised nonlinear Schrödinger
equation for the slowly varying envelope $A(z,T)$ of one guided mode, with
dispersion and loss, an instantaneous Kerr effect that may be complex,
a delayed Raman response and self-steepening:

$$
\frac{\partial A}{\partial z}=\hat DA+i\gamma\Big(1+\frac{i}{\omega_0}
\frac{\partial}{\partial T}\Big)\Big[A\big((1-f_R)|A|^2+f_R\,h_R*|A|^2\big)\Big].
$$

This page says what the terms mean, which approximations the equation makes
and when they fail. The sign and Fourier conventions are fixed on
[Conventions](../conventions.md); the Raman term has [its own page](raman.md).

## What is assumed

- One transverse mode, scalar field: $|A|^2$ is the cycle-averaged power in W.
- The carrier $\omega_0$ is the expansion point of $\beta(\omega)$, of the
  self-steepening factor and of $\gamma$; $\gamma$ is evaluated at the carrier
  only.
- The Kerr response is instantaneous except for the Raman part, which is one
  causal real response $h_R$ per waveguide.
- The time axis is periodic: the solver is a Fourier collocation on a window
  $T_w$, so whatever leaves one edge of the window re-enters at the other.
- No noise, no polarisation, no free carriers, no coupling to other modes.

## Signs and units

- Time dependence $e^{-i\omega t}$, so the Kerr term is $+i\gamma|A|^2A$ and
  $\beta_2>0$ is normal dispersion.
- $T=t-\beta_1z$ is the retarded time of the group velocity at the carrier;
  $\beta_1$ is therefore not an input.
- $\alpha$ is the power attenuation in 1/m, $\gamma$ is in 1/(W m) and
  $\mathrm{Im}\,\gamma\ge0$ is two-photon loss.
- Everything is in SI units.

## The linear operator

In the frequency domain, with $\Omega=\omega-\omega_0$, the linear part is
diagonal:

$$
\hat D(\Omega)=i\big[\beta(\omega_0+\Omega)-\beta_0-\beta_1\Omega\big]
-\frac{\alpha(\Omega)}2=i\sum_{k\ge2}\frac{\beta_k}{k!}\Omega^k-\frac{\alpha(\Omega)}2 .
$$

The dispersion of a {py:obj}`kerrax.Waveguide` is either the Taylor
coefficients $\beta_k$, $k\ge2$, or a table of $\beta(\omega)$ from which the
constant and the linear terms are removed. The $\beta_0$ term is a global phase
and the $\beta_1$ term is the frame. Because $\hat D$ is diagonal the solver
applies $e^{\hat Dh}$ exactly, so dispersion never limits the step size
([Time stepping](stepping.md)).

## The nonlinear operator

With $\mathcal F$ the transform from time to offset frequency (kernel
$e^{+i\Omega T}$), the nonlinear term of the equation is

$$
\hat N(A)=i\max\!\big(1+\tau_\mathrm{shock}\Omega,\,0\big)\,\mathcal F\Big\{A\big[((1-f_R)\mathrm{Re}\,\gamma
+i\,\mathrm{Im}\,\gamma)|A|^2+f_R\,\mathrm{Re}\,\gamma\,(h_R*|A|^2)\big]\Big\},
$$

so that $\partial_z\tilde A=\hat D\tilde A+\hat N(\tilde A)$ for the spectrum
$\tilde A$. Three choices are worth knowing.

**Self-steepening.** With $A=\frac1{2\pi}\int\tilde Ae^{-i\Omega T}\mathrm d\Omega$
the derivative $\partial_T$ is $-i\Omega$, so the operator
$1+\frac{i}{\omega_0}\partial_T$ of the time-domain equation is the factor
$1+\Omega/\omega_0$. The default is $\tau_\mathrm{shock}=1/\omega_0$; a float
overrides it and $0$ switches self-steepening off. A material whose
$\chi^{(3)}$ dispersion dominates, such as silicon, is the case for an
override.

**The clip.** The factor is clipped at zero. A wide grid can reach
$\omega_0+\Omega\le0$, where the factor has no physical meaning and, taken as
written, those bins grow from round-off and spoil the spectrum.

**Raman acts on the real part of $\gamma$ only.** Two-photon absorption is an
electronic, instantaneous process, and a delayed real response cannot represent
photon loss at zero frequency. Keeping $\mathrm{Im}\,\gamma$ instantaneous also
keeps the closed form of a pulse with two-photon loss exact whatever $f_R$ is.

## Checks you can make by hand

With $\hat D=-\alpha/2$, no Raman and no dispersion, each time sample evolves
alone. The equation reduces to $\mathrm dP/\mathrm dz=-\alpha P-2\,\mathrm{Im}\,\gamma\,P^2$
and $\mathrm d\varphi/\mathrm dz=\mathrm{Re}\,\gamma\,P$, whence

$$
P(z)=\frac{P_0e^{-\alpha z}}{1+2\,\mathrm{Im}\,\gamma\,P_0L_\mathrm{eff}},\qquad
\varphi(z)=\frac{\mathrm{Re}\,\gamma}{2\,\mathrm{Im}\,\gamma}\ln\!\big(1+2\,\mathrm{Im}\,\gamma\,P_0L_\mathrm{eff}\big),
\quad L_\mathrm{eff}=\frac{1-e^{-\alpha z}}{\alpha}.
$$

The test suite compares a sech pulse against this closed form at
$\gamma=0.1+0.03i$ /(W m), with and without Raman, and requires the power to
agree within twice the solver tolerance for RK4IP.

For a lossless waveguide ($\alpha=0$, $\mathrm{Im}\,\gamma=0$) two integrals
are conserved up to the solver tolerance:

- the energy $\int|A|^2\mathrm dT$ when self-steepening and Raman are both off;
- the photon number $\int|\tilde A|^2/(\omega_0+\Omega)\,\mathrm d\Omega$ when
  self-steepening is on, also with Raman, which hands energy to the medium.

The supercontinuum benchmark requires the photon number to stay within 150
times the tolerance at every snapshot, with shock and Raman on
([Supercontinuum benchmark](../validation/dudley.md)).

## Where the equation stops holding

The envelope equation expands the nonlinear response to first order in
$\Omega/\omega_0$. A pulse of a few optical cycles, or a spectrum spanning
most of an octave about the carrier, asks for more than that: the first-order
self-steepening term, the single Raman response and a constant $\gamma$ are then
each questionable, and the unidirectional form ignores the backward wave. kerrax
does not check this; the physics of the user's problem decides.

Numerically, the window must hold the pulse and the delay it acquires, and the
grid must reach beyond the spectrum. Energy that crosses the edge wraps around
silently, and so does Raman response longer than the window (a warning is
raised for the built-in responses). A table covers only a band: outside it
$\beta$ continues linearly and the result reports the energy outside the band.

## Limits

- Scalar single-mode propagation: no polarisation, no mode coupling.
- $\gamma$ is a number at the carrier, not a function of frequency, apart from
  the shock factor.
- One Raman response per waveguide, with a real fraction applied to
  $\mathrm{Re}\,\gamma$.
- No noise sources: a noisy input is the caller's job.

## References

- J. M. Dudley, G. Genty and S. Coen, "Supercontinuum generation in photonic
  crystal fiber", Rev. Mod. Phys. 78 (2006).
- G. P. Agrawal, *Nonlinear Fiber Optics*, Academic Press.
- Q. Lin, O. J. Painter and G. P. Agrawal, "Nonlinear optical phenomena in
  silicon waveguides: modeling and applications", Opt. Express 15, 16604 (2007),
  [doi:10.1364/OE.15.016604](https://doi.org/10.1364/OE.15.016604).
