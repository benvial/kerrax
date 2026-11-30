# Raman response

<!-- type: theory -->

The delayed part of the Kerr effect enters the GNLSE through a fraction $f_R$
of $\mathrm{Re}\,\gamma$ and a causal real response $h_R(t)$ normalised to
$\int h_R\,\mathrm dt=1$; in the frequency domain it is
$\tilde H_R(\Omega)=\int h_R(t)e^{+i\Omega t}\,\mathrm dt$ with
$\tilde H_R(0)=1$. This page defines the four responses kerrax ships, what
they are normalised to and how the Raman time $T_R$ and the soliton
self-frequency shift follow from them. Choosing between them is a
[how-to](../howto/raman-model.md).

## What is assumed

- The response is scalar and linear in the intensity: the delayed term is
  $h_R*|A|^2$ with a real $h_R$.
- Only $\mathrm{Re}\,\gamma$ is delayed; two-photon loss stays instantaneous
  ([The GNLSE](gnlse.md)).
- The fraction $f_R$ is a parameter of its own, separate from the shape: it is
  a fitted number, and a differentiable leaf of the response.
- The periodic time window is longer than the response, or the response wraps
  around it.

## Conventions

- $\tilde H_R$ has the kernel $e^{+i\Omega t}$ of the spectrum
  ([Conventions](../conventions.md)), so $\mathrm{Im}\,\tilde H_R>0$ for small
  $\Omega>0$ is a delay.
- The convolution is the periodic one on the grid,
  $h_R*|A|^2=\mathcal F^{-1}\{\tilde H_R\,\mathcal F|A|^2\}$, with
  $\tilde H_R$ in natural FFT order.
- The Raman time is $T_R=f_R\int t\,h_R\,\mathrm dt=f_R\,\partial_\Omega
  \mathrm{Im}\,\tilde H_R|_{\Omega=0}$, in s.

## The responses

**Damped oscillator.** {py:obj}`kerrax.DampedOscillator` is the Blow and Wood
silica response

$$
h_R(t)=\tau_1\big(\tau_1^{-2}+\tau_2^{-2}\big)e^{-t/\tau_2}\sin(t/\tau_1),\qquad
\tilde H_R(\Omega)=\frac{\tau_1^2+\tau_2^2}{\tau_1^2(1-i\Omega\tau_2)^2+\tau_2^2},
$$

with the defaults $\tau_1=12.2$ fs, $\tau_2=32$ fs and $f_R=0.18$. The silicon
phonon line is the same form with $\tau_1=10.20$ fs and $\tau_2=3.032$ ps. Its
Raman time is $T_R=f_R\,2\tau_1^2\tau_2/(\tau_1^2+\tau_2^2)$.

**Lin and Agrawal.** {py:obj}`kerrax.LinAgrawal` adds a Boson-peak term to the
oscillator,

$$
\tilde H_R=(1-f_b)\tilde H_a+f_b\tilde H_b,\qquad
\tilde H_b(\Omega)=\frac{1-2i\Omega\tau_b}{(1-i\Omega\tau_b)^2},
$$

with $\tilde H_a$ the damped oscillator, defaults $\tau_b=96$ fs, $f_b=0.21$ and
$f_R=0.245$. The first moment of the Boson term vanishes, so
$T_R=f_R(1-f_b)\,2\tau_1^2\tau_2/(\tau_1^2+\tau_2^2)$.

**Hollenbeck and Cantrell.** {py:obj}`kerrax.HollenbeckCantrell` is the
13-mode intermediate-broadening response of silica, a sum of damped sines whose
decay combines a Lorentzian and a Gaussian factor, with $f_R=0.18$ by default.
The default is the value used by Luna, not one confirmed against the paper;
override it when the fraction matters.

**Your own samples.** {py:obj}`kerrax.SampledRaman` takes $h_R(n\Delta t)$ on
the grid's own time step.

## Closed forms and sampled responses

For the first two models kerrax evaluates $\tilde H_R$ at the grid frequencies
from the closed form. That is exact on the periodic grid up to the wrap-around
of the response, of order $e^{-T_w/\tau_2}$, has no time-step error and is
differentiable in $\tau_1$, $\tau_2$ and the fractions.

Hollenbeck-Cantrell and sampled responses have no closed form here. The
response is sampled at $t_n=n\Delta t$ with $t=0$ at index 0, transformed with
trapezoid weights ($\tfrac12$ at $n=0$),

$$
\tilde H_k=\Delta t\sum_{n=0}^{N-1}w_nh_ne^{+i\Omega_kt_n},
$$

and divided by its own $\tilde H_0$. The result depends on $\Delta t$ and is
exact only where the sampled response resolves $h_R$. In both paths the
convolution is taken real: $h_R*|A|^2$ is real, but the closed form is not
Hermitian at the Nyquist bin, and the imaginary part it would add, of order
$10^{-14}$, would break the symmetry of the scheme.

## What the response does to a soliton

For a pulse much longer than the response, $\tilde H_R\approx1+i\Omega
\int t\,h_R\,\mathrm dt$, so $h_R*|A|^2\approx|A|^2-\partial_T|A|^2\int t\,h_R\,\mathrm dt$ and
the nonlinear term gains

$$
-i\gamma T_R\,A\,\frac{\partial|A|^2}{\partial T}.
$$

On a fundamental soliton $\sqrt{P_0}\,\mathrm{sech}(T/T_0)$ with
$\gamma P_0T_0^2=|\beta_2|$ this term shifts the centre frequency at a rate,
red in this convention,

$$
\frac{\mathrm d\Omega_c}{\mathrm dz}=-\frac{8\,T_R|\beta_2|}{15\,T_0^4}
\quad\text{(Gordon)},
$$

the long-pulse limit of the integral over $\mathrm{Im}\,\tilde H_R$ evaluated by
the validation test on each response's own transfer function. The measured
centroid shift agrees with the integral to 1 % for the damped oscillator at
200 fs and 500 fs and to 3.5 % for Lin and Agrawal at 200 fs, the tolerances
of the test; the $T_R$ form agrees with the damped oscillator at 500 fs to
1 % ([Raman self-frequency shift](../validation/raman-shift.md)).

## Where it stops holding

A response longer than the window wraps around. kerrax warns for the
built-in responses with a known decay time when $T_w<10\,\tau_\mathrm{decay}$,
and does not know the decay time of a sampled response. In a resonator the
convolution is over the round trip and the periodic form is the physical one,
so the warning is not raised there.

The first-moment form of the shift needs a pulse much longer than the response:
for short pulses use the integral, and for pulses of a few cycles the
single-response model itself is the limit.

## Limits

- One scalar response, isotropic: no polarisation-dependent Raman gain.
- No spontaneous Raman noise.
- The default $f_R$ of the Hollenbeck-Cantrell model is a choice, not a
  fitted value.

## References

- K. J. Blow and D. Wood, "Theoretical description of transient stimulated
  Raman scattering in optical fibers", IEEE J. Quantum Electron. 25 (1989).
- Q. Lin and G. P. Agrawal, "Raman response function for silica fibers", Opt.
  Lett. 31, 3086 (2006),
  [doi:10.1364/OL.31.003086](https://doi.org/10.1364/OL.31.003086).
- D. Hollenbeck and C. D. Cantrell, "Multiple-vibrational-mode model for
  fiber-optic Raman gain spectrum and response function", J. Opt. Soc. Am. B
  19, 2886 (2002),
  [doi:10.1364/JOSAB.19.002886](https://doi.org/10.1364/JOSAB.19.002886).
- J. P. Gordon, "Theory of the soliton self-frequency shift", Opt. Lett. 11
  (1986).
- Q. Lin, O. J. Painter and G. P. Agrawal, Opt. Express 15, 16604 (2007),
  [doi:10.1364/OE.15.016604](https://doi.org/10.1364/OE.15.016604).
