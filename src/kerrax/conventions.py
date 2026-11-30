r"""Conventions of kerrax: units, signs, Fourier transforms, precision, resonators.

This page is documentation only. Each section is self-contained.

1. Units
--------

SI throughout, no internal rescaling: :math:`z` in m, :math:`T` in s, :math:`\Omega` and
:math:`\omega_0` in rad/s, frequencies in Hz, wavelengths in m, :math:`\beta_k` in
:math:`\mathrm{s}^k`/m, :math:`\gamma` in 1/(W m), :math:`\alpha` in 1/m, the envelope
:math:`A` in :math:`\sqrt{\mathrm{W}}`. Conversions:
:math:`1\ \mathrm{ps}^2/\mathrm{km}=10^{-27}\ \mathrm{s}^2/\mathrm{m}`,
:math:`1\ \mathrm{ps}^3/\mathrm{km}=10^{-39}\ \mathrm{s}^3/\mathrm{m}`; a loss in dB/m
converts with ``alpha_from_db``.

2. Time dependence and envelope
-------------------------------

The physical field of one mode is
:math:`\mathrm{Re}\{A(z,T)\,F(x,y)\,e^{i(\beta_0z-\omega_0t)}\}`, with :math:`|A|^2` the
cycle-averaged power in W. The equation is

.. math::

    \frac{\partial A}{\partial z}=\hat DA+i\gamma\Big(1+\frac{i}{\omega_0}
    \frac{\partial}{\partial T}\Big)\Big[A\big((1-f_R)|A|^2+f_R\,h_R*|A|^2\big)\Big],

the convention of Agrawal and of Dudley, Genty and Coen (Rev. Mod. Phys. 78,
2006).

3. Retarded time
----------------

:math:`T=t-\beta_1z` with :math:`\beta_1=\mathrm{Re}\,\mathrm{d}\beta/\mathrm{d}\omega`
at the carrier :math:`\omega_0`: the frame moves at the group velocity at the carrier.
The imaginary part of a complex slope is a loss slope and belongs in
:math:`\alpha(\Omega)`, never in the frame. A Taylor dispersion starts at
:math:`\beta_2`; a tabulated :math:`\beta(\omega)` has :math:`\beta_0+\beta_1\Omega`
removed. In a resonator the grid's time axis is the fast time :math:`\tau` instead
(§12).

4. Fourier transform and spectra
--------------------------------

With :math:`A(T)=\frac1{2\pi}\int\tilde A(\Omega)e^{-i\Omega T}\mathrm{d}\Omega` the
forward transform is :math:`\tilde A(\Omega)=\int A(T)e^{+i\Omega T}\mathrm{d}T`, whose
discrete kernel is that of ``ifft``. The public spectrum is

.. math::

    \tilde A(\Omega_k)=N\,\Delta t\;\mathrm{ifft}(A)_k\,e^{i\Omega_kT_0},

with :math:`T_0` the first time sample: the phase factor accounts for the centred
time grid, so a group delay read off the spectral phase is not off by half a
window. Units are :math:`\sqrt{\mathrm{W}}\,\mathrm{s}` and :math:`|\tilde A|^2` is the
energy spectral density in J/Hz, with :math:`\int|A|^2\mathrm{d}T=\int|\tilde
A|^2\mathrm{d}f`. Per unit wavelength the density is :math:`|\tilde A|^2c/\lambda^2` in
J/m. :math:`\Omega=\omega-\omega_0`, so :math:`\Omega>0` is bluer and
:math:`\lambda=2\pi c/(\omega_0+\Omega)`. The solvers use the raw ``ifft`` and
``fft`` (the factor cancels), so complex spectra differ from other GNLSE codes
by that phase factor; power spectra agree.

5. Grid
-------

A ``Grid`` has :math:`N` points (any :math:`N\ge2`; powers of two are fastest), a time
window :math:`T_w` and a carrier (vacuum wavelength, or a frequency through
``Grid.from_frequency``). Then :math:`\Delta t=T_w/N` (periodic, no end point),
:math:`T_n=(n-\lfloor N/2\rfloor)\Delta t` increasing with :math:`T=0` at index
:math:`\lfloor N/2\rfloor`, :math:`\Omega_k=2\pi\,\mathrm{fftfreq}(N,\Delta t)_k` and
:math:`\Delta\Omega=2\pi/T_w`. Every frequency-axis array (the axis itself, every
spectrum, a user's :math:`\alpha(\Omega)` on the grid) is in natural FFT order, so a
shift cannot be applied twice or to one side only; use ``numpy.fft.fftshift``
on both axis and data for plots. The grid may reach :math:`\Omega\le-\omega_0` (a
wide grid around a short carrier): absolute frequencies then go negative, the
wavelength axis is NaN there, and nothing is raised. For a resonator, :math:`N` is
the number of resonances and :math:`T_w` the frame period (§12).

6. Dispersion and loss
----------------------

.. math::

    \hat D(\Omega)=i\big[\beta(\omega_0+\Omega)-\beta_0-\beta_1\Omega\big]
    -\frac{\alpha(\Omega)}2=i\sum_{k\ge2}\frac{\beta_k}{k!}\Omega^k-\frac{\alpha(\Omega)}2,

with :math:`\alpha` the power attenuation coefficient in 1/m. :math:`\beta_2>0` is
normal dispersion, :math:`\beta_2<0` anomalous. The Taylor sum is evaluated in Horner
form (a naive :math:`\Omega^{20}` overflows double precision on a wide grid).

Outside a tabulated band, :math:`\beta` continues linearly from each band edge (the
edge value and slope: no dispersion is invented, only a delay relative to the
frame), :math:`\alpha` holds its end value, and :math:`\gamma` is evaluated only at the
carrier, which must lie inside its table. No warning is raised for a grid wider
than a table; the propagation result reports the energy outside the band.

7. Kerr nonlinearity
--------------------

:math:`\gamma` is complex in 1/(W m): :math:`\mathrm{Re}\,\gamma` is the Kerr phase,
:math:`\mathrm{Im}\,\gamma\ge0` the two-photon loss. The self-steepening factor is
:math:`(1+\Omega/\omega_0)` in the spectrum, i.e. :math:`1+\tau_\mathrm{shock}\Omega`
with :math:`\tau_\mathrm{shock}=1/\omega_0` by default; it is clipped,
:math:`\max(1+\tau_\mathrm{shock}\Omega,0)`, so spectral content at
:math:`\omega_0+\Omega\le0` (non-physical frequencies of a wide grid) cannot grow.
The Raman response multiplies the real part of :math:`\gamma` only, through the
fraction :math:`f_R`; the two-photon loss is instantaneous.

The invariants to check a run against, for a lossless waveguide
(:math:`\alpha=0`, :math:`\mathrm{Im}\,\gamma=0`) and up to the solver tolerance: with
self-steepening off (:math:`\tau_\mathrm{shock}=0`) and no Raman the energy
:math:`\int|A|^2\mathrm{d}T` is conserved; with self-steepening on (the default) it
is the photon number
:math:`\int|\tilde A|^2/(\omega_0+\Omega)\,\mathrm{d}\Omega` that is conserved,
also with Raman, which hands energy to the medium (the energy of a Raman
soliton decreases while its photon number does not).

8. Precision
------------

Importing kerrax enables ``jax_enable_x64`` for the whole process, before any
kerrax array exists, and everything computes in float64/complex128: single
precision puts the spectral floor near :math:`-130` dB after :math:`10^3` steps (a
supercontinuum spans more than 100 dB) and SI dispersion coefficients underflow
in float32. If x64 is switched off afterwards, kerrax raises ``RuntimeError``
at call time rather than running in single precision.

9. Gradients of complex inputs
------------------------------

For a real loss :math:`L` and a complex leaf :math:`z=x+iy`, ``jax.grad`` returns
:math:`\partial L/\partial x-i\,\partial L/\partial y`, the conjugate of the ascent
direction; gradient descent is :math:`z\leftarrow z-\eta\,\overline{g}` (or split
:math:`z` into real and imaginary parts). Differentiable inputs are real wherever the
physics is real (:math:`\beta_k`, :math:`\alpha`, lengths, pulse parameters);
:math:`\gamma` may be real or complex, and a real :math:`\gamma` has a real gradient. In
a resonator the complex leaves are :math:`\gamma` of its waveguide and :math:`g_0` of
``Resonator.from_coupled_mode``; the pump power, detuning, coupling, length and
group index are real.

10. Coming from :math:`e^{+i\omega t}` codes
---------------------------------------------

A code in :math:`e^{+i\omega t}` (Kerr term :math:`-i\gamma|E|^2E`) describes the same
field with :math:`A_+=\overline A`:

- envelope :math:`A_+(T)` becomes :math:`\overline{A_+(T)}`;
- spectrum (same :math:`\Omega` labels) :math:`\tilde A_+(\Omega)` becomes
  :math:`\overline{\tilde A_+(\Omega)}`, and :math:`|\tilde A|^2` is unchanged;
- Kerr coefficient :math:`\gamma_+` (:math:`\mathrm{Im}\,\gamma_+\le0` for two-photon
  loss) becomes :math:`\gamma=\overline{\gamma_+}`;
- real :math:`\beta_k`, :math:`\alpha`, :math:`T`, :math:`z`, :math:`\omega_0` are
  unchanged.

11. From gfem
-------------

gfem's mode results use :math:`e^{+i\omega t}` with complex :math:`\beta_k`: real part
:math:`\beta^{(k)}`, imaginary part :math:`-\alpha_f^{(k)}` (:math:`\alpha_f` the field
attenuation). kerrax's inputs are real:
:math:`\beta_k=\mathrm{Re}\,\beta_k^\mathrm{gfem}`, :math:`\beta_1=\mathrm{Re}\,n_g/c`,
and the power attenuation is
:math:`\alpha(\omega)=2\,\mathrm{Re}\,\gamma^\mathrm{gfem}(\omega)` with Taylor
coefficients :math:`-2\,\mathrm{Im}\,\beta_k^\mathrm{gfem}`. gfem's nonlinear
coefficient is already in the :math:`e^{-i\omega t}` convention: copy it, do not
conjugate.

12. Resonators: equation and grid
---------------------------------

.. math::

    t_R\frac{\partial\tilde E_\mu}{\partial t}=\Big[-\frac\theta2-i\delta_0
    +L\hat D(\Omega_\mu)+i(t_R-T_w)\Omega_\mu\Big]\tilde E_\mu
    +L\hat N_\mu(E)+\sqrt{\theta P}\,\delta_{\mu0}.

- :math:`E(t,\tau)` is the intracavity field just after the coupler in
  :math:`\sqrt{\mathrm{W}}`, in slow time :math:`t` and fast time :math:`\tau` (a
  position within the round trip), both in s. :math:`L\hat D` and :math:`L\hat N` are §6
  and §7 over one round trip; :math:`t_R=L\beta_1` is the physical round-trip time.
- The grid's :math:`N` bins are :math:`N` resonances. Its window :math:`T_w` is the
  frame period, by default :math:`t_R` (``Resonator.grid``), and its carrier is the
  pumped resonance :math:`\omega_0`, never the pump.
- The term :math:`i(t_R-T_w)\Omega_\mu` keeps derivatives with respect to :math:`L` and
  :math:`n_g` right on a fixed grid. A grid with :math:`|T_w/t_R-1|\ge1/N` is refused:
  some bin would sit nearer another resonance than its own.
- Mode powers are :math:`|\tilde E_\mu|^2` in W with :math:`\tilde E=\mathrm{ifft}(E)`,
  so that :math:`\sum_\mu|\tilde E_\mu|^2=\langle|E|^2\rangle_\tau`. This is a power per
  line, unlike the energy spectral density of §4: a periodic field has lines, not a
  density.
- The Raman convolution wraps around the round trip, which is physical: the window
  rule of §7 does not apply.

13. Resonators: signs
---------------------

- The detuning is :math:`\omega_0-\omega_p` in rad/s, positive when the pump is red of
  the resonance; :math:`\delta_0=t_R(\omega_0-\omega_p)`.
- The mode index :math:`\mu` is the signed FFT bin, :math:`\Omega_\mu=2\pi\mu/T_w`, so
  :math:`\mu>0` is bluer; natural FFT order everywhere.
- The round-trip integrated dispersion is
  :math:`D_\mathrm{int}(\mu)=-\frac{L}{t_R}[\beta(\omega_0+\mu D_1)-\beta(\omega_0)
  -\beta_1\mu D_1]` with :math:`D_1=2\pi/t_R`, positive when anomalous;
  :math:`D_2=-D_1^2\beta_2/\beta_1`.
- The pump field :math:`E_\mathrm{in}=\sqrt P` is real and positive, which fixes the
  absolute phase; the through port is :math:`E_\mathrm{out}=E_\mathrm{in}-\sqrt\theta
  E`.
- The drift :math:`v` is the extra delay per round trip as a fraction of :math:`t_R`,
  positive when slower, and the line spacing is :math:`f_\mathrm{rep}=(1-v)/T_w`, first
  order in :math:`v`.
- Codes in :math:`e^{+i\omega t}`: §10 applies to :math:`E`. Herr's
  :math:`e^{+i\mu\phi}` azimuth is :math:`\phi=-D_1\tau`.

14. Resonators: losses, coupling, normalised numbers
----------------------------------------------------

- The round-trip field loss is :math:`\alpha_\mathrm{tot}=(\alpha L+\theta)/2` and the
  loaded linewidth :math:`\kappa=2\alpha_\mathrm{tot}/t_R=\kappa_0+\kappa_\mathrm{ex}`,
  with :math:`\kappa_0=\alpha L/t_R` and :math:`\kappa_\mathrm{ex}=\theta/t_R`, all at
  :math:`\omega_0`. Critical coupling is :math:`\theta=\alpha L`.
- From an intrinsic quality factor, :math:`\kappa_0=\omega_0/Q_i`, i.e.
  :math:`\alpha=\omega_0n_g/(cQ_i)`: kerrax takes :math:`\alpha`, not :math:`Q_i`.
- The normalised detuning is :math:`\zeta_0=2(\omega_0-\omega_p)/\kappa` and the
  normalised pump :math:`f^2=\mathrm{Re}\,\gamma L\theta P/\alpha_\mathrm{tot}^3`, with
  the threshold power
  :math:`P_\mathrm{th}=\alpha_\mathrm{tot}^3/(\mathrm{Re}\,\gamma L\theta)` at
  :math:`f=1`.
- A gradient is taken at fixed :math:`P`, :math:`\omega_0-\omega_p`, :math:`\theta`,
  :math:`\alpha` and (Taylor dispersion) :math:`n_g`: the laser follows the resonance.
  Through ``Pump.from_normalised`` it is taken at fixed :math:`f` and :math:`\zeta_0`
  instead.

15. Coupled-mode numbers and gfem rings
---------------------------------------

- Every rate and :math:`D` is in rad/s; only ``carrier_frequency`` and
  ``free_spectral_range`` are in Hz. Multiply values in GHz or MHz by
  :math:`2\pi\times10^9` or :math:`2\pi\times10^6`.
- The rescaling is exact: :math:`t_R=2\pi/D_1`, :math:`n_g=ct_R/L`,
  :math:`\beta_k=-t_RD_k/(LD_1^k)`, :math:`\gamma=g_0t_R^2/(\hbar\omega_0L)`,
  :math:`\alpha=\kappa_0t_R/L` and :math:`\theta=\kappa_\mathrm{ex}t_R`.
- :math:`g_0=\hbar\omega_0c^2\gamma/(n_g^2L)` uses the group index; a value quoted with
  the phase index :math:`n_0` is :math:`g_0(n_g/n_0)^2`.
- A measured :math:`D_\mathrm{int}` (the resonance form
  :math:`\omega_\mu-\omega_0-D_1\mu`) is taken as the round-trip one; they differ at
  :math:`O(\beta_2\Omega/\beta_1)`, about :math:`2\times10^{-3}` relative on a 10 µm
  silicon ring.
- A gfem ring is ``Waveguide.from_gfem`` of the bent mode with
  :math:`L=2\pi R_\mathrm{ref}`, the radius of the reference arc that its per-length
  values refer to. Design gradients need the table route.

16. Resonators: validity and model limits
-----------------------------------------

- The mean-field equation needs :math:`\theta`, :math:`\alpha L`, :math:`|\delta_0|`,
  the per-round-trip Kerr phase :math:`\mathrm{Re}\,\gamma L\max|E|^2` and the Raman and
  shock phases all :math:`\ll1`, and a dispersive phase :math:`|L\hat D|\lesssim\pi`
  over the occupied modes. These are not checked: they are the user's responsibility.
- The dispersion is referenced to :math:`\omega_0`, not :math:`\omega_p`, so the drift
  of a localised state caused by the pump offset is omitted (a relative shift of the
  repetition rate of :math:`1.6\times10^{-7}` at :math:`\zeta_0=30`); comb powers are
  unaffected.
- One continuous-wave pump, a scalar coupling, no thermal effects and no coupled
  mode families. The step budget of ``evolve`` and the gauge of a steady state's
  derivative are documented there and in ``steady_state``.
"""
