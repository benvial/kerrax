# Steady states and Newton

<!-- type: theory -->

{py:obj}`kerrax.steady_state` finds the stationary solution of
[the LLE](lle.md) nearest a guess, a flat state or a soliton comb, without
time stepping: a Newton iteration with a line search, a matrix-free linear
solver and an unknown drift of the pattern, and its derivative with respect to
every parameter follows from one extra linear solve. This page gives the
residual, the unknowns, the iteration and its stopping rule, and the
derivative.

## What is assumed

- The state is stationary in a frame that moves by an unknown extra delay per
  round trip; every drift inside the model (the frame mismatch, odd-order
  dispersion, Raman, shock) is absorbed by that one number.
- The detuning is a scalar; a {py:obj}`kerrax.DetuningScan` has no steady
  state.
- The guess is close enough that Newton's method converges: the solver
  finds the state nearest a guess, not all of them.
- A localised state is unique up to translation, which the solver fixes
  against the guess.

## Conventions

- The unknowns act on the internal spectrum $\tilde E=\mathrm{ifft}(E)$ in
  natural FFT order, on real and imaginary parts separately, so that every
  derivative is a plain real Jacobian.
- The drift is $v=-wT_w/(2\pi t_R)$, positive when slower, with $w$ the phase
  per mode and round trip; $f_\mathrm{rep}=(1-v)/T_w$.
- A state that failed holds the last finite iterate; its derivative is NaN.

## The residual and its unknowns

The stationary equation in the drifting frame is

$$
F_\mu=\Big[-\frac\theta2-i\delta_0+L\hat D(\Omega_\mu)+i(t_R-T_w)\Omega_\mu+iw\mu\Big]\tilde E_\mu
+L\hat N_\mu(\tilde E)+\sqrt{\theta P}\,\delta_{\mu0}=0 .
$$

The unknowns are $(\mathrm{Re}\,\tilde E,\mathrm{Im}\,\tilde E,w)$, scaled so
that the last is $w/\alpha_\mathrm{tot}$. The term $iw\mu$ is the generator of
a translation, so the system is closed by a pinning row,

$$
\sum_\mu\mu\,\mathrm{Im}\big(\bar{\tilde E}{}^\mathrm{ref}_\mu\tilde E_\mu\big)=0,
$$

against a fixed template, the guess field. Without it a localised state
has a zero mode along $\partial_\tau E$, the Goldstone mode of the translation
symmetry, and the plain Jacobian is singular; the bordered system is regular.

A state with an RMS spectral width below a small number of modes is flat. It
has no translation mode, reports $v=0$ exactly, and is differentiated through
the reduced system. A flat state is also a closed form, the cubic of
[the LLE](lle.md), which the solver is tested against.

## The iteration

Each step solves $J\,\delta=-R$ for the residual vector $R$ and its Jacobian
$J$ by GMRES, with restarts of 40 vectors and an inexact tolerance
$\min(10^{-3},\sqrt{\mathrm{res}})$, then backtracks on a step length $t$ until
the Armijo condition

$$
\|R(x+t\delta)\|^2\le(1-10^{-4}t)\|R(x)\|^2
$$

holds, halving $t$ down to $10^{-4}$. Full steps diverge from some cold
starts; the line search is what lets a sech guess converge. The matrix-vector
products are forward-mode products, so the Jacobian is never formed.

**The preconditioner.** GMRES without a preconditioner fails here. The
preconditioner is the exact inverse of the Jacobian linearised about the mean
field, solved for each pair of modes $(\mu,-\mu)$ because the Kerr term couples
$\tilde E_\mu$ to $\bar{\tilde E}_{-\mu}$:

$$
x_\mu=\frac{\bar d_{-\mu}z_\mu-c\,\bar z_{-\mu}}{d_\mu\bar d_{-\mu}-|c|^2},\qquad
d_\mu=\ell_\mu+iw\mu+2i\gamma L\langle|E|^2\rangle,\quad
c=i\gamma L\langle E^2\rangle,
$$

with $\ell_\mu$ the linear coefficient of $F_\mu$. It is exact for a flat
state and linear in the residual, so it also transposes.

**Stopping.** Convergence is tested on the residual alone, scaled by the
size of its own terms,

$$
\frac{\|R\|_\infty}{\max_\mu\big(|\ell_\mu\tilde E_\mu|+|L\hat N_\mu|+\sqrt{\theta P}\,\delta_{\mu0}\big)}
\le\text{tolerance},
$$

by default $64$ machine epsilons, within 50 iterations. A small update does not
count as convergence, because the residual floor is clean. The failures are an
exhausted budget, a non-finite iterate and a line-search stall; with
`throw=False` they come back as `success=False`, otherwise as
{py:obj}`kerrax.SteadyStateError`.

## The derivative

At a converged state $F(x^*,q)=0$ for the parameters $q$ (every leaf of the
resonator and the pump), so the implicit function theorem gives

$$
\mathrm dx^*=-J^{-1}\,\partial_qF\,\mathrm dq ,
$$

one linear solve with the Jacobian already used by Newton. The adjoint solve
for reverse mode uses the transposed Jacobian and the transposed
preconditioner, so `jvp`, `grad`, `jacfwd` and `jacrev` all work, at the cost
of one solve however many parameters. The guess and the template are not
differentiated. The solve runs to a relative residual of $10^{-14}$, and a
solve that ends above $10^{-10}$ gives NaN rather than a wrong number.
[Gradients through the solvers](gradients.md) compares this with differentiating
the time stepper.

**The pinning gauge.** The derivative of the field itself depends on where the
pattern is pinned. Derivatives of quantities invariant under translation do
not: mode powers, comb power, transmission and the drift.

## Where it stops holding

Newton finds the state nearest the guess. Several solitons in one window
need a guess from {py:obj}`kerrax.evolve`. A state that is unstable is still a steady state:
the solver does not tell stable from unstable. Past the existence limit
of a soliton ($\zeta_0\approx\pi^2f^2/8$, [the LLE](lle.md)) the iteration
fails; natural continuation, each solve started from the previous
state (the guess may be a {py:obj}`kerrax.SteadyState`), finds the limit as the
first `success=False`.

## Limits

- Not a stability analysis; the Jacobian spectrum is not an output.
- No arclength continuation: a fold is reached, not turned around.
- The pump-offset drift is not in the equation, as in
  {py:obj}`kerrax.evolve`.
- A failed solve has a NaN derivative by design, never a truncated one.

## References

- S. Coen, H. G. Randle, T. Sylvestre and M. Erkintalo, Opt. Lett. 38, 37
  (2013), [doi:10.1364/OL.38.000037](https://doi.org/10.1364/OL.38.000037).
- T. Herr et al., Nat. Photon. 8, 145 (2014),
  [doi:10.1038/nphoton.2013.343](https://doi.org/10.1038/nphoton.2013.343).
- C. Godey, I. V. Balakireva, A. Coillet and Y. K. Chembo, Phys. Rev. A 89,
  063814 (2014),
  [doi:10.1103/PhysRevA.89.063814](https://doi.org/10.1103/PhysRevA.89.063814).
