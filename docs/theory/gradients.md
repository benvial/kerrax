# Gradients through the solvers

<!-- type: theory -->

kerrax returns exact derivatives of the numerical scheme, not of an idealised
continuum: through {py:obj}`kerrax.propagate` and {py:obj}`kerrax.evolve` the
gradient is that of the steps actually taken, frozen after a first pass, and
through {py:obj}`kerrax.steady_state` it is the implicit derivative of the fixed
point, one linear solve. Both are exact to round-off and the tolerance of a
linear solve, and neither is useful where the physics is chaotic. This page
says why, and where each route applies.

## What is assumed

- Double precision, as everywhere in kerrax.
- The differentiable inputs are the leaves of the waveguide, the resonator and
  the pump, the input field and the output positions $z$ or times $t$. The
  grid and the solver options are static.
- The initial field of a noise-seeded run is data: a random seed has no
  gradient.
- Forward and reverse mode both work; `jvp`, `grad`, `jacfwd` and `jacrev` are
  supported by the stepped and by the steady-state routes. Second derivatives
  (`jacfwd(grad(f))`, Hessian-vector products) work in any order of the modes.

## Conventions

- "The gradient" of a stepped run is the derivative of the discrete map
  $A_0\mapsto A(z_j)$ with the step schedule held fixed.
- The step schedule is the set of accepted step fractions of each segment,
  stored in a {py:obj}`kerrax.StepSchedule` and replayable through the
  `schedule` argument.
- A failed run (an exhausted step budget with `throw=False`) has NaN snapshots
  and a NaN gradient, never a truncated one.

## Plan, then replay

The adaptive controller of [Time stepping](stepping.md) chooses the step
lengths from an error estimate. That choice is a heuristic and is not smooth in
the parameters, so differentiating through it would give the derivative of a
heuristic. kerrax does it in two passes.

1. The **planner** runs under `stop_gradient`. For each segment between two
   output positions it chooses the accepted step fractions $s_{jk}$ of the
   segment length $\Delta z_j$ and returns the field it computed.
2. The **replay** retraces that schedule with $h_{jk}=s_{jk}\Delta z_j$: an outer
   `lax.scan` over segments; inside each, the $K=$ `max_steps` slots are grouped
   into **step blocks** of $B=\lceil\sqrt K\rceil$ slots and scanned block by
   block, then slot by slot. Steps, blocks and segments are checkpointed with
   `jax.checkpoint`. A slot of length zero is skipped by `lax.cond`, because the
   FFT round trip of a zero-length step is the identity only to about $10^{-14}$
   and the skip is exact; a block of zero-length slots is skipped whole.

When nothing is differentiated, a `custom_jvp` returns the planner's field and
the replay does not run. Differentiating replays the schedule and differentiates
that. The gradient is then the exact derivative of

$$
A_j=\Phi_{h_{jK}}\circ\dots\circ\Phi_{h_{j1}}\big(A_{j-1}\big),
$$

with $\Phi_h$ one step of the scheme, with respect to the field, the medium and
the lengths $\Delta z_j$. Positions and lengths are differentiable because they
enter only through $\Delta z_j$.

**What is excluded, on purpose.** The gradient does not include the dependence
of the schedule on the parameters. That sensitivity is of the order of the
tolerance of the controller. To check a gradient by finite differences, replay
the schedule of the base point (`schedule=result.schedule`) at the displaced
points; letting the controller replan adds noise of the size of the tolerance
to the difference quotient. The test suite does exactly this: every
differentiable leaf is Taylor-tested on a frozen schedule.

A second derivative is that of the same frozen scheme, with or without an
explicit `schedule`. To check one by finite differences of the gradient, replay
the schedule of the base point at the displaced points, as for a first
derivative.

**Memory.** Reverse mode stores the field at the start of each step block of the
segment being differentiated, then recomputes one block at a time, storing a
field per slot of that block only. With about two fields per segment for the
snapshots and their cotangents, reverse memory is

$$
\Big(\big\lceil K/B\big\rceil+B+2m+c_0\Big)N\approx\big(2\sqrt K+2m+c_0\big)N
$$

complex numbers for $m$ segments and $N$ points, however many steps were
accepted. $c_0$ is the work space of one step, measured at 28 to 35
fields for `rk4ip` with a Raman response and at 48 to 56 for `split_step`
(jax 0.12.1, CPU; the value depends on which parameters are differentiated).
At $N=2^{14}$, one segment and `max_steps=20000`, that is about 320 fields,
78 MiB (compiled temporary memory, jax 0.12.1, CPU; about three times as
much, 250 MiB, on jax 0.8.3). The schedule adds $m K$ real numbers, which count
only on small grids. The price is one more forward pass of each step during the reverse
sweep. `max_steps` is therefore a step budget with a square-root memory cost, and
blocks of padding cost no time.

Under `vmap` each batch member plans its own schedule and every slot runs,
padding included, so there a large `max_steps` costs time. Pass one schedule
explicitly to share it.

## Steady states: implicit differentiation

A steady state satisfies $F(x^*,q)=0$ for the parameters $q$. Differentiating,

$$
\frac{\partial F}{\partial x}\,\mathrm dx^*+\frac{\partial F}{\partial q}\,\mathrm dq=0
\quad\Rightarrow\quad
\mathrm dx^*=-J^{-1}\,\partial_qF\,\mathrm dq ,\qquad J=\frac{\partial F}{\partial x}.
$$

It is one linear solve with the Jacobian at the converged state, whatever the
number of Newton iterations, steps or photon lifetimes it took to get there. Reverse
mode solves with $J^\mathrm T$ once per output, so the cost of a gradient of a
scalar is one solve and does not grow with the number of parameters, the length,
the dispersion or the pump. [Steady states and Newton](steady-state.md) gives the
solver and its checks.

The two routes agree where both exist: a stepped run that converges to a stable
steady state has a gradient that converges to the implicit one, as the
derivative of a map approaching a stable fixed point approaches the derivative
of the fixed point. The implicit route skips the transient, and it also holds for
states that time stepping does not reach, such as an unstable branch. The field's own derivative depends on the pinning
position; translation-invariant observables do not.

## Why gradients through chaos blow up

Differentiating a trajectory means propagating a tangent vector $\delta E$ with
the linearised flow. When the dynamics is chaotic, the largest Lyapunov exponent
$\lambda$ is positive and the tangent grows like $e^{\lambda t}$ whatever
parameter is perturbed. For the LLE the rate measured on spatiotemporal chaos is
$e^{0.42\kappa t}$, with $\kappa$ the loaded linewidth, so a gradient of an
observable at a time of several tens of photon lifetimes is dominated by
exponentially amplified noise: the derivative is that of one trajectory, which is
not the derivative of any statistic the design cares about.

Three consequences follow.

- The gradient is exact for the trajectory and still carries no design
  information beyond about ten photon lifetimes.
- Everything small is amplified by the same factor: round-off, the
  tolerance-level sensitivity of the schedule that the frozen gradient
  excludes, and a finite-difference step. A finite-difference check through a
  chaotic run fails for the same reason, not because the gradient is wrong.
- Reverse mode runs the same amplification backwards.

The remedy is not a better solver but another route: differentiate the
steady comb with {py:obj}`kerrax.steady_state`, or keep a stepped gradient to a
short horizon such as the settling of a single soliton. Soliton formation from
noise, where the number of solitons is set by the realisation, has a gradient
only in that sense.

## Limits

- The gradient is that of the frozen schedule, correct to tolerance level for
  the adaptive map.
- Steps per photon lifetime grow with the detuning on solitons, so a
  stepped gradient of a long horizon needs a large `max_steps` or dense
  snapshot times; its memory grows as $\sqrt{\mathtt{max\_steps}}$ and by
  about two fields per snapshot.
- A steady-state derivative needs convergence: a failed solve is NaN.
- No derivative with respect to $N$, the window, `rtol` or `max_steps`; they are
  static.

## References

The argument needs no external source beyond the implicit function theorem. The
evidence is in the repository: the Taylor tests of every leaf on a frozen
schedule (`tests/unit/test_gradients.py`) and the implicit derivatives checked
against finite differences and a dense solve (`tests/unit/test_steady_state.py`).
The tutorials [Gradients of a spectrum](../tutorials/spectrum-gradient.ipynb) and
[Designing a comb by gradient](../tutorials/comb-design.ipynb) use the two routes.
