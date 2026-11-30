# Time stepping

<!-- type: theory -->

Both solvers advance the spectrum $\tilde A=\mathrm{ifft}(A)$ along an
evolution variable, the position $z$ for {py:obj}`kerrax.propagate` and the slow
time $t$ for {py:obj}`kerrax.evolve`, with the same two schemes: a fourth-order
Runge-Kutta in the interaction picture (RK4IP, the default) and a symmetric
second-order split step. The step lengths come from an error controller, so the
accuracy is one number, `rtol`. This page gives the schemes, the controller and
what the resonator adds.

## What is assumed

- The right-hand side is $\partial_z\tilde A=\hat D\tilde A+\hat N(\tilde A)$ with
  $\hat D$ diagonal in the spectrum and $\hat N$ evaluated with FFTs on the
  periodic grid ([The GNLSE](gnlse.md)).
- The solution is smooth on the scale of a step; the scheme resolves it with
  a step it chooses itself, within a budget of `max_steps` per segment.
- The accuracy asked is a relative error of the field norm per step, not a
  guarantee on the global error, which is a multiple of it.

## Conventions

- A segment is the stretch between two requested output positions (or times);
  the first segment starts at $0$.
- The solver options are `method` (`"rk4ip"` or `"split_step"`), `rtol`
  (default $10^{-6}$), `atol` (default 0, in $\sqrt{\mathrm W}$), `max_steps`
  (default 4096) and `throw`.
- With `throw=False` an exhausted budget returns NaN snapshots from the failing
  segment on, never a truncated field.

## RK4IP

The linear flow is exact in the interaction picture, so the dispersion and loss
never limit the step. With $h$ the step, $U=e^{\hat Dh/2}$ and
$\tilde A_n$ the spectrum at the start,

$$
\begin{aligned}
\tilde A_I&=U\tilde A_n, & k_1&=U\,h\hat N(\tilde A_n),\\
k_2&=h\hat N(\tilde A_I+k_1/2), & k_3&=h\hat N(\tilde A_I+k_2/2),\\
k_4&=h\hat N\big(U(\tilde A_I+k_3)\big), &
\tilde A_{n+1}&=U\big(\tilde A_I+\tfrac{k_1}6+\tfrac{k_2}3+\tfrac{k_3}3\big)+\tfrac{k_4}6 .
\end{aligned}
$$

This is Lawson's Runge-Kutta 4 with the linear part split symmetrically.
One more evaluation at the new point, $k_5=h\hat N(\tilde A_{n+1})$, gives the
third-order solution of the embedded pair with weights
$(\tfrac16,\tfrac13,\tfrac13,\tfrac1{15},\tfrac1{10})$, and the error estimate is

$$
e=\tilde A^{(4)}_{n+1}-\tilde A^{(3)}_{n+1}=\frac{k_4-k_5}{10}.
$$

The evaluation $\hat N(\tilde A_{n+1})$ is also the first stage of the next step,
so an accepted step costs four evaluations of $\hat N$, each two FFTs (four
with Raman).

## The split step

The symmetric scheme is $e^{\hat Dh/2}\,\mathcal N_h\,e^{\hat Dh/2}$ with
$\mathcal N_h$ one classical RK4 step of $\partial_z\tilde A=\hat N(\tilde A)$.
It is second order. Its error estimate is step doubling: the difference between
two half steps and one full step, which scales as $h^3$, and the accepted
solution is the two half steps. An accepted step costs twelve evaluations of
$\hat N$ against four for RK4IP.

## The controller

The planner takes a trial step, measures

$$
\mathrm{err}=\frac{\lVert e\rVert_2}{\mathrm{atol}+\mathrm{rtol}\,\lVert\tilde A_{n+1}\rVert_2},
$$

with the discrete $\ell^2$ norm over the time grid (so that `atol` is in
$\sqrt{\mathrm W}$), accepts when $\mathrm{err}\le1$ and proposes

$$
h\leftarrow h\,\mathrm{clip}\big(0.9\,\mathrm{err}^{-1/(q+1)},\,0.2,\,5\big),
$$

with $q=3$ for RK4IP and $q=2$ for the split step, the order of the local error
estimate minus one. A rejected step never grows. The first trial is the whole
segment, and a step clipped to land on an output position neither shrinks nor
grows the proposal from an error measured on a shorter step. The planner stops
at the first segment that exhausts `max_steps` accepted or rejected steps,
reaches the step floor, or meets a non-finite estimate. What the replay then
does with the accepted steps is on [Gradients through the solvers](gradients.md).

## What the tests establish

On the second-order soliton of the nonlinear Schrödinger equation, which has a
closed form and returns to its input after a quarter of its period, the
validation tests measure and bound:

- RK4IP error $\propto\mathrm{rtol}^{1}$, with a fitted exponent in $[0.9,1.1]$
  (measured $0.997$) and an error at most $70\,\mathrm{rtol}$ (measured 17.6 to
  22.7 rtol); the number of steps goes as $\mathrm{rtol}^{-1/4}$.
- Split-step error $\propto\mathrm{rtol}^{2/3}$, exponent in $[0.6,0.73]$
  (measured $0.668$), at most $2.4\,\mathrm{rtol}^{2/3}$; steps as $\mathrm{rtol}^{-1/3}$.
- Fixed-step orders of four and two: successive error ratios give slopes in
  $[3.6,4.2]$ (measured 3.79 to 3.98) and $[1.95,2.05]$ (measured 2.000 to 2.007).

See [Solver convergence](../validation/solver-laws.md).

## Stepping the LLE

The resonator equation is divided by $t_R$ and is then the same kind of
equation in slow time,

$$
\partial_t\tilde E=\Big[\frac{L\hat D-\theta/2}{t_R}-i(\omega_0-\omega_p)+i\Big(1-\frac{T_w}{t_R}\Big)\Omega\Big]\tilde E
+\hat N_{\gamma L/t_R}(\tilde E)+\frac{\sqrt{\theta P}}{t_R}\,\delta_{\mu0},
$$

where $\hat N_{\gamma L/t_R}$ is the GNLSE operator with $\gamma$ replaced by
$\gamma L/t_R$. The square bracket is diagonal, so it is the exact linear
flow. The pump is a constant additive term, the **drive**: it enters every
RK4 stage, never the linear flow, and nothing else in the scheme changes.

**The drive and the error estimate.** In RK4IP the stages $k_4$ and $k_5$ sit at
the same point, so a constant drive cancels from $k_4-k_5$. A cold cavity, or a
weak field far below threshold, would then look converged and be stepped across
the whole horizon. The estimate adds the quadrature error of the drive
$e_F=h(S_h-B_h)F$, with $S_h$ the Simpson rule the stages apply and $B_h$
Boole's rule on the quarter points, at no extra evaluation of $\hat N$. The
solution is unchanged. A drive-dominated run reaches a global error of about
$0.15\,\mathrm{rtol}^{4/5}$ over ten photon lifetimes, because $e_F$ is a local
$h^5$ term under a controller built for $h^4$.

**A detuning scan.** The detuning is uniform in the modes, so its flow over
$[a,b]$ is the scalar $e^{-i[\Phi(b)-\Phi(a)]}$ with
$\Phi(t)=\int_0^t(\omega_0-\omega_p)\,\mathrm dt'$ in closed form, piecewise
quadratic for a piecewise-linear scan. The two half-step propagators of a step
each carry their own phase. Knots never split segments: a knot inside a step
costs one order, so the scheme is of order three across it and four elsewhere,
and a jump inside a step is of order two, which the controller resolves with a
shorter step.

## Where the budget goes

`max_steps` bounds the accepted steps of one segment, so the segment length in
photon lifetimes times the steps per lifetime must stay below it. At
$\mathrm{rtol}=10^{-6}$ a flat state takes 10 to 25 steps per lifetime, a soliton
about $14.5\,\zeta_0$ and spatiotemporal chaos up to 140. Resolve a scan by
passing dense output times, since each requested time clips at most one step.
Under `vmap` every batch member runs the slowest member's steps, so size
`max_steps` two to four times the expected count.

## Limits

- Stationary states are the job of [Newton's method](steady-state.md), not of
  long stepping: the scheme does not preserve an equilibrium exactly and
  resolves the dynamics towards it at a cost that grows with the detuning.
- The pump-offset drift is not in the equation that is stepped.

## References

The scheme is the embedded pair named ERK4(3)-IP, a Runge-Kutta pair in the
interaction picture; the controller is an I-controller with the safety factor
and limits above. No external result is used beyond the order laws that the
tests measure.
