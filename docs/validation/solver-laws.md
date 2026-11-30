# Solver convergence

<!-- type: validation -->

Against the exact second-order soliton, the adaptive RK4IP error scales as $\mathtt{rtol}^{0.994}$ and its step count as $\mathtt{rtol}^{-0.246}$; the split step scales as $\mathtt{rtol}^{0.673}$ and $\mathtt{rtol}^{-0.332}$, the exponents the controllers are built for.

## Reference and case

The Satsuma-Yajima second-order soliton, $N=2$, is an exact solution of the nonlinear Schrödinger equation that returns to its input, up to a phase, after a quarter of its period $z=\pi L_D/2$. The case is $T_0=100$ fs, $\beta_2=-20\ \mathrm{ps^2/km}$, $\gamma=0.1\ \mathrm{W^{-1}m^{-1}}$, on 1024 points over $60\,T_0$, with errors measured at $z=\pi L_D/8,\ \pi L_D/4,\ \pi L_D/2$ as the relative $L^2$ distance to the exact field.

## Measured against tolerance

With the embedded error estimate behaving as $h^p$, the controller sets it to $\mathtt{rtol}\,|A|$: the global error then scales as $\mathtt{rtol}$ for RK4IP and as $\mathtt{rtol}^{2/3}$ for the split step, and the steps as $\mathtt{rtol}^{-1/4}$ and $\mathtt{rtol}^{-1/3}$. The error-exponent bands $[0.9,1.1]$ and $[0.6,0.73]$ separate the intended law from its neighbours ($2/3$ and $4/3$ for RK4IP; $1/2$ and $1$ for the split step).

| Check | Reference | Measured | Tolerance |
|---|---|---|---|
| RK4IP, error exponent in `rtol` ($10^{-5}$ to $10^{-9}$) | 1 | 0.994 | 0.9 to 1.1 |
| RK4IP, step exponent | $-1/4$ | $-0.246$ | $-0.30$ to $-0.20$ |
| RK4IP, largest error over `rtol` | exact solution | 22.6 | 70 |
| split step, error exponent ($10^{-4}$ to $10^{-8}$) | 2/3 | 0.673 | 0.6 to 0.73 |
| split step, step exponent | $-1/3$ | $-0.332$ | $-0.383$ to $-0.283$ |
| split step, largest error over $\mathtt{rtol}^{2/3}$ | exact solution | 0.814 | 2.4 |
| RK4IP, order of each pair of a fixed-step ladder (160 to 2560 steps) | 4 | 3.79 to 3.98 | 3.6 to 4.2 |
| split step, order of each pair (40 to 2560 steps) | 2 | 2.0000 to 2.0070 | 1.95 to 2.05 |

The RK4IP ladder starts at 160 steps because the method is pre-asymptotic below about 320, hence its band reaching down to 3.6; the grid floor, $6\times10^{-10}$, stays below the error up to 2560 steps.

## Error plot

```{image} ../_static/validation/laws-error-light.svg
:class: only-light
:alt: Relative error and accepted steps against rtol on log axes for RK4IP and split step, with dashed bound lines.
:width: 540px
```

```{image} ../_static/validation/laws-error-dark.svg
:class: only-dark
:alt: Relative error and accepted steps against rtol on log axes for RK4IP and split step, with dashed bound lines.
:width: 540px
```

Left, the error against `rtol` for both methods and the dashed bounds $70\,\mathtt{rtol}$ and $2.4\,\mathtt{rtol}^{2/3}$. Right, the accepted steps.

## Convergence

```{image} ../_static/validation/laws-ladder-light.svg
:class: only-light
:alt: Relative error against the number of fixed steps on log axes: RK4IP falls with slope minus 4 and split step with slope minus 2, each next to a dashed guide of its order.
:width: 540px
```

```{image} ../_static/validation/laws-ladder-dark.svg
:class: only-dark
:alt: Relative error against the number of fixed steps on log axes: RK4IP falls with slope minus 4 and split step with slope minus 2, each next to a dashed guide of its order.
:width: 540px
```

The error after $z=\pi L_D/2$ at a fixed step, against the dashed guides $n^{-4}$ and $n^{-2}$: the ladder measures the order of each method directly, free of the controller.

## Limits

One smooth, integrable case tests the laws; fields that stay pre-asymptotic longer, such as a supercontinuum, are checked by self-consistency on the supercontinuum page.

## Rerun

```
just verify -k solver_laws
just validation-figures
```
