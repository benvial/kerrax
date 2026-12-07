# Raman self-frequency shift

<!-- type: validation -->

A fundamental soliton in kerrax shifts its spectrum to the red at the rate of Gordon's integral to within 0.23 % (Blow-Wood response, 200 fs) and 1.1 % (Lin-Agrawal, 200 fs), under tolerances of 1 % and 3.5 %.

## Reference and case

For a soliton $\sqrt{P_0}\,\mathrm{sech}(T/T_0)$ with $\gamma P_0T_0^2=|\beta_2|$, first-order perturbation theory in the Raman term gives

$$\frac{\mathrm d\Omega_c}{\mathrm dz}=-\frac{\gamma f_RE_s\Omega_0^2}{\pi}\int_0^\infty\mathrm{Im}\,\tilde H_R(x\Omega_0)\,\frac{x^3}{\sinh^2x}\,\mathrm dx,\qquad E_s=2P_0T_0,\quad\Omega_0=\frac{2}{\pi T_0}.$$

It reduces to $-8T_R|\beta_2|/(15T_0^4)$ when $\mathrm{Im}\,\tilde H_R$ is linear in $\Omega$ over the soliton spectrum. The integral is evaluated by quadrature on the transfer function of the response object itself, so a wrong sign of the transform or a wrong normalisation of $\tilde H_R$ shows as a rate of the wrong sign or size. The pulse is propagated with $\beta_2=-20\ \mathrm{ps^2/km}$, $\gamma=0.1\ \mathrm{W^{-1}m^{-1}}$, no shock, at `rtol` $10^{-8}$ over four dispersion lengths; the measured rate is the slope of the spectral centroid for $z\in[L_D,4L_D]$.

## Measured against tolerance

First-order perturbation theory leaves a residual that falls as $T_0^{-2}$; the tolerances are the measured residuals times 3.

| Case | Reference rate (rad/s per m) | Measured rate (rad/s per m) | Relative error | Tolerance |
|---|---|---|---|---|
| Blow-Wood, 200 fs | $-9.883\times10^{9}$ | $-9.906\times10^{9}$ | 0.23 % | 1 % |
| Lin-Agrawal, 200 fs | $-2.302\times10^{10}$ | $-2.327\times10^{10}$ | 1.08 % | 3.5 % |
| Blow-Wood, 500 fs | $-2.501\times10^{8}$ | $-2.502\times10^{8}$ | 0.037 % | 1 % |
| Blow-Wood, 500 fs, against the $T_R$ form $-8T_R|\beta_2|/(15T_0^4)$ | $-2.495\times10^{8}$ | $-2.502\times10^{8}$ | 0.26 % | 1 % |

The Lin-Agrawal response has a second, slow component, hence its larger residual.

## Error plot

```{image} ../_static/validation/raman-centroid-light.svg
:class: light-only
:alt: Spectral centroid in GHz against distance, a straight red-shifting line, with the Gordon-rate line over it.
:width: 540px
```

```{image} ../_static/validation/raman-centroid-dark.svg
:class: dark-only
:alt: Spectral centroid in GHz against distance, a straight red-shifting line, with the Gordon-rate line over it.
:width: 540px
```

The centroid of the 200 fs Blow-Wood soliton along $z$, and the dashed Gordon rate drawn from $z=L_D$. The two slopes differ by 0.23 %.

## Convergence

```{image} ../_static/validation/raman-error-light.svg
:class: light-only
:alt: Relative error of the Raman shift rate against soliton width on log axes, falling as the inverse square of the width, below the 1 percent tolerance line.
:width: 540px
```

```{image} ../_static/validation/raman-error-dark.svg
:class: dark-only
:alt: Relative error of the Raman shift rate against soliton width on log axes, falling as the inverse square of the width, below the 1 percent tolerance line.
:width: 540px
```

The relative error of the Blow-Wood rate against Gordon's integral for $T_0$ from 100 to 800 fs falls as $T_0^{-2}$, the order of the neglected terms: 0.89 % at 100 fs, 0.23 % at 200 fs, 0.037 % at 500 fs and 0.014 % at 800 fs. Only 200 and 500 fs are test cases; the others show the trend.

## Limits

The reference is a first-order result: for short solitons the neglected terms grow, so the agreement tests the law and the transfer function, not an exact shift. The test covers two responses and no shock term.

## Rerun

```
just verify -k raman_shift
just validation-figures
```
