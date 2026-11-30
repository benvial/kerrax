# Supercontinuum benchmark

<!-- type: validation -->

kerrax reproduces the supercontinuum case of Dudley, Genty and Coen (Rev. Mod. Phys. 78, 1135, 2006, Fig. 3) to within $3\times10^{-4}$ in the relative $L^2$ distance of its power spectra between two solver tolerances, and its $-30$ dB spectral edges land within $0.04$ nm of the values of an independent implementation.

## Reference and case

No stored spectrum is compared: a frozen spectrum made by kerrax proves nothing, and one made by another code differs in its discretisation. The reference is kerrax's own RK4IP at `rtol` $10^{-8}$, on a grid ($2^{14}$ points over 12.5 ps) fine enough for the time step not to matter; the other checks are features computed independently.

The case is a 50 fs sech pulse ($T_0=28.4$ fs, $P_0=10$ kW) at 835 nm in a photonic crystal fibre with $\gamma=0.11\ \mathrm{W^{-1}m^{-1}}$, the dispersion coefficients $\beta_2,\dots,\beta_{10}$ of the paper, the Blow-Wood Raman response ($f_R=0.18$) and self-steepening, over 15 cm. The reference run takes 10825 accepted steps.

## Measured against tolerance

Each tolerance is a law times a measured constant times 3, or a bound that holds by construction.

| Check | Reference | Measured | Tolerance |
|---|---|---|---|
| RK4IP at `rtol` $10^{-7}$, spectrum, relative $L^2$ | RK4IP at $10^{-8}$ | $2.9\times10^{-4}$ | $1\times10^{-3}$ |
| same, smoothed over 1 THz, above $-40$ dB | RK4IP at $10^{-8}$ | 0.0084 dB | 0.03 dB |
| split step at `rtol` $10^{-5}$, 5 cm, relative $L^2$ | RK4IP at $10^{-8}$ | $7.2\times10^{-4}$ | $2.5\times10^{-3}$ |
| photon number drift, `rtol` $10^{-8}$ | input value | $3.5\times10^{-7}$ | $1.5\times10^{-6}$ |
| photon number drift, `rtol` $10^{-7}$ | input value | $4.7\times10^{-6}$ | $1.5\times10^{-5}$ |
| $-30$ dB blue / red edge at 5 cm | 523.0 / 1202.7 nm | 523.02 / 1202.67 nm | 2 nm |
| $-30$ dB blue / red edge at 15 cm | 496.7 / 1286.5 nm | 496.68 / 1286.48 nm | 2 nm |
| dispersive wave peak | 613 to 684 nm | 643.0 nm | inside the band |
| highest non-physical bin, relative to the peak | no content | $-311$ dB | below $-200$ dB |
| Taylor remainder slopes of a band-energy gradient | 2 | 2.0000 to 2.0002 | 1.9 to 2.1 |

The photon number, not the energy, is the invariant of the model with shock and Raman on, which is why the drift is measured on it; its tolerance is $150\,\mathtt{rtol}$. The edge values come from an independent implementation and agree across tolerances, grids and the clipping of the shock factor. The dispersive-wave band is the phase-matching condition $\beta(\omega)-\beta(\omega_s)-\beta_1(\omega_s)(\omega-\omega_s)=\gamma P_s/2$ for a soliton at 835 nm with peak power from 38 kW down to zero. The grid reaches bins at $\omega\le0$; the shock factor is clipped there, so only round-off feeds them.

## Error plot

```{image} ../_static/validation/dudley-spectrum-light.svg
:class: only-light
:alt: Spectrum at 15 cm in dB against wavelength, and below it the smoothed dB difference between RK4IP at rtol 1e-7 and 1e-8, inside plus and minus 0.03 dB.
:width: 540px
```

```{image} ../_static/validation/dudley-spectrum-dark.svg
:class: only-dark
:alt: Spectrum at 15 cm in dB against wavelength, and below it the smoothed dB difference between RK4IP at rtol 1e-7 and 1e-8, inside plus and minus 0.03 dB.
:width: 540px
```

Top, the reference power spectrum after 15 cm. Bottom, the difference of the 1 THz-smoothed spectra at `rtol` $10^{-7}$ and $10^{-8}$ where either exceeds $-40$ dB; the dashed lines are the tolerance.

## Convergence

```{image} ../_static/validation/dudley-convergence-light.svg
:class: only-light
:alt: Relative L2 error of the spectrum against rtol on log axes, and the Taylor remainder against the step on log axes with a slope-2 guide.
:width: 540px
```

```{image} ../_static/validation/dudley-convergence-dark.svg
:class: only-dark
:alt: Relative L2 error of the spectrum against rtol on log axes, and the Taylor remainder against the step on log axes with a slope-2 guide.
:width: 540px
```

Left, the relative $L^2$ distance of the 15 cm spectrum from the reference at `rtol` $10^{-5}$, $10^{-6}$ and $10^{-7}$: 0.014, 0.0037 and $2.9\times10^{-4}$. Right, the Taylor remainder $|J(x+\varepsilon v)-J(x)-\varepsilon\langle\nabla J,v\rangle|$ of the energy fraction in 450 to 600 nm after 5 cm, for one random direction over all inputs ($\gamma$, $\beta_2$, $\beta_3$, $\alpha$, the envelope and the length) on a frozen step schedule. A correct gradient gives slope 2, a wrong one slope 1.

## Limits

The fine structure of the raw spectrum is not reproducible at a loose tolerance, which is why the dB comparison is smoothed over 1 THz. The checks are self-consistency and independent features, not a spectrum from another code: an error shared by every tolerance and both methods is caught only by the closed-form checks of the operator terms.

## Rerun

```
just verify -k dudley
just validation-figures
```

The second command rewrites the figures and `validation.json` this page quotes. A comparison against `gnlse-python` on its own grid runs with `just verify -k gnlse` when that package is installed by hand.
