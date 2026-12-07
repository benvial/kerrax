# LLE solitons and scans

<!-- type: validation -->

kerrax's Lugiato-Lefever solitons sit on the published scalings: the existence limit $\zeta_0=\pi^2f^2/8$ to within 0.0044, the mean power to $1.3\,\%$, Yi's Raman shift to $1.9\,\%$ at $\zeta_0=16$, and the dispersive wave on its phase-matching root to 0.37 modes.

## References and case

No second Lugiato-Lefever code runs in the test environment, so the references are closed forms and published scalings, each used only where it is valid. The ring is silicon nitride, radius $100\ \mu\mathrm{m}$, group index 2.1, $\gamma=1\ \mathrm{W^{-1}m^{-1}}$, carrier 1550 nm, critically coupled with an intrinsic quality factor of $2\times10^6$. Unless stated, $\beta_2=-3000\ \mathrm{ps^2/km}$, which gives the normalised dispersion $d_2=D_2/\kappa=0.718$. The normalised detuning is $\zeta_0=2(\omega_0-\omega_p)/\kappa$, positive on the red side of the resonance, and $f^2$ the normalised pump power. Newton steady states are the reference for time stepping; the scans below run `evolve` from vacuum noise.

## Measured against tolerance

Each tolerance is the law, times the constant measured on this implementation, times 3.

| Check | Reference | Measured | Tolerance |
|---|---|---|---|
| Last $\zeta_0$ of a continuation at $f^2=6$ | $\pi^2f^2/8=7.4022$ | 7.40 | $\pm0.0132$ |
| same at $f^2=12$ | 14.8044 | 14.80 | $\pm0.0132$ |
| Mean power at $f^2=12$, $\zeta_0=10$ | $f^2/\zeta_0^2+\frac{2}{\pi}\sqrt{d_2\zeta_0}=1.826$ | 1.802 ($-1.33\,\%$) | 4 % |
| Raman shift over Yi's formula, $\zeta_0=16$ | 1 | 0.981 | $\pm0.057$ |
| same, $\zeta_0=20$ | 1 | 1.003 | $\pm0.057$ |
| Dispersive wave peak, $\zeta_0=6$, from the root of $D_\mathrm{int}(\mu)+\delta+vD_1\mu=0$ | 82.30 | 82 | $\pm1.11$ modes |
| same, $\zeta_0=10$ | 83.63 | 84 | $\pm1.11$ modes |
| Scan from noise, one-soliton keys of four after a 20-lifetime hold | at least 3 | 4 | at least 3 |
| same, comb power against Newton, relative $\ell_2$, worst key | Newton soliton | $1.22\times10^{-6}$ | $3.7\times10^{-6}$ |
| same, transmission against Newton, worst key | Newton soliton | $4.4\times10^{-7}$ | $1.3\times10^{-6}$ |
| Scan: lag of the soliton's end after $\pi^2f^2/8$, worst of four keys | 0 to 0.75 | 0.246 | 0.75 |
| Ikeda map, $|\Delta C|/C/\alpha_\mathrm{tot}$, worst of three | $O(\alpha_\mathrm{tot})$ | 0.506 | 1.52 |
| Ikeda map, log-log slope in $\alpha_\mathrm{tot}$ | 1 | 1.060 | 0.82 to 1.18 |

The mean-power law and Yi's formula are large-$\zeta_0$ limits. The Raman ratio converges as $\zeta_0$ grows, 0.892, 0.948, 0.981 and 1.003 at $\zeta_0=8,12,16,20$, so it is tested from 16 on. Yi's formula, $\Omega=-8T_RD_2/(15\kappa D_1^2\tau_s^4)$, uses the soliton width $\tau_s$ fitted from the FWHM of the comb with its background removed, since the closed-form width is 10 to 40 % off at these detunings; the shift is red. The existence-limit continuation starts at $\zeta_0=8$ for $f^2=12$: from $\zeta_0=4$ the branch folds back onto the flat state at 12.02, a feature of the branch and not of the limit.

In the dispersive-wave check, the comb lines sit at $\omega_p+\mu D_1(1-v)$ with $v$ the drift, so phase matching includes the detuning and the drift; the root of $D_\mathrm{int}=0$ alone is 2.3 and 3.6 modes from it, and the peak is 2.0 and 4.0 modes from that bare root, so the check tells the two apart. The scan from noise counts one soliton in all four keys, a majority being required because the count depends on the noise realisation; the soliton persists to $\pi^2f^2/8$ plus a lag proportional to the scan speed (20 photon lifetimes per unit of $\zeta_0$).

## Error plot

```{image} ../_static/validation/lle-scan-light.svg
:class: light-only
:alt: Peak power over mean power against detuning for four scans from vacuum noise, rising on the soliton plateau and dropping to one just after the dashed existence limit.
:width: 540px
```

```{image} ../_static/validation/lle-scan-dark.svg
:class: dark-only
:alt: Peak power over mean power against detuning for four scans from vacuum noise, rising on the soliton plateau and dropping to one just after the dashed existence limit.
:width: 540px
```

Peak over mean intracavity power along four detuning scans from noise at $f^2=12$ (key 0 in the signal colour). The ratio is about 13 to 14 on the soliton and 1 on the flat state; the dashed line is $\pi^2f^2/8$, and the drop lies $0.25$ after it at most.

```{image} ../_static/validation/lle-wave-light.svg
:class: light-only
:alt: Comb line power in dB against mode number with a dispersive-wave peak near mode 84; two dashed vertical lines mark the phase-matching root and the bare dispersion root.
:width: 540px
```

```{image} ../_static/validation/lle-wave-dark.svg
:class: dark-only
:alt: Comb line power in dB against mode number with a dispersive-wave peak near mode 84; two dashed vertical lines mark the phase-matching root and the bare dispersion root.
:width: 540px
```

Comb lines of the soliton at $\zeta_0=10$ with $\beta_2=-300\ \mathrm{ps^2/km}$ and a third-order term $D_3=-3D_2/80$. The dashed ink line is the phase-matching root with detuning and drift (83.6), the grey one the root of $D_\mathrm{int}=0$ (80); the peak sits at mode 84.

```{image} ../_static/validation/lle-raman-light.svg
:class: light-only
:alt: Ratio of the measured Raman shift to Yi's formula against detuning, rising from 0.89 at 8 to 1.00 at 20, with the tolerance band shaded from 16.
:width: 540px
```

```{image} ../_static/validation/lle-raman-dark.svg
:class: dark-only
:alt: Ratio of the measured Raman shift to Yi's formula against detuning, rising from 0.89 at 8 to 1.00 at 20, with the tolerance band shaded from 16.
:width: 540px
```

The measured Raman shift over Yi's formula for $f^2=40$ and the silica response; the shaded band is the tolerance on the two tested detunings.

## Convergence

```{image} ../_static/validation/lle-ikeda-light.svg
:class: light-only
:alt: Relative difference of the comb power between the Ikeda map and the mean-field soliton against round-trip loss on log axes, a line of slope one under a dashed tolerance line.
:width: 540px
```

```{image} ../_static/validation/lle-ikeda-dark.svg
:class: dark-only
:alt: Relative difference of the comb power between the Ikeda map and the mean-field soliton against round-trip loss on log axes, a line of slope one under a dashed tolerance line.
:width: 540px
```

The Ikeda map propagates the field once around the ring with the GNLSE solver and couples it to the bus,

$$E_{n+1}=\sqrt\theta\,E_\mathrm{in}+\sqrt{1-\theta}\,e^{-i\delta_0}\,\mathcal P_L[E_n].$$

The mean-field Lugiato-Lefever equation is its limit as the round-trip loss $\alpha_\mathrm{tot}\to0$ at fixed normalised parameters, so the relative difference of the comb power after $30/\alpha_\mathrm{tot}$ round trips must vanish in proportion to $\alpha_\mathrm{tot}$. At $\alpha_\mathrm{tot}=6.7\times10^{-3}$, $1.3\times10^{-2}$ and $2.7\times10^{-2}$ the differences are $-3.1\times10^{-3}$, $-6.4\times10^{-3}$ and $-1.4\times10^{-2}$; the case is $N=128$ modes, $\zeta_0=10$, $f^2=20$, four RK4IP steps per round trip.

## Limits

The mean-field equation is the model: its validity conditions (small round-trip loss, detuning and Kerr phase) are the user's to check, and the Ikeda comparison above measures the error they cause. The dispersion is referenced to $\omega_0$, which omits the pump-offset drift of a localised state, a relative shift of the repetition rate of $1.6\times10^{-7}$ at $\zeta_0=30$. This page validates the fields, not gradients: through chaotic dynamics a gradient grows as $e^{0.42\kappa t}$, and the gradient of a steady comb is taken with `steady_state`.

## Rerun

```
just verify -k lle
just validation-figures
```
