Source data for "Structure makes quantum circuits trainable" (W. Xie, W. Szpankowski, A. Grama)
=====================================================================================================

Data behind the plotted figures of the latest version of the paper (arXiv:2611.18378v2, revision of 18 December 2026).
Figures 1, 2 and 3 are schematic illustrations and have no underlying data. The Supplementary Information has no figures.
Equation, section and figure numbers below are those of arXiv:2611.18378v2.

Files
-----

- `Fig4.csv`: Figure 4, panels (a) and (b), $n = 2, \dots, 20$.
- `Fig5.csv`: Figure 5, $n = 4, \dots, 20$.

Figure 4 (Fig4.csv)
-------------------

Exact variance (solid line), lower bound (squares), upper bound of Equation (11) (circles) and trivial bound
$4 (\lVert H \rVert_\infty)^2 (\lVert M \rVert_\infty)^2$ (dashed line), on a logarithmic scale. The lower bound drawn in the figure is the
larger of the lower bound of Equation (12) (first perspective) and the lower bound of Equation (14) (second perspective); the file gives
both of them as well. The upper bound is evaluated after compression to the irreducible invariant subspace that carries $\rho$.
Columns `a_*` belong to panel (a), columns `b_*` to panel (b).

(a) Free fermions (Supplementary Sections S8.4.1 and S8.4.2): $\rho = \lvert 0^{\otimes n} \rangle\langle 0^{\otimes n} \rvert$, $M = Z^{(1)} = -i \gamma_1 \gamma_2$, $H = \gamma_1 \gamma_2 / 2$.

- `a_exact_variance`: $4(n-1) / \left(n (2n-1)^2\right)$
- `a_lower_bound`: the larger of `a_lower_bound_first_perspective` and `a_lower_bound_second_perspective` (squares). It is $9/16$ of the variance at $n = 2$; for $n \geq 3$ it is $\max\{(n(2n-1)/4^{n-1})^2, \min\{1, (n-4)/4\}\}$ times the variance.
- `a_lower_bound_first_perspective`: lower bound of Equation (12)
- `a_lower_bound_second_perspective`: lower bound of Equation (14)
- `a_upper_bound`: $\frac{1}{2n-1}\left[1 + \frac{2}{n^2} \sum_{j=1}^{\lfloor n/2 \rfloor} (8 j^2 - n)^2 \, C(2n, n-2j) / C(2n, n)\right]^{1/2}$, evaluated on the even-parity subspace
- `a_trivial_bound`: $1$, since $\lVert H \rVert_\infty = 1/2$ and $\lVert M \rVert_\infty = 1$

(b) $\mathrm{SU}(2)$ collective spin (Supplementary Section S8.3): $\rho = \lvert n/2 \rangle\langle n/2 \rvert$, $M = S_X + S_Y + S_Z$, $H = -i S_Z$.

- `b_exact_variance`: $n^2 / 6$
- `b_lower_bound`: the larger of `b_lower_bound_first_perspective` and `b_lower_bound_second_perspective` (squares); equal to the exact variance for every $n \neq 3$, and $9/16$ of it at $n = 3$
- `b_lower_bound_first_perspective`: lower bound of Equation (12)
- `b_lower_bound_second_perspective`: lower bound of Equation (14)
- `b_upper_bound`: $n^3 (n+1)(n+2) / \left(4 \sqrt{3(2n+1)}\right)$, evaluated on the irreducible invariant subspace of spin $n/2$
- `b_trivial_bound`: $3 n^4 / 4$, since $\lVert H \rVert_\infty = n/2$ and $\lVert M \rVert_\infty = \sqrt{3}\, n/2$

Figure 5 (Fig5.csv)
-------------------

Setting (Supplementary Section S8.5): $G = \mathrm{SU}(n)$ acting on $n$ qubits through the compound (number-conserving fermionic)
representation; $\rho = \lvert + \rangle\langle + \rvert^{\otimes n}$, $M = X_1 X_2$, $H = -(i/2)(X_1 X_2 + Y_1 Y_2)$; $U_-$ and $U_+$ Haar-distributed on $\Pi(\mathrm{SU}(n))$.

- `exact_variance`: $(2n^3 - 3n - 2) / \left(n^2 (n-1) (n+1)^2\right)$ (solid line)
- `in_algebra_part`: $n / \left((n-1) (n+1)^2\right)$ (dashed line), the contribution of the component of $M$ inside the algebra. The figure draws both lines for real $n$ between 4 and 20; the file gives their values at integer $n$.
- `case3_lower_bound`: the lower bound drawn in the figure (squares), which is `case3_lower_bound_second_perspective`
- `case3_lower_bound_first_perspective`: lower bound of Equation (12), evaluated for $n = 4, 5, 6$ only (empty for $n \geq 7$)
- `case3_lower_bound_second_perspective`: lower bound of Equation (14), $(n-1)/n^3 + (n-2)/\left(n^2 (n-1)\right)$
- `algorithm_estimate`: mean of $N$ runs of Algorithm 1 in its exact form (four-term shift rule, $\gamma = 2$), every run simulated with seed 2026 (circles)
- `error_bar`: certified accuracy $0.999/n^2$, guaranteed with probability at least $1 - \delta$, $\delta = 10^{-3}$
- `runs_exact_rule`: $N = \left\lceil 32 \ln(2/\delta) / (0.999/n^2)^2 \right\rceil$
- `runs_finite_difference`: number of runs that the finite-difference form would need for the same guarantee
