# CRANE_plus_tools 
Repository related to non Machine Learning computations for my Master's Thesis

## Convergence studies
To perform a convergence study of the PFC model, using the PFC_hex_v2 class of the _PFC_classes_ library use the codes
- test_PFC_v2_dt.py for time convergence
- test_PFC_v2_dx.py for space convergence

The first one works by increasing constantly the integration timestep $\Delta t$ and they compare all the evolutions with the reference one (the one with the smallest timestep), through the analysis of the $L_1$ norm:

$$ E(T,\Delta t) = ||\psi_{\Delta t}(\vec{r},T) - \psi_{\Delta t_{\text{ref}}}(\vec{r},T)||_1 $$

The second one is similar and computes the error

$$ E(T,\Delta x) = ||\psi_{\Delta x}(\vec{r},T) - \psi_{\Delta x_{\text{ref}}}(\vec{r},T)||_1 $$

## Phase space study
The 2D PFC model has a phase diagram allowing for three different phases to form. To study this we can use the code _test_PFC_v2_phase_space.py_ which has a similar setting as the convergence studies and varies the temperature parameter $\lambda$ of the PFC_hex_v2 class and/or the average density. This can be used to detect a phase transition to the liquid phase, for instance this is an example of transition to the liquid phase, as for $\psi_0=0.425$ the simulation shows $\psi\to\psi_0$ in the whole domain for $t\to\infty$

<p align="center">
  <img width=350 src="nonML/images/phase_space_eps_04.png">
  <img height=350 src="nonML/images/results.png">
</p>

## References
- 3MS group at TU Dresden, GitLab, https://gitlab.com/3ms-group/hybrid-pfc/-/blob/master/simulation/Pre/parameter/Pre_modelParameters.m?ref_type=heads
