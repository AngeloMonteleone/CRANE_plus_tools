# CRANE_plus_tools 
Repository related to non Machine Learning computations for my Master's Thesis

## Study of the interation steps
There are two scripts which perform a convergence study in time:
- test_PFC_dt.py
- test_PFC_v2_dt.py

They work by increasing constantly the integration timestep $\Delta t$ and they compare all the evolutions with the reference one (the one with the smallest timestep), through the analysis of the $L_1$ norm. If $\psi_i(x,t)$ is the evolution with timestep $\Delta t = \Delta t_i$ then the error is:

$$ E(t,\Delta t) =  ||\psi_i(x,t)-\psi_0(x,t)||_1 $$

## References
- 3MS group at TU Dresden, GitLab, https://gitlab.com/3ms-group/hybrid-pfc/-/blob/master/simulation/Pre/parameter/Pre_modelParameters.m?ref_type=heads
