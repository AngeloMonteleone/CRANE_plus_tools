# CRANE_plus_tools 
Repository related to non Machine Learning computations for my Master's Thesis. There are two main directories:
- nonML: for strictly non Machine Learning studies, such as convergence tests for my simulations and analyisis of the phase space of the PFC model
- CRANE: for Machine Learning related tasks, such as codes analysing the output of the trained models, test codes and dataset production. It is meant to be merged with the content of the repository [CRANE](https://github.com/dlanzo/CRANE), developed my Daniele Lanzoni, one of the co-supervisors of my Thesis

# CRANE
## Dataset production
There are two codes to produce a dataset:
- _test_dataset.py_ using the class PFC_hex
- _test_dataset_v2.py_ using the class PFC_hex_v2
The code structure is similar, with some parameters devoted to the constants of the PFC model and others to the scope of the simulation. The CRANE code requires for training a txt file with the locations of the data. For instance you can store the datasets as in:
```console
data/mydata/evo_0
    data/mydata/evo_0/frame_0.npy
    data/mydata/evo_0/frame_1.npy
    data/mydata/evo_0/frame_2.npy
    .
    .
    .
data/mydata/evo_1
    data/mydata/evo_1/frame_0.npy
    data/mydata/evo_1/frame_1.npy
    data/mydata/evo_1/frame_2.npy
    .
    .
    .
data/mydata/evo_2
    data/mydata/evo_2/frame_0.npy
    data/mydata/evo_2/frame_1.npy
    data/mydata/evo_2/frame_2.npy
    .
    .
    .
```
Then when using _makepath.py_ you should give the _--path_ argument the value "data/mydata/evo" (along with the other required parameters). Example usage:
```console
(venv) name@local:~/CRANE$ python makepath.py --train 100 --valid 50 --test 50 --step 1 --rand 0 --path data/mydata/evo_ --num_frames 200 --window_size 200 --suffix 
```
An example of these txt files is provided in the repository
## Principal wavenumber analysis

# nonML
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

## Geometry tests
The code _test_PFC_v2_geometry.py_ is similar to the previous ones, but it is meant to be used on larger domains (possibly with the aid of HPC tools). The PFC model encodes a natural anisotropy, so a circular shaped domain will not evolve maitaining its shape, but will developed some facets which grow into dendrites over time. The initial shape and orientation of the seed influences the shape at longer time intervals. We report here two examples of a triangle shaped seed with different orientations (computation time ~1 day)
<p>
  <img width=350 src="nonML/images/triangle_0/snap_0.png">
  <img width=350 src="nonML/images/triangle_0/snap_350.png">
</p>
<p>
  <img width=350 src="nonML/images/triangle_15/snap_0.png">
  <img width=350 src="nonML/images/triangle_15/snap_350.png">
</p>
Using the code _convert2vtk.py_ we can convert any field \psi to its amplitude formulation and get an alternative coarse grained phase field on a smaller lattice
<p>
  <img width=350 src="nonML/images/triangle_0/amplitude_reduced_8/snap_0.png">
  <img width=350 src="nonML/images/triangle_0/amplitude_reduced_8/snap_350.png">
</p>
<p>
  <img width=350 src="nonML/images/triangle_15/amplitude_reduce_8/snap_0.png">
  <img width=350 src="nonML/images/triangle_15/amplitude_reduce_8/snap_350.png">
</p>

In the Thesis this approach has been used to construct a dataset of dendritic shapes, with the goal of training a Neural Network on it (goal: speed up computation on larger scales)

## References

- 3MS group at TU Dresden, GitLab, https://gitlab.com/3ms-group/hybrid-pfc/-/blob/master/simulation/Pre/parameter/Pre_modelParameters.m?ref_type=heads
