# CRANE_plus_tools 
Repository meant to showcase my Master's Thesis work. There are three main directories:
- `nonML`: for strictly non Machine Learning studies, such as convergence tests for my simulations and analyisis of the phase space of the PFC model
- `CRANE`: for Machine Learning related tasks, such as codes analysing the output of the trained models, test codes and dataset production. This folder contains the source code of [CRANE](https://github.com/dlanzo/CRANE), developed by [Daniele Lanzoni](https://github.com/dlanzo), one of the co-supervisors of my Thesis. That is the code used for ML computations. The `CRANE/train.py` file is a sample of the training algorithm
- `utilties`: for libraries for the integration of PFC equations and other utilties. `utilities/PFC_classes.py` is described in the repository [PF_PFC_modeling](https://github.com/AngeloMonteleone/-MScThesis-PF_PFC_modeling)
# CRANE
This is an extract from my MSc presentation, exmplaining the network structure.

<p>
    <img src="NN_architecture.png">
</p>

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
## Convertion tool
The code _convert.py_ can be used to produce additional data from a given dataset (or a part thereof). It can convert to vtk or png files and produce derived fields, such as the power spectrum (used in the **principal wavenumber analysis**) or the amplitude expansion (used in **geometry tests**)
## Testing process
The CRANE code, outputs in the CRANE/train_logs folder the information about the trained models. This directory is parsed by the script _test_script_evo_new.py_, where the line:
```python
model = compare_losses("train_logs/" + args.model_name, model_class, args.save_path +"/results.txt",device="cpu",apply_div=False)
```
selects the training epoch with the lowest validation loss. Then the line:
```python
dataloader = get_dataloader(args.test_file_name)
```
obtains the dataloader associated with the testset (_args.test_file_name_ is the name of the txt file containing the paths to the testset). These two functions are in the _CRANE/test_tools/ML_tools.py_ library. Then the script inputs the first frame of each evolution to the selected model, whose output is compared with the rest of the evolution. This is what produces the test results that we mention later on in this repository, for convenience they can be put in a folder _CRANE/test_results_. There are options to save .npy files associated with the true and predicted evolutions and to compare derived fields such as the stress tensor (see [PF_PFC_modeling](https://github.com/AngeloMonteleone/-MScThesis-PF_PFC_modeling) for more information).
```python
if(args.field_to_evaluate=="stress00"):
                    toappend = PFC_true.micro_elasticity(0,0,qx,qy,q2)
                elif(args.field_to_evaluate=="stress01"):
                    toappend = PFC_true.micro_elasticity(0,1,qx,qy,q2)
                elif(args.field_to_evaluate=="stress10"):
                    toappend = PFC_true.micro_elasticity(1,0,qx,qy,q2)
                elif(args.field_to_evaluate=="stress11"):
                    toappend = PFC_true.micro_elasticity(1,1,qx,qy,q2)
```
Relevant quantities, like energies and field extrema are computed, along with MSE and MAE losses and plots of said quantities.
## Atom detection
There are two scripts which are to be used together, for the detection of atomic centers. The first one is _detect.py_ which uses a simple mechanism to detect the center of mass of each atomic peak. This is to be used both on the true data and on the output data of a NN (for instance the output of a test), producing as a result. Let's say your data is in the aforementioned example directory _data/mydata/evo_n_, and the output data of the model in a directory _test/outdata/evo_n_, tehn this code will add to the file tree information about the atom positions
```console
(venv) name@local:~/CRANE$ python --path_dir data/mydata --fr_start 0 --fr_end 200 --num_evos 10
(venv) name@local:~/CRANE$ python --path_dir test/outdata --fr_start 0 --fr_end 200 --num_evos 10
```
```console
data/mydata/evo_0
    data/mydata/evo_0/frame_0.npy
    data/mydata/evo_0/atom_positions_frame_0.npy
    data/mydata/evo_0/frame_1.npy
    data/mydata/evo_0/atom_positions_frame_1.npy
    data/mydata/evo_0/frame_2.npy
    data/mydata/evo_0/atom_positions_frame_2.npy
    .
    .
    .
```
and
```console
test/outdata/evo_0
    test/outdata/evo_0/frame_0.npy
    test/outdata/evo_0/atom_positions_frame_0.npy
    test/outdata/evo_0/frame_1.npy
    test/outdata/evo_0/atom_positions_frame_1.npy
    test/outdata/evo_0/frame_2.npy
    test/outdata/evo_0/atom_positions_frame_2.npy
    .
    .
    .
```
Then using the _distance.py_ code you can get the distance between true and predicted atom positions and have as a result the number of misplaced atoms in the predicted evolution at any given instant. Using:
```console
(venv) name@local:~/CRANE$ python distance.py --direc_1 data/mydata --direc_2 test/outdata --fr_start 0 --fr_end 200
```
you will have graphs with the number of detected and undetected atoms over time for each evolution, as well as for a statistic on the whole dataset.
## Principal wavenumber analysis
An important analysis involves the reproduction of the principal wavenumber $q_0$, parameter of the PFC model, which should be the first peak of the power spectrum of the PFC field. The power spectra:

$$ P(\vec{q}) = \frac{|\hat{\psi}|^2}{\max_{\vec{q}}\{|\hat{\psi}|^2\}} $$

need to be computed beforehand using _convert.py_, where $\hat{\psi}$ is the Fourier transform of the PFC field.
The code _ANGLE_AVG.py_, together with the library _utilities/angular.py_, computes the angular average of the power spectra of a generated dataset and of the output of a network, producing both .npy data regarding the angular average and plots comparing this quantity between the true and predicted data. The average is computed as:

$$ \langle P\rangle(|\vec{q}|) = \frac{1}{|S_{|\vec{q}|}|}\sum_{(q_x,q_y)\in S_{|\vec{q}|}}P(q_x,q_y) $$

where $P(q_x,q_y)$ is the power spectrum at a given point of the reciprocal lattice and $S_{|\vec{q}|}$ represents the set of all wavevectors that share the same magnitude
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
