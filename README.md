# BH–NS disk ejecta emulator

Predicts five disk-wind ejecta quantities from the initial conditions of a black hole – neutron star post-merger disk. Choose `lhd30` for the three-parameter model or `lhd100` for the seven-parameter model. 

This repository accompanies *Emulating disk ejecta from black hole-neutron star mergers* by [Joseph Bardwell and Rodrigo Fernández (2026), Physical Review D, in press](https://doi.org/10.1103/kgq4-t663), [arXiv:2612.15674](https://arxiv.org/abs/2612.15674)

**Citation:** If you use the emulator or the simulation data in your research, please cite the paper and the [BH–NS disk ejecta emulator repository](https://github.com/jbardwel13/bhns-disk-emulator).

**License:** The code, trained model files, documentation, and simulation table in this repository are licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). You may share and adapt these materials for any purpose, including commercial use. When sharing them, credit Joseph Bardwell and Rodrigo Fernández, link to the license, and indicate any changes you made.

**Simulation data:** [Table IV (CSV)](bhns_disk_simulations.csv) lists the initial conditions and ejecta properties of all 100 simulations. The first 30 rows are Dataset 1 and the remaining 70 are Dataset 2. Values and units follow Table IV, with disk compactness included as the final column.


## Quick start on macOS or Linux

The emulator requires Python 3.9 or later and NumPy 1.24 or later. NumPy is the only external dependency. If your Python environment already meets these requirements, download the repo, open a terminal in the directory containing `predict.py`, and run either example below.

### One system: enter your values directly

```bash
python3 predict.py lhd30 --bh_mass_Msun 6.5 --disk_mass_Msun 0.08 --alpha 0.065
```

This prints five predictions and the warning flags as JSON. For the full model, supply all seven inputs:

```bash
python3 predict.py lhd100 --bh_mass_Msun 6.5 --disk_mass_Msun 0.08 --alpha 0.065 --radius_km 55 --entropy 7.8 --Ye 0.15 --spin 0.84 --output-level 2
```

### Several systems: read a CSV

You also have the option to input a csv, to predict as many systems as you would like. Edit either example CSV (or create your own matching their format) and select its matching model:

```bash
python3 predict.py lhd100 --input-csv example_lhd100.csv --output-csv results.csv --output-level 2
python3 predict.py lhd30 --input-csv example_lhd30.csv --output-level 1
```

Each row describes one system. Headers use the same keyword names as the Python interface. Extra columns such as a sample ID are copied to the output. Results are appended in columns such as `predictions.fdisk` and, at level 2, `jacobian.fdisk.alpha`. Without an output filename, the script writes `<input_stem>_predictions.csv` beside the input.

## Inputs

| Keyword | Meaning and units | Model |
|---|---|---|
| `bh_mass_Msun` | Remnant black-hole mass in solar masses | Both |
| `disk_mass_Msun` | Initial disk mass in solar masses | Both |
| `alpha` | Dimensionless viscosity parameter | Both |
| `radius_km` | Initial torus density-peak radius in km | LHD100 |
| `entropy` | Initial entropy in Boltzmann constants per baryon | LHD100 |
| `Ye` | Initial electron fraction | LHD100 |
| `spin` | Dimensionless black-hole spin | LHD100 |

The reduced model assumes spin 0.8, initial electron fraction 0.15 and nominal entropy 8. It evaluates the prescribed radius as a function of BH mass (can cite these equations from the paper or not). Both models use disk compactness internally, defined as (BH mass / 5 solar masses) × (50 km / radius).

## Reading the output

| Output level | Fields |
|---|---|
| 0 | Five ensemble predictions and three warning flags described below |
| 1 | Also returns `ensemble_std`, feature- and target-level warning details |
| 2 | Also returns `jacobian[output][input]` |

**Timing.** Requesting the full Jacobian at level 2 took roughly **20× as long** compared to level 0. These are medians over five runs of 100 inputs evaluated one at a time. Timing depends on hardware.

| Output | Quantity | Unit |
|---|---|---|
| `fdisk` | Fraction of initial disk mass ejected | fraction |
| `vinf` | Mean asymptotic ejecta velocity | units of c |
| `mwv` | Mass-weighted mean radial velocity | units of c |
| `log10_X_La` | Base 10 logarithm of the mass-weighted mean ejecta lanthanide fraction | log10 fraction |
| `final_Ye` | Mass-weighted mean final electron fraction | fraction |

Each target uses 50 equal-weight members. Velocities are averaged in units of c. Lanthanide predictions are averaged in log10 space. Ensemble dispersions use the population standard deviation (denominator 50) in the named output's units. `ensemble_std["log10_X_La"]` is in dex. Lanthanide Jacobian entries are in dex per input unit. Dispersion quantifies model disagreement and has no assigned probability coverage.

The Jacobian differentiates the reported ensemble prediction with respect to the physical arguments, including all internal conversions. For example, `jacobian["vinf"]["radius_km"]` is in units of c per km. LHD30 BH-mass derivatives include the radius prescription, with the lower-mass branch used at 5, 8 and 10 solar masses. A gradient-based sampler can combine this Jacobian with its own likelihood and prior.

Extrapolation checks compare each internal input to the observed minimum and maximum, including compactness derived from the supplied or prescribed radius. All five targets use the same simulations within each dataset. A point inside these feature bounds can still be far from any simulated combination. The exact bounds are in `models/<dataset>/domain.json`.

## Citation

[Bardwell, J. & Fernández, R. (2026), Physical Review D, in press](https://doi.org/10.1103/kgq4-t663), [arXiv:2612.15674](https://arxiv.org/abs/2612.15674)

## Boundary and dispersion warnings

Each prediction includes three independent booleans. At output level 1 or 2, use the detail fields to identify what triggered a warning.

| Flag | Trigger | Detail field |
|---|---|---|
| `extrapolated` | Any model feature lies outside its observed minimum and maximum. | `outside_training_range`, by feature |
| `near_boundary` | Any feature lies inside its observed range and within 5% of the full span of either endpoint, including the endpoint itself. | `near_boundary_by_feature` |
| `high_dispersion` | Any target's 50-member standard deviation exceeds its own reference 95th percentile. | `high_dispersion_by_target` |

For each model and target, we calculated the reference percentile by evaluating the deployed 50-member ensemble at every simulation input in that dataset (30 or 100 points). The lanthanide threshold uses log10 fraction in dex. Other targets use the units listed above. Thresholds are stored as `spread_p95` in the dataset's domain file. These are empirical diagnostics. A sampler can record them or apply its own domain policy. Predictions and derivatives remain available for flagged points.

The bounds describe individual features. They do not measure local sampling density or test all correlations among features. The 5% margin and 95th percentile are warning conventions. Neither measures posterior probability, interpolation error, or hydrodynamic uncertainty. 



### How radius affects the extrapolation flag

**LHD30.** The emulator calculates the disk radius from the black-hole mass using Eq. (1). It then computes the disk compactness and checks whether it falls within the training range. At output level 1 or 2, `outside_training_range["compactness"]` tells you whether compactness triggered the flag.

**LHD100.** You supply both the black-hole mass and the disk radius. The emulator uses them to compute compactness and checks it against the range across all training simulations. A radius can pass this check and still fall outside the nominal ±20% band in Table I for that particular mass. If you want your sampler to follow that band, require the radius to be between 0.8 and 1.2 times the value from Eq. (1).
