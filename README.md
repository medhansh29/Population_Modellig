# Type IIP Supernova Population Modeling

This repository contains a simplified Python pipeline that replicates the core hierarchical Bayesian methodology described in the paper [Towards Characterization of the Type IIP Supernova Progenitor Population (Sanders et al., 2014)](https://arxiv.org/abs/1404.2004).

The goal of this project is to demonstrate **"shrinkage"**: the statistical phenomenon where poorly observed astronomical events (like a supernova obscured by bad weather) can be accurately reconstructed by modeling them simultaneously alongside well-observed events using a shared population prior.

---

## The Pipeline

The modeling is executed in three distinct phases, each handled by its own script:

### 1. `light_curve_model.py` - Defining the Physics

This script implements **Equation 1** from the referenced paper. It defines `sn_flux()`, a deterministic, 5-component piecewise function that mathematically describes the characteristic shape of a Type IIP supernova light curve:

- **Phase 1:** Power law rise (shock breakout)
- **Phase 2:** Exponential rise (to peak plateau)
- **Phase 3:** Exponential decline (plateau phase)
- **Phase 4:** Transitional rapid decline
- **Phase 5:** Radioactive Cobalt ($^{56}$Co $\rightarrow$ $^{56}$Fe) decay tail

You can run this script standalone to verify that the mathematical model produces a physically realistic light curve shape:

```bash
python3 light_curve_model.py
```

_(Outputs `sample_lightcurve.png`)_

### 2. `generate_synthetic_data.py` - Generating the Universe

Instead of downloading real telescope data, this script simulates a controlled universe of $N=5$ supernovae.

- It defines a set of "true" population hyperparameter distributions (e.g., the average plateau length across all Type IIP SNe).
- It draws specific physical parameters for 5 distinct supernovae from those distributions.
- It evaluates the `sn_flux()` model for each one on a typical 3-day wide-field survey cadence and injects Gaussian noise to simulate realistic observations.
- **The Crucial Step:** For "Supernova 5", it deliberately drops 90% of the data points. This creates a "data-poor" target that sets up the problem for the hierarchical model.

To generate the synthetic dataset (`synthetic_data.pkl`):

```bash
python3 generate_synthetic_data.py
```

_(Outputs `synthetic_population_grid.png` displaying the true vs noisy light curves)_

### 3. `hierarchical_model.py` - Bayesian Inference in PyMC

This is the core statistical engine. It builds a Hierarchical Bayesian Model using `pymc` (v5) to fit the noisy, sparse data generated in the previous step.

- **Population Priors (Hyperparameters):** We assign non-informative distributions to the overarching population means and variances.
- **Individual Parameters:** The specific parameters for our 5 supernovae are modeled as being drawn from those population distributions using a Non-Centered Parameterization (to ensure efficient sampling).
- **Sampling:** The script uses the No-U-Turn Sampler (NUTS) to explore the high-dimensional parameter space, scoring thousands of combinations of light curve fits simultaneously.

When this script finishes, it produces `shrinkage_results.png`. In this plot, you will see that despite missing almost all of its data, **Supernova 5** is accurately reconstructed. The model "borrows" statistical strength from the other four well-observed supernovae to confidently infer SN 5's plateau duration and radioactive decay rate.

To run the inference engine:

```bash
python3 hierarchical_model.py
```

---

## Installation & Requirements

Ensure you are using a Python 3 environment. You need the following core libraries installed:

```bash
pip install numpy pandas matplotlib pymc arviz pytensor
```

_Note: Compiling the PyMC (PyTensor / Aesara) computational graph during `hierarchical_model.py` may take a few moments before sampling begins. Wait for the NUTS progress bar to appear._
