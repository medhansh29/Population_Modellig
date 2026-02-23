import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
import pymc as pm
import pytensor.tensor as pt
import arviz as az
import os

def sn_flux_pt(t, t0, t1, tp, t2, td, Mp, alpha, beta1, beta2, beta_dN, beta_dC):
    """
    PyTensor compatible supernova light curve flux model.
    """
    tau = t - t0
    
    # Dependent params
    M1 = Mp / pt.exp(beta1 * tp)
    M2 = Mp * pt.exp(-beta2 * t2)
    Md = M2 * pt.exp(-beta_dN * td)
    
    # Define phase conditions
    cond1 = pt.and_(pt.ge(tau, 0), pt.lt(tau, t1))
    cond2 = pt.and_(pt.ge(tau, t1), pt.lt(tau, t1 + tp))
    cond3 = pt.and_(pt.ge(tau, t1 + tp), pt.lt(tau, t1 + tp + t2))
    cond4 = pt.and_(pt.ge(tau, t1 + tp + t2), pt.lt(tau, t1 + tp + t2 + td))
    cond5 = pt.ge(tau, t1 + tp + t2 + td)
    
    # Avoid NaN gradients by masking tau
    safe_tau_1 = pt.where(cond1, tau, 1e-5)
    
    # Piecewise evaluation
    flux = pt.zeros_like(tau)
    flux = pt.switch(cond1, M1 * (safe_tau_1 / t1)**alpha, flux)
    flux = pt.switch(cond2, M1 * pt.exp(beta1 * (tau - t1)), flux)
    flux = pt.switch(cond3, Mp * pt.exp(-beta2 * (tau - (t1 + tp))), flux)
    flux = pt.switch(cond4, M2 * pt.exp(-beta_dN * (tau - (t1 + tp + t2))), flux)
    flux = pt.switch(cond5, Md * pt.exp(-beta_dC * (tau - (t1 + tp + t2 + td))), flux)
    
    return flux

def build_and_run_model(data_dict):
    """
    Builds the PyMC hierarchical model and runs NUTS sampling.
    """
    df_obs = data_dict['observed_data']
    
    # Ensure no NaNs in observations (dropped points for SN_5)
    df_obs = df_obs.dropna(subset=['flux']).reset_index(drop=True)
    
    # Create categorical codes for SNe
    sn_ids = df_obs['sn_id'].unique()
    num_sn = len(sn_ids)
    sn_mapping = {name: i for i, name in enumerate(sn_ids)}
    sn_idx = df_obs['sn_id'].map(sn_mapping).values
    
    t_obs = df_obs['time'].values
    flux_obs = df_obs['flux'].values
    flux_err = df_obs['flux_err'].values

    with pm.Model() as model:
        # --- Hyperparameters (Population level) ---
        # Prior distributions for the population means
        mu_t1 = pm.TruncatedNormal('mu_t1', mu=10, sigma=5, lower=0)
        mu_tp = pm.TruncatedNormal('mu_tp', mu=15, sigma=5, lower=0)
        mu_t2 = pm.TruncatedNormal('mu_t2', mu=80, sigma=20, lower=0)
        mu_td = pm.TruncatedNormal('mu_td', mu=20, sigma=10, lower=0)
        mu_Mp = pm.TruncatedNormal('mu_Mp', mu=1.0, sigma=0.5, lower=0)
        mu_alpha = pm.TruncatedNormal('mu_alpha', mu=2.0, sigma=1.0, lower=0)
        mu_beta1 = pm.TruncatedNormal('mu_beta1', mu=0.01, sigma=0.01, lower=0)
        mu_beta2 = pm.TruncatedNormal('mu_beta2', mu=0.005, sigma=0.005, lower=0)
        mu_beta_dN = pm.TruncatedNormal('mu_beta_dN', mu=0.05, sigma=0.02, lower=0)
        mu_beta_dC = pm.TruncatedNormal('mu_beta_dC', mu=0.01, sigma=0.005, lower=0)

        # Prior distributions for the population standard deviations (Scale)
        sigma_t1 = pm.HalfNormal('sigma_t1', sigma=5)
        sigma_tp = pm.HalfNormal('sigma_tp', sigma=5)
        sigma_t2 = pm.HalfNormal('sigma_t2', sigma=20)
        sigma_td = pm.HalfNormal('sigma_td', sigma=10)
        sigma_Mp = pm.HalfNormal('sigma_Mp', sigma=0.5)
        sigma_alpha = pm.HalfNormal('sigma_alpha', sigma=1.0)
        sigma_beta1 = pm.HalfNormal('sigma_beta1', sigma=0.01)
        sigma_beta2 = pm.HalfNormal('sigma_beta2', sigma=0.005)
        sigma_beta_dN = pm.HalfNormal('sigma_beta_dN', sigma=0.02)
        sigma_beta_dC = pm.HalfNormal('sigma_beta_dC', sigma=0.005)

        # --- Individual SN Parameters (Non-centered Reparameterization) ---
        # offset ~ Normal(0, 1), actual = mu + offset * sigma
        offset_t0 = pm.Normal('offset_t0', mu=0, sigma=1, shape=num_sn)
        t0 = pm.Deterministic('t0', 0 + offset_t0 * 5) # Broad prior for unknown explosion dates
        
        offset_t1 = pm.Normal('offset_t1', mu=0, sigma=1, shape=num_sn)
        t1 = pm.Deterministic('t1', pt.clip(mu_t1 + offset_t1 * sigma_t1, 0.1, np.inf))
        
        offset_tp = pm.Normal('offset_tp', mu=0, sigma=1, shape=num_sn)
        tp = pm.Deterministic('tp', pt.clip(mu_tp + offset_tp * sigma_tp, 0.1, np.inf))
        
        offset_t2 = pm.Normal('offset_t2', mu=0, sigma=1, shape=num_sn)
        t2 = pm.Deterministic('t2', pt.clip(mu_t2 + offset_t2 * sigma_t2, 0.1, np.inf))

        offset_td = pm.Normal('offset_td', mu=0, sigma=1, shape=num_sn)
        td = pm.Deterministic('td', pt.clip(mu_td + offset_td * sigma_td, 0.1, np.inf))

        offset_Mp = pm.Normal('offset_Mp', mu=0, sigma=1, shape=num_sn)
        Mp = pm.Deterministic('Mp', pt.clip(mu_Mp + offset_Mp * sigma_Mp, 0.01, np.inf))

        offset_alpha = pm.Normal('offset_alpha', mu=0, sigma=1, shape=num_sn)
        alpha = pm.Deterministic('alpha', pt.clip(mu_alpha + offset_alpha * sigma_alpha, 0.1, np.inf))

        offset_beta1 = pm.Normal('offset_beta1', mu=0, sigma=1, shape=num_sn)
        beta1 = pm.Deterministic('beta1', pt.clip(mu_beta1 + offset_beta1 * sigma_beta1, 1e-4, np.inf))

        offset_beta2 = pm.Normal('offset_beta2', mu=0, sigma=1, shape=num_sn)
        beta2 = pm.Deterministic('beta2', pt.clip(mu_beta2 + offset_beta2 * sigma_beta2, 1e-4, np.inf))

        offset_beta_dN = pm.Normal('offset_beta_dN', mu=0, sigma=1, shape=num_sn)
        beta_dN = pm.Deterministic('beta_dN', pt.clip(mu_beta_dN + offset_beta_dN * sigma_beta_dN, 1e-4, np.inf))

        offset_beta_dC = pm.Normal('offset_beta_dC', mu=0, sigma=1, shape=num_sn)
        beta_dC = pm.Deterministic('beta_dC', pt.clip(mu_beta_dC + offset_beta_dC * sigma_beta_dC, 1e-4, np.inf))

        # --- Likelihood ---
        # Map parameters to each observation using the SN index
        mu_exp = sn_flux_pt(
            t_obs, 
            t0[sn_idx], t1[sn_idx], tp[sn_idx], t2[sn_idx], td[sn_idx],
            Mp[sn_idx], alpha[sn_idx], beta1[sn_idx], beta2[sn_idx],
            beta_dN[sn_idx], beta_dC[sn_idx]
        )
        
        # We model the observed data as normally distributed around the predicted flux
        Y_obs = pm.Normal('Y_obs', mu=mu_exp, sigma=flux_err, observed=flux_obs)

        # --- Inference ---
        print("Starting HMC sampling with NUTS...")
        # Since this is a complex non-linear model, we use more tune steps
        trace = pm.sample(draws=1000, tune=1500, target_accept=0.9, chains=2, cores=1, random_seed=42)
        
    return model, trace, sn_ids

def plot_shrinkage(data_dict, trace, sn_ids):
    """
    Plots the posterior predictive distributions to demonstrate shrinkage.
    """
    df_obs = data_dict['observed_data']
    df_true = data_dict['true_sn_params']
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), sharex=True, sharey=True)
    axes = axes.flatten()
    
    t_eval = np.linspace(-10, 160, 200)
    
    # We will compute the expected curves for each posterior sample for each SN
    # Note: arviz posterior predictive might be cleaner, but computing it directly 
    # from the trace gives us fine control over the plotting grid.
    post_t0 = trace.posterior['t0'].values.reshape(-1, len(sn_ids))
    post_t1 = trace.posterior['t1'].values.reshape(-1, len(sn_ids))
    post_tp = trace.posterior['tp'].values.reshape(-1, len(sn_ids))
    post_t2 = trace.posterior['t2'].values.reshape(-1, len(sn_ids))
    post_td = trace.posterior['td'].values.reshape(-1, len(sn_ids))
    post_Mp = trace.posterior['Mp'].values.reshape(-1, len(sn_ids))
    post_alpha = trace.posterior['alpha'].values.reshape(-1, len(sn_ids))
    post_beta1 = trace.posterior['beta1'].values.reshape(-1, len(sn_ids))
    post_beta2 = trace.posterior['beta2'].values.reshape(-1, len(sn_ids))
    post_beta_dN = trace.posterior['beta_dN'].values.reshape(-1, len(sn_ids))
    post_beta_dC = trace.posterior['beta_dC'].values.reshape(-1, len(sn_ids))
    
    # Import the numpy version of the function for plotting
    from light_curve_model import sn_flux
    
    for i, sn_id in enumerate(sn_ids):
        ax = axes[i]
        
        # Observations
        sn_data = df_obs[df_obs['sn_id'] == sn_id]
        ax.errorbar(sn_data['time'], sn_data['flux'], yerr=sn_data['flux_err'], 
                    fmt='o', color='black', markersize=4, label='Observed Data', zorder=5)
        
        # True underlying curve
        params = df_true[df_true['sn_id'] == sn_id].iloc[0].to_dict()
        true_curve = sn_flux(
            t_eval, 
            params['t0'], params['t1'], params['tp'], params['t2'], params['td'],
            params['Mp'], params['alpha'], params['beta1'], params['beta2'], 
            params['beta_dN'], params['beta_dC']
        )
        ax.plot(t_eval, true_curve, 'b--', alpha=0.8, label='True Curve')
        
        # Posterior curves (draw 100 random samples from posterior)
        num_samples = 100
        indices = np.random.choice(post_t0.shape[0], num_samples, replace=False)
        
        all_curves = []
        for idx in indices:
            curve = sn_flux(
                t_eval,
                post_t0[idx, i], post_t1[idx, i], post_tp[idx, i], post_t2[idx, i], post_td[idx, i],
                post_Mp[idx, i], post_alpha[idx, i], post_beta1[idx, i], post_beta2[idx, i],
                post_beta_dN[idx, i], post_beta_dC[idx, i]
            )
            all_curves.append(curve)
            ax.plot(t_eval, curve, color='red', alpha=0.02)
            
        # Calculate and plot HDI (Highest Density Interval)
        # Using 94% HDI which is standard in ArviZ
        all_curves = np.array(all_curves)
        hdi = az.hdi(all_curves, hdi_prob=0.94)
        median_curve = np.median(all_curves, axis=0)
        
        ax.plot(t_eval, median_curve, 'r-', lw=2, label='Posterior Median')
        ax.fill_between(t_eval, hdi[:, 0], hdi[:, 1], color='red', alpha=0.2, label='94% HDI')
        
        ax.set_title(f"Inference: {sn_id} " + ("(Data-Poor)" if i == 4 else "(Well-Sampled)"))
        if i == 4:
            ax.set_facecolor('#fff0f0') # Highlight the data-poor target
            
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()
            
    axes[5].axis('off')
    
    fig.text(0.5, 0.04, 'Time since reference epoch (days)', ha='center', va='center', fontsize=12)
    fig.text(0.04, 0.5, 'Relative Flux', ha='center', va='center', rotation='vertical', fontsize=12)
    plt.suptitle("Phase 5: Hierarchical Bayesian Inference and Shrinkage", fontsize=16)
    
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])
    plt.savefig('shrinkage_results.png', dpi=300)
    print("Saved inference plots to 'shrinkage_results.png'")

if __name__ == "__main__":
    if not os.path.exists('synthetic_data.pkl'):
        print("Error: synthetic_data.pkl not found. Run generate_synthetic_data.py first.")
        exit(1)
        
    with open('synthetic_data.pkl', 'rb') as f:
        data_dict = pickle.load(f)
        
    model, trace, sn_ids = build_and_run_model(data_dict)
    
    # Print summary of population hyperparameters to confirm convergence
    print("\nPopulation Hyperparameters Summary (R-hat ~ 1.0 means good convergence):")
    print(az.summary(trace, var_names=['mu_t1', 'mu_tp', 'mu_t2', 'mu_td', 'mu_Mp', 'sigma_t1', 'sigma_tp', 'sigma_t2', 'sigma_td', 'sigma_Mp']))
    
    plot_shrinkage(data_dict, trace, sn_ids)
