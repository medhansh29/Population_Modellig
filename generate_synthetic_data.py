import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import pickle
from light_curve_model import sn_flux

def generate_synthetic_data(num_sn=5, seed=42):
    """
    Generates synthetic supernova data based on population level distributions.
    
    Parameters
    ----------
    num_sn : int
        Number of supernovae to simulate (default is 5 as per Phase 2 instructions).
    seed : int
        Random seed for reproducibility.
        
    Returns
    -------
    dict
        Dictionary containing the true parameters and observed data.
    """
    np.random.seed(seed)
    
    # 1. Define Population Parameters (Hyperparameters)
    # We define the mean and std dev for the normal/lognormal distributions
    # from which the individual SN parameters will be drawn.
    pop_params = {
        't1_mean': 10.0, 't1_std': 2.0,      # Rise duration
        'tp_mean': 15.0, 'tp_std': 3.0,      # Plateau rise duration
        't2_mean': 80.0, 't2_std': 15.0,     # Plateau fall duration
        'td_mean': 20.0, 'td_std': 5.0,      # Transition duration
        'Mp_mean': 1.0,  'Mp_std': 0.2,      # Peak flux
        'alpha_mean': 2.0, 'alpha_std': 0.5, # Power law index
        'beta1_mean': 0.01, 'beta1_std': 0.002,
        'beta2_mean': 0.005, 'beta2_std': 0.001,
        'beta_dN_mean': 0.05, 'beta_dN_std': 0.01,
        'beta_dC_mean': 0.01, 'beta_dC_std': 0.001
    }
    
    # 2. Generate Individual Supernovae Parameters
    sn_params_list = []
    
    for i in range(num_sn):
        # Draw from lognormal to ensure positive values, or normal where appropriate
        # For simplicity, we use normal distributions with absolute values or clipping
        params = {
            'sn_id': f'SN_{i+1}',
            't0': np.random.uniform(-5, 5), # Explosion epoch relative to some reference MJD
            't1': np.abs(np.random.normal(pop_params['t1_mean'], pop_params['t1_std'])),
            'tp': np.abs(np.random.normal(pop_params['tp_mean'], pop_params['tp_std'])),
            't2': np.abs(np.random.normal(pop_params['t2_mean'], pop_params['t2_std'])),
            'td': np.abs(np.random.normal(pop_params['td_mean'], pop_params['td_std'])),
            'Mp': np.abs(np.random.normal(pop_params['Mp_mean'], pop_params['Mp_std'])),
            'alpha': np.abs(np.random.normal(pop_params['alpha_mean'], pop_params['alpha_std'])),
            'beta1': np.abs(np.random.normal(pop_params['beta1_mean'], pop_params['beta1_std'])),
            'beta2': np.abs(np.random.normal(pop_params['beta2_mean'], pop_params['beta2_std'])),
            'beta_dN': np.abs(np.random.normal(pop_params['beta_dN_mean'], pop_params['beta_dN_std'])),
            'beta_dC': np.abs(np.random.normal(pop_params['beta_dC_mean'], pop_params['beta_dC_std']))
        }
        sn_params_list.append(params)
        
    df_params = pd.DataFrame(sn_params_list)
    
    # 3. Simulate Observations with Gaussian Noise
    observed_data = []
    
    for i, params in enumerate(sn_params_list):
        # 3a. Define observation timeline (e.g., cadence of ~3 days)
        # Add some jitter to the observation times
        obs_times = np.arange(-10, 160, 3.0) + np.random.normal(0, 0.5, size=len(np.arange(-10, 160, 3.0)))
        
        # 3b. Generate true flux
        true_flux = sn_flux(
            obs_times, 
            params['t0'], params['t1'], params['tp'], params['t2'], params['td'],
            params['Mp'], params['alpha'], params['beta1'], params['beta2'], 
            params['beta_dN'], params['beta_dC']
        )
        
        # 3c. Add random Gaussian noise
        # Assume noise is proportional to flux + some baseline noise
        noise_level = 0.05 * np.abs(true_flux) + 0.02
        noisy_flux = true_flux + np.random.normal(0, noise_level)
        flux_err = noise_level # Storing the known error for the likelihood later
        
        df_obs = pd.DataFrame({
            'time': obs_times,
            'flux': noisy_flux,
            'flux_err': flux_err,
            'true_flux': true_flux,
            'sn_id': params['sn_id']
        })
        
        # 4. Create Data-Poor Target for Supernova #5
        if i == num_sn - 1: # The last supernova
            # Suppose we only got 5 random data points due to bad weather
            drop_indices = np.random.choice(df_obs.index, size=len(df_obs) - 5, replace=False)
            df_obs.loc[drop_indices, 'flux'] = np.nan
            df_obs.loc[drop_indices, 'flux_err'] = np.nan
            # Alternatively, we could just drop them entirely:
            df_obs = df_obs.dropna().reset_index(drop=True)
            
        observed_data.append(df_obs)

    # 5. Data Output
    data_dict = {
        'population_params': pop_params,
        'true_sn_params': df_params,
        'observed_data': pd.concat(observed_data, ignore_index=True)
    }
    
    return data_dict

if __name__ == "__main__":
    # Generate the data
    synth_data = generate_synthetic_data(num_sn=5, seed=123)
    
    # Save the data
    with open('synthetic_data.pkl', 'wb') as f:
        pickle.dump(synth_data, f)
    
    print("Synthetic data generated and saved to 'synthetic_data.pkl'")
    
    # Visualize the results
    df_obs = synth_data['observed_data']
    
    fig, axes = plt.subplots(3, 2, figsize=(15, 12), sharex=True, sharey=True)
    axes = axes.flatten()
    
    for i, sn_id in enumerate(synth_data['true_sn_params']['sn_id']):
        ax = axes[i]
        
        # Get data for this SN
        sn_data = df_obs[df_obs['sn_id'] == sn_id]
        
        # Plot observations
        ax.errorbar(sn_data['time'], sn_data['flux'], yerr=sn_data['flux_err'], 
                    fmt='o', color='black', markersize=4, label='Observed Data', zorder=5)
        
        # Plot true underlying curve (for visualization only, usually we don't have this)
        # We recreate the true curve densely to show it smoothly
        params = synth_data['true_sn_params'][synth_data['true_sn_params']['sn_id'] == sn_id].iloc[0].to_dict()
        dense_times = np.linspace(-10, 160, 500)
        true_curve = sn_flux(
            dense_times, 
            params['t0'], params['t1'], params['tp'], params['t2'], params['td'],
            params['Mp'], params['alpha'], params['beta1'], params['beta2'], 
            params['beta_dN'], params['beta_dC']
        )
        
        ax.plot(dense_times, true_curve, 'b-', alpha=0.6, label='True Underlying Light Curve')
        
        ax.set_title(f"Target: {sn_id} " + ("(Data-Poor)" if i == 4 else "(Well-Sampled)"))
        if i == 4:
            ax.set_facecolor('#fff0f0') # Highlight the data-poor target
            
        ax.grid(True, alpha=0.3)
        if i == 0:
            ax.legend()
            
    axes[5].axis('off') # Hide the empty 6th subplot
    
    # Common labels
    fig.text(0.5, 0.04, 'Time since reference epoch (days)', ha='center', va='center', fontsize=12)
    fig.text(0.04, 0.5, 'Relative Flux', ha='center', va='center', rotation='vertical', fontsize=12)
    plt.suptitle("Phase 2: Synthetic Population Generation", fontsize=16)
    
    plt.tight_layout(rect=[0.05, 0.05, 1, 0.95])
    plt.savefig('synthetic_population_grid.png', dpi=300)
    print("Saved light curve plots to 'synthetic_population_grid.png'")
