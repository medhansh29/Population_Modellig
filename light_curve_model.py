import numpy as np

def sn_flux(t, t0, t1, tp, t2, td, Mp, alpha, beta1, beta2, beta_dN, beta_dC):
    """
    Simulates Type IIP supernova light curve flux over time based on Sanders et al. (2014) Eq. 1.
    
    Parameters
    ----------
    t : array-like
        Time array (e.g., in days, MJD)
    t0 : float
        Explosion epoch
    t1 : float
        Duration of the power law rise phase
    tp : float
        Duration of the exponential rise phase
    t2 : float
        Duration of the plateau declining phase
    td : float
        Duration of the transitional phase
    Mp : float
        Peak flux
    alpha : float
        Power law rise slope
    beta1 : float
        Exponential rate constant during rising phase of plateau
    beta2 : float
        Exponential decline rate constant during plateau
    beta_dN : float
        Exponential decline rate of the transition phase
    beta_dC : float
        Exponential decay constant corresponding to 56Co to 56Fe decay
        
    Returns
    -------
    flux : array
        Simulated flux values corresponding to times t
    """
    t = np.asarray(t)
    tau = t - t0
    
    # Dependent flux parameters for continuity
    M1 = Mp / np.exp(beta1 * tp)
    M2 = Mp * np.exp(-beta2 * t2)
    Md = M2 * np.exp(-beta_dN * td)
    
    # Define phase boundaries
    cond0 = tau < 0
    cond1 = (0 <= tau) & (tau < t1)
    cond2 = (t1 <= tau) & (tau < t1 + tp)
    cond3 = (t1 + tp <= tau) & (tau < t1 + tp + t2)
    cond4 = (t1 + tp + t2 <= tau) & (tau < t1 + tp + t2 + td)
    cond5 = tau >= t1 + tp + t2 + td
    
    flux = np.zeros_like(tau, dtype=float)
    
    # Phase 1: Power law rise
    safe_tau = np.where(cond1, tau, 0) # Prevent invalid operations outside condition
    flux[cond1] = M1 * (safe_tau[cond1] / t1)**alpha
    
    # Phase 2: Exponential rise
    flux[cond2] = M1 * np.exp(beta1 * (tau[cond2] - t1))
    
    # Phase 3: Plateau declining phase
    flux[cond3] = Mp * np.exp(-beta2 * (tau[cond3] - (t1 + tp)))
    
    # Phase 4: Transitional decline
    flux[cond4] = M2 * np.exp(-beta_dN * (tau[cond4] - (t1 + tp + t2)))
    
    # Phase 5: Radioactive Cobalt decay tail
    flux[cond5] = Md * np.exp(-beta_dC * (tau[cond5] - (t1 + tp + t2 + td)))
    
    return flux

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    
    # Test values characteristic of a Type IIP supernova
    t_test = np.linspace(-10, 160, 1000)
    
    params = {
        't0': 0.0,
        't1': 10.0,      # rise duration
        'tp': 15.0,      # plateau rise duration
        't2': 70.0,      # plateau fall duration
        'td': 20.0,      # transition duration
        'Mp': 1.0,       # peak flux
        'alpha': 2.0,    # power law index
        'beta1': 0.01,   # plateau rise rate
        'beta2': 0.005,  # plateau fall rate
        'beta_dN': 0.05, # transition drop rate
        'beta_dC': 0.01  # Co radioactive decay tail rate
    }
    
    flux = sn_flux(t_test, **params)
    
    plt.figure(figsize=(10, 6))
    plt.plot(t_test, flux, label='Synthetic Light Curve', color='blue', lw=2)
    
    # Mark the phase boundaries
    b1 = params['t0'] + params['t1']
    b2 = b1 + params['tp']
    b3 = b2 + params['t2']
    b4 = b3 + params['td']
    
    plt.axvline(b1, color='gray', linestyle='--', alpha=0.5, label='t1 (End of Power Law Rise)')
    plt.axvline(b2, color='orange', linestyle='--', alpha=0.5, label='tp (Peak Flux)')
    plt.axvline(b3, color='green', linestyle='--', alpha=0.5, label='t2 (End of Plateau)')
    plt.axvline(b4, color='red', linestyle='--', alpha=0.5, label='td (Start of Co Tail)')
    
    plt.xlabel('Time since Explosion (days)')
    plt.ylabel('Relative Flux')
    plt.title('Phase 1: Deterministic 5-Component Type IIP Light Curve Model')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sample_lightcurve.png', dpi=300)
    print("Saved light curve plot to sample_lightcurve.png")
