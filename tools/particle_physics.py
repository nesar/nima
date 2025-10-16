"""
Particle Physics Tool for common calculations and conversions.

This module provides functions for particle physics calculations,
including relativistic kinematics, cross-sections, and decay rates.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Union, Optional

# Physical constants
SPEED_OF_LIGHT = 299792458.0  # m/s
PLANCK_CONSTANT = 6.62607015e-34  # J⋅s
REDUCED_PLANCK = PLANCK_CONSTANT / (2 * np.pi)  # J⋅s
ELECTRON_MASS = 9.1093837015e-31  # kg
ELECTRON_MASS_MEV = 0.51099895  # MeV/c²
PROTON_MASS = 1.67262192369e-27  # kg
PROTON_MASS_MEV = 938.272088  # MeV/c²
NEUTRON_MASS = 1.67492749804e-27  # kg
NEUTRON_MASS_MEV = 939.565413  # MeV/c²
ELEMENTARY_CHARGE = 1.602176634e-19  # C

# Particle data dictionary (PDG values)
PARTICLES = {
    # Format: "name": (mass_MeV, charge, lifetime_s, spin)
    "electron": (0.51099895, -1, float('inf'), 0.5),
    "positron": (0.51099895, 1, float('inf'), 0.5),
    "muon": (105.6583755, -1, 2.1969811e-6, 0.5),
    "tau": (1776.86, -1, 2.903e-13, 0.5),
    "proton": (938.272088, 1, float('inf'), 0.5),
    "neutron": (939.565413, 0, 879.4, 0.5),
    "pion0": (134.9768, 0, 8.52e-17, 0),
    "pion+": (139.57039, 1, 2.6033e-8, 0),
    "pion-": (139.57039, -1, 2.6033e-8, 0),
    "kaon0": (497.611, 0, 8.954e-11, 0),
    "kaon+": (493.677, 1, 1.2380e-8, 0),
    "kaon-": (493.677, -1, 1.2380e-8, 0),
    "W+": (80377, 1, 3.1e-25, 1),
    "W-": (80377, -1, 3.1e-25, 1),
    "Z0": (91187.6, 0, 2.65e-25, 1),
    "Higgs": (125100, 0, 1.6e-22, 0),
}

def get_particle_data(particle_name: str) -> Dict[str, Union[float, int]]:
    """
    Get particle data from the PDG database.
    
    Args:
        particle_name: Name of the particle
        
    Returns:
        Dictionary with particle properties
    """
    if particle_name not in PARTICLES:
        raise ValueError(f"Particle '{particle_name}' not found in database")
    
    mass, charge, lifetime, spin = PARTICLES[particle_name]
    
    return {
        "name": particle_name,
        "mass_MeV": mass,
        "charge": charge,
        "lifetime_s": lifetime,
        "spin": spin
    }

def relativistic_energy(mass_MeV: float, momentum_MeV: float) -> float:
    """
    Calculate relativistic energy E = sqrt((mc²)² + (pc)²)
    
    Args:
        mass_MeV: Particle mass in MeV/c²
        momentum_MeV: Particle momentum in MeV/c
        
    Returns:
        Energy in MeV
    """
    return np.sqrt((mass_MeV**2) + (momentum_MeV**2))

def lorentz_factor(velocity_frac_c: float) -> float:
    """
    Calculate Lorentz factor γ = 1/sqrt(1 - v²/c²)
    
    Args:
        velocity_frac_c: Velocity as a fraction of c (v/c)
        
    Returns:
        Lorentz factor (gamma)
    """
    if velocity_frac_c >= 1.0:
        raise ValueError("Velocity must be less than the speed of light")
    
    return 1.0 / np.sqrt(1.0 - velocity_frac_c**2)

def lorentz_boost(energy_MeV: float, momentum_MeV: float, 
                 boost_velocity_frac_c: float) -> Tuple[float, float]:
    """
    Apply Lorentz boost to a particle's energy and momentum.
    
    Args:
        energy_MeV: Particle energy in MeV
        momentum_MeV: Particle momentum in MeV/c
        boost_velocity_frac_c: Boost velocity as a fraction of c
        
    Returns:
        (boosted_energy_MeV, boosted_momentum_MeV)
    """
    gamma = lorentz_factor(boost_velocity_frac_c)
    beta = boost_velocity_frac_c
    
    # Assuming boost in direction of momentum
    boosted_energy = gamma * (energy_MeV - beta * momentum_MeV)
    boosted_momentum = gamma * (momentum_MeV - beta * energy_MeV)
    
    return (boosted_energy, boosted_momentum)

def decay_probability(lifetime_s: float, time_s: float) -> float:
    """
    Calculate decay probability for a particle after time t.
    P(t) = 1 - exp(-t/τ)
    
    Args:
        lifetime_s: Mean lifetime in seconds
        time_s: Time elapsed in seconds
        
    Returns:
        Probability of decay
    """
    if lifetime_s <= 0:
        return 1.0
    
    if np.isinf(lifetime_s):
        return 0.0
    
    return 1.0 - np.exp(-time_s / lifetime_s)

def decay_rate(lifetime_s: float) -> float:
    """
    Calculate decay rate (width) from lifetime.
    Γ = ħ/τ
    
    Args:
        lifetime_s: Mean lifetime in seconds
        
    Returns:
        Decay rate in MeV
    """
    if np.isinf(lifetime_s) or lifetime_s <= 0:
        return 0.0
    
    # Convert from J⋅s to MeV⋅s
    reduced_planck_MeV_s = REDUCED_PLANCK / ELEMENTARY_CHARGE * 1e6
    
    return reduced_planck_MeV_s / lifetime_s

def compton_wavelength(mass_MeV: float) -> float:
    """
    Calculate the Compton wavelength of a particle.
    λ = h/(mc)
    
    Args:
        mass_MeV: Particle mass in MeV/c²
        
    Returns:
        Compton wavelength in meters
    """
    # Convert mass from MeV/c² to kg
    mass_kg = mass_MeV * 1e6 * ELEMENTARY_CHARGE / (SPEED_OF_LIGHT**2)
    
    return PLANCK_CONSTANT / (mass_kg * SPEED_OF_LIGHT)

def binding_energy(isotope_mass_u: float, num_protons: int, num_neutrons: int) -> float:
    """
    Calculate nuclear binding energy from isotope mass.
    
    Args:
        isotope_mass_u: Measured isotope mass in atomic mass units
        num_protons: Number of protons (Z)
        num_neutrons: Number of neutrons (N)
        
    Returns:
        Binding energy in MeV
    """
    # Mass of constituent nucleons in u
    nucleon_mass = num_protons * (PROTON_MASS_MEV / 931.494095) + \
                   num_neutrons * (NEUTRON_MASS_MEV / 931.494095)
    
    # Mass defect in u
    mass_defect = nucleon_mass - isotope_mass_u
    
    # Convert to MeV (1 u = 931.494095 MeV/c²)
    return mass_defect * 931.494095

def plot_decay_curve(particle_name: str, time_range_s: float, num_points: int = 1000) -> plt.Figure:
    """
    Plot decay curve for a particle.
    
    Args:
        particle_name: Name of the particle
        time_range_s: Time range to plot in seconds
        num_points: Number of points to plot
        
    Returns:
        Matplotlib figure
    """
    particle = get_particle_data(particle_name)
    lifetime = particle["lifetime_s"]
    
    if np.isinf(lifetime):
        raise ValueError(f"Cannot plot decay curve for stable particle: {particle_name}")
    
    times = np.linspace(0, time_range_s, num_points)
    remaining_fraction = np.exp(-times / lifetime)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(times, remaining_fraction)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Fraction Remaining')
    ax.set_title(f'Decay Curve for {particle_name} (τ = {lifetime:.2e} s)')
    ax.grid(True)
    
    # Add half-life marker
    half_life = lifetime * np.log(2)
    if half_life < time_range_s:
        ax.axvline(x=half_life, color='r', linestyle='--')
        ax.axhline(y=0.5, color='r', linestyle='--')
        ax.text(half_life * 1.1, 0.45, f'Half-life: {half_life:.2e} s', 
                bbox=dict(facecolor='white', alpha=0.8))
    
    return fig

def cross_section_breit_wigner(energy: np.ndarray, resonance_energy: float, 
                              width: float, peak_cross_section: float) -> np.ndarray:
    """
    Calculate Breit-Wigner resonance cross section.
    
    Args:
        energy: Array of energy values (MeV)
        resonance_energy: Resonance peak energy (MeV)
        width: Resonance width (MeV)
        peak_cross_section: Peak cross section value
        
    Returns:
        Array of cross section values
    """
    return peak_cross_section * (width**2 / 4) / ((energy - resonance_energy)**2 + (width**2 / 4))

def feynman_diagram(process_type: str = "e+e-_to_Z_to_ff") -> plt.Figure:
    """
    Generate a simple Feynman diagram using Matplotlib.
    
    Args:
        process_type: Type of process to draw
        
    Returns:
        Matplotlib figure with Feynman diagram
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Turn off axis
    ax.axis('off')
    
    if process_type == "e+e-_to_Z_to_ff":
        # Electron line
        ax.arrow(0, 0, 1, 1, head_width=0.1, head_length=0.1, fc='k', ec='k')
        ax.text(-0.2, 0, r"$e^-$", fontsize=14)
        
        # Positron line
        ax.arrow(0, 3, 1, -1, head_width=0.1, head_length=0.1, fc='k', ec='k')
        ax.text(-0.2, 3, r"$e^+$", fontsize=14)
        
        # Z boson (wavy line)
        x = np.linspace(1, 3, 100)
        y = 1.5 + 0.2 * np.sin(10 * (x - 1))
        ax.plot(x, y, 'b-', lw=2)
        ax.text(2, 1.8, r"$Z^0$", fontsize=14)
        
        # Fermion
        ax.arrow(3, 1, 1, 1, head_width=0.1, head_length=0.1, fc='k', ec='k')
        ax.text(4.2, 2, r"$f$", fontsize=14)
        
        # Anti-fermion
        ax.arrow(3, 2, 1, -1, head_width=0.1, head_length=0.1, fc='k', ec='k')
        ax.text(4.2, 1, r"$\bar{f}$", fontsize=14)
        
        ax.set_title(r"$e^+e^- \to Z^0 \to f\bar{f}$", fontsize=16)
    
    elif process_type == "higgs_production":
        # Gluon lines
        ax.arrow(0, 0, 1, 0, head_width=0.1, head_length=0.1, fc='g', ec='g')
        ax.text(-0.5, 0, r"$g$", fontsize=14)
        
        ax.arrow(0, 2, 1, 0, head_width=0.1, head_length=0.1, fc='g', ec='g')
        ax.text(-0.5, 2, r"$g$", fontsize=14)
        
        # Top quark loop
        circle = plt.Circle((2, 1), 0.8, fill=False, lw=2, color='r')
        ax.add_artist(circle)
        ax.text(2, 1, r"$t$", fontsize=14)
        
        # Higgs line
        ax.arrow(2.8, 1, 1.5, 0, head_width=0.1, head_length=0.1, fc='k', ec='k')
        ax.text(4.2, 1, r"$H$", fontsize=14)
        
        ax.set_title(r"Higgs Production: $gg \to H$ via top quark loop", fontsize=16)
    
    return fig

def simulate_particle_collision(
    particle1: str, 
    particle2: str, 
    energy_GeV: float, 
    num_events: int = 1000
) -> Tuple[Dict, plt.Figure]:
    """
    Simulate a basic particle collision and return results.
    
    Args:
        particle1: First colliding particle name
        particle2: Second colliding particle name
        energy_GeV: Collision energy in GeV
        num_events: Number of collision events to simulate
        
    Returns:
        Dictionary of results and matplotlib figure
    """
    # Get particle data
    p1 = get_particle_data(particle1)
    p2 = get_particle_data(particle2)
    
    # Convert to lab frame energies in MeV
    energy_MeV = energy_GeV * 1000
    
    # Simple model for particle production cross sections
    # In a real simulation, this would be much more complex
    possible_products = []
    
    # Determine possible products based on collision type
    # This is a simplified model
    if p1["charge"] + p2["charge"] == 0:  # Neutral collision
        if energy_MeV > 91000:  # Above Z resonance
            possible_products.extend([
                ("Z0", 0.5),
                ("W+ W-", 0.3),
                ("Higgs", 0.1 if energy_MeV > 125000 else 0),
                ("quark pairs", 0.1)
            ])
    elif p1["charge"] * p2["charge"] < 0:  # Opposite charges
        possible_products.extend([
            ("gamma", 0.6),
            ("Z0", 0.3 if energy_MeV > 91000 else 0),
            ("W+ W-", 0.1 if energy_MeV > 160000 else 0)
        ])
    else:  # Same charge - mostly elastic scattering
        possible_products.extend([
            ("elastic", 0.8),
            ("deep inelastic", 0.2)
        ])
    
    # Normalize probabilities
    total_prob = sum(prob for _, prob in possible_products)
    normalized_products = [(prod, prob/total_prob) for prod, prob in possible_products]
    
    # Simulate events
    product_counts = {}
    for prod, prob in normalized_products:
        # Calculate expected number of events
        expected_count = int(num_events * prob)
        # Add some statistical fluctuation
        count = np.random.poisson(expected_count)
        product_counts[prod] = count
    
    # Create results dictionary
    results = {
        "collision_type": f"{particle1} + {particle2}",
        "center_of_mass_energy_GeV": energy_GeV,
        "num_events": num_events,
        "products": product_counts
    }
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot results
    products = list(product_counts.keys())
    counts = list(product_counts.values())
    
    # Sort by count
    sorted_indices = np.argsort(counts)[::-1]
    products = [products[i] for i in sorted_indices]
    counts = [counts[i] for i in sorted_indices]
    
    y_pos = np.arange(len(products))
    ax.barh(y_pos, counts, align='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(products)
    ax.invert_yaxis()  # Labels read top-to-bottom
    ax.set_xlabel('Number of Events')
    ax.set_title(f'Simulated {particle1} + {particle2} Collision Products at {energy_GeV} GeV')
    
    return results, fig

def plot_particle_lifetime_comparison(particles: List[str]) -> plt.Figure:
    """
    Create a bar chart comparing particle lifetimes.
    
    Args:
        particles: List of particle names to compare
        
    Returns:
        Matplotlib figure
    """
    lifetimes = []
    labels = []
    
    for particle in particles:
        try:
            data = get_particle_data(particle)
            lifetime = data["lifetime_s"]
            
            if np.isinf(lifetime):
                continue  # Skip stable particles
                
            lifetimes.append(lifetime)
            labels.append(particle)
        except ValueError:
            continue
    
    if not lifetimes:
        raise ValueError("No particles with finite lifetimes selected")
    
    # Create log scale plot
    fig, ax = plt.subplots(figsize=(12, 6))
    
    y_pos = np.arange(len(labels))
    ax.barh(y_pos, lifetimes, align='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xscale('log')
    ax.set_xlabel('Lifetime (seconds)')
    ax.set_title('Particle Lifetime Comparison')
    ax.grid(True, which="both", ls="-", alpha=0.2)
    
    # Annotate with values
    for i, lifetime in enumerate(lifetimes):
        ax.annotate(f"{lifetime:.2e} s", 
                   xy=(lifetime, i),
                   xytext=(10, 0),
                   textcoords="offset points",
                   ha='left', 
                   va='center')
    
    return fig

def calculate_reaction_energy(reactants: List[str], products: List[str]) -> float:
    """
    Calculate the energy released or absorbed in a nuclear reaction.
    
    Args:
        reactants: List of reactant particle names
        products: List of product particle names
        
    Returns:
        Energy released (positive) or absorbed (negative) in MeV
    """
    # Calculate total mass of reactants
    reactant_mass = 0
    for particle in reactants:
        data = get_particle_data(particle)
        reactant_mass += data["mass_MeV"]
    
    # Calculate total mass of products
    product_mass = 0
    for particle in products:
        data = get_particle_data(particle)
        product_mass += data["mass_MeV"]
    
    # Calculate mass difference (converted to energy via E=mc²)
    return reactant_mass - product_mass