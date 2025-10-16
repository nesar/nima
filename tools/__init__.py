"""
Physics Multi-Agent System Tools Package

This package provides a collection of tools for particle and nuclear physics
calculations, simulations, and data analysis.

Import tools directly from their modules:
- from tools import particle_physics
- from tools import gan_physics_tools

Or import specific functions:
- from tools.particle_physics import SPEED_OF_LIGHT
- from tools.gan_physics_tools import TF_AVAILABLE
"""

# Import all functions from modules to make them directly accessible
# from the tools package if needed

# Import particle_physics functions
try:
    from .particle_physics import (
        SPEED_OF_LIGHT,
        PLANCK_CONSTANT,
        REDUCED_PLANCK,
        ELECTRON_MASS,
        ELECTRON_MASS_MEV,
        PROTON_MASS,
        PROTON_MASS_MEV,
        NEUTRON_MASS,
        NEUTRON_MASS_MEV,
        ELEMENTARY_CHARGE,
        PARTICLES,
        get_particle_data,
        relativistic_energy,
        lorentz_factor,
        lorentz_boost,
        decay_probability,
        decay_rate,
        compton_wavelength,
        binding_energy,
        plot_decay_curve,
        cross_section_breit_wigner,
        feynman_diagram,
        simulate_particle_collision,
        plot_particle_lifetime_comparison,
        calculate_reaction_energy
    )
except ImportError:
    pass

# Import gan_physics_tools functions
try:
    from .gan_physics_tools import (
        TF_AVAILABLE,
        TF_ADDONS_AVAILABLE,
        DEFAULT_TRUTH_PARAMS,
        get_u,
        get_d,
        get_sigma1,
        get_sigma2,
        gen_events,
        gen_dataset,
        plot_generated_distributions,
        check_tensorflow_available,
        check_tf_addons_available,
        build_tf_gan,
        train_gan,
        generate_gan_events,
        save_gan_model,
        load_gan_model,
        plot_gan_comparison,
        plot_training_history,
        visualize_quark_distributions,
        prepare_physics_dataset,
        run_gan_experiment
    )
except ImportError:
    pass

# Explicitly define what should be importable
__all__ = [
    # particle_physics functions
    'SPEED_OF_LIGHT',
    'PLANCK_CONSTANT',
    'REDUCED_PLANCK',
    'ELECTRON_MASS',
    'ELECTRON_MASS_MEV',
    'PROTON_MASS',
    'PROTON_MASS_MEV',
    'NEUTRON_MASS',
    'NEUTRON_MASS_MEV',
    'ELEMENTARY_CHARGE',
    'PARTICLES',
    'get_particle_data',
    'relativistic_energy',
    'lorentz_factor',
    'lorentz_boost',
    'decay_probability',
    'decay_rate',
    'compton_wavelength',
    'binding_energy',
    'plot_decay_curve',
    'cross_section_breit_wigner',
    'feynman_diagram',
    'simulate_particle_collision',
    'plot_particle_lifetime_comparison',
    'calculate_reaction_energy',
    # gan_physics_tools functions
    'TF_AVAILABLE',
    'TF_ADDONS_AVAILABLE',
    'DEFAULT_TRUTH_PARAMS',
    'get_u',
    'get_d',
    'get_sigma1',
    'get_sigma2',
    'gen_events',
    'gen_dataset',
    'plot_generated_distributions',
    'check_tensorflow_available',
    'check_tf_addons_available',
    'build_tf_gan',
    'train_gan',
    'generate_gan_events',
    'save_gan_model',
    'load_gan_model',
    'plot_gan_comparison',
    'plot_training_history',
    'visualize_quark_distributions',
    'prepare_physics_dataset',
    'run_gan_experiment'
]