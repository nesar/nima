"""
Physics GAN Tools

This module provides functions for simulating particle physics events using 
Generative Adversarial Networks (GANs). The tools support data generation,
GAN training, and simulating physics events with parameterized models.

Functions:
- Data preparation and generation for particle physics simulations
- GAN model training and evaluation
- Visualization of particle distributions and cross-sections
- Helper functions for quark distribution analysis

Dependencies: numpy, matplotlib, scipy, tensorflow (optional)
"""

import numpy as np
import matplotlib.pyplot as plt
import warnings
from typing import Dict, List, Tuple, Union, Optional, Callable
from scipy.integrate import quad
from scipy import interpolate
import os
import io
import base64
import time

# Configure plotting defaults
warnings.filterwarnings("ignore")
plt.rcParams['axes.titlesize'] = 18
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 18
plt.rcParams['axes.labelweight'] = 'regular'
plt.rcParams['xtick.labelsize'] = 16
plt.rcParams['ytick.labelsize'] = 16
plt.rcParams['font.family'] = [u'serif']
plt.rcParams['font.size'] = 14
plt.rcParams['figure.figsize'] = 14, 10

# Global flag for TensorFlow availability
TF_AVAILABLE = False
TF_ADDONS_AVAILABLE = False

# Try importing TensorFlow
try:
    import tensorflow as tf
    # Only set TF_AVAILABLE to True if we can successfully import
    TF_AVAILABLE = True
    
    try:
        import tensorflow_addons as tfa
        TF_ADDONS_AVAILABLE = True
    except ImportError:
        print("TensorFlow Addons not available. Some GAN functions may be limited.")
        
except ImportError:
    # Silently handle the case where TensorFlow is not available
    pass

# Default parameters for quark distributions
DEFAULT_TRUTH_PARAMS = [-0.4, 2.4, 0.5, -0.06, 0.4, 0.48]

###########################################
# Data Generation and Processing Functions
###########################################

def get_u(x: np.ndarray, a: float, b: float, p: float) -> np.ndarray:
    """
    Calculate u-quark distribution function.
    
    Args:
        x: Momentum fraction
        a: First shape parameter
        b: Second shape parameter
        p: Normalization parameter
        
    Returns:
        u-quark distribution values
    """
    return p * x ** a * (1 - x) ** b

def get_d(x: np.ndarray, a: float, b: float, q: float) -> np.ndarray:
    """
    Calculate d-quark distribution function.
    
    Args:
        x: Momentum fraction
        a: First shape parameter
        b: Second shape parameter
        q: Normalization parameter
        
    Returns:
        d-quark distribution values
    """
    return q * x ** a * (1 - x) ** b

def get_sigma1(x: np.ndarray, p: List[float]) -> np.ndarray:
    """
    Calculate first cross-section (4u + d).
    
    Args:
        x: Momentum fraction
        p: Parameters list [u_a, u_b, u_p, d_a, d_b, d_q]
        
    Returns:
        Cross-section values
    """
    u = get_u(x, p[0], p[1], p[2])
    d = get_d(x, p[3], p[4], p[5])
    return 4 * u + d

def get_sigma2(x: np.ndarray, p: List[float]) -> np.ndarray:
    """
    Calculate second cross-section (4d + u).
    
    Args:
        x: Momentum fraction
        p: Parameters list [u_a, u_b, u_p, d_a, d_b, d_q]
        
    Returns:
        Cross-section values
    """
    u = get_u(x, p[0], p[1], p[2])
    d = get_d(x, p[3], p[4], p[5])
    return 4 * d + u

def gen_events(sigma: Callable, nevents: int) -> Tuple[np.ndarray, float, Callable]:
    """
    Generate events based on a provided cross-section function.
    
    Args:
        sigma: Cross-section function
        nevents: Number of events to generate
        
    Returns:
        Tuple containing:
        - Generated events
        - Normalization factor
        - Probability density function
    """
    xmin, xmax =.1, 1
    norm = quad(sigma, xmin, xmax)[0]
    pdf = lambda x: sigma(x) / norm
    get_cdf = lambda x: quad(pdf, x, xmax)[0]

    x = np.linspace(xmin, xmax)
    invcdf = interpolate.interp1d([get_cdf(_) for _ in x], x, bounds_error=False, fill_value=0)

    u = np.random.uniform(0, 1, nevents)
    events = invcdf(u)
    return events, norm, pdf

def gen_dataset(size: int, events_per_input: int, 
                truth: List[float] = None,
                seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate a dataset of events based on truth parameters.
    
    Args:
        size: Number of datasets to generate
        events_per_input: Number of events per dataset
        truth: Truth parameters [u_a, u_b, u_p, d_a, d_b, d_q] (default: DEFAULT_TRUTH_PARAMS)
        seed: Random seed for reproducibility
        
    Returns:
        Tuple containing:
        - Truth parameters array
        - Generated events array
    """
    if truth is None:
        truth = DEFAULT_TRUTH_PARAMS
    
    # Create random number generator with seed if provided
    if seed is not None:
        rnd = np.random.RandomState(seed)
    else:
        rnd = np.random
    
    truth_pars = []
    events = []
    for i in range(size):
        # Use provided truth parameters
        truth_par = truth
        
        # Generate events for both cross-sections
        sigma1_events = gen_events(lambda _: get_sigma1(_, truth_par), nevents=events_per_input)[0]
        sigma2_events = gen_events(lambda _: get_sigma2(_, truth_par), nevents=events_per_input)[0]
        
        # Combine events
        events_both = np.concatenate([np.expand_dims(sigma1_events, 1), np.expand_dims(sigma2_events, 1)], axis=1)
        events.append(events_both)
        truth_pars.append(truth_par)

    truth_pars = np.asarray(truth_pars)
    events = np.asarray(events)
    return truth_pars, events

def plot_generated_distributions(events: np.ndarray, 
                                title: str = "Particle Event Distributions",
                                bins: int = 50) -> plt.Figure:
    """
    Plot the distributions of sigma1 and sigma2 events.
    
    Args:
        events: Event data from gen_dataset
        title: Plot title
        bins: Number of histogram bins
        
    Returns:
        Matplotlib figure object
    """
    fig = plt.figure(figsize=(12, 6))
    plt.hist(events[0][:, 0], bins=bins, alpha=0.5, label="sigma1")
    plt.hist(events[0][:, 1], bins=bins, alpha=0.5, label="sigma2")
    plt.legend()
    plt.title(title)
    plt.xlabel("Momentum Fraction (x)")
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    
    return fig

###########################################
# GAN Implementation
###########################################

def check_tensorflow_available():
    """Check if TensorFlow is available and raise an informative error if not."""
    if not TF_AVAILABLE:
        raise ImportError(
            "TensorFlow is required for GAN functionality. "
            "Please install TensorFlow with: pip install tensorflow"
        )
    return True

def check_tf_addons_available():
    """Check if TensorFlow Addons is available and raise an informative error if not."""
    if not TF_ADDONS_AVAILABLE:
        raise ImportError(
            "TensorFlow Addons is required for this GAN functionality. "
            "Please install TensorFlow Addons with: pip install tensorflow-addons"
        )
    return True

def build_tf_gan(train_events: np.ndarray, 
                 noise_dim: int = 100,
                 batch_size: int = 1000,
                 learning_rate: float = 1e-5,
                 truth: List[float] = None) -> Dict:
    """
    Build TensorFlow GAN model components for physics simulation.
    
    Args:
        train_events: Training data from gen_dataset
        noise_dim: Dimension of noise input
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        truth: Truth parameters (optional)
    
    Returns:
        Dictionary containing model components
    """
    check_tensorflow_available()
    check_tf_addons_available()
    
    # Default truth parameters if not provided
    if truth is None:
        truth = DEFAULT_TRUTH_PARAMS
    
    events_shape = 2  # Two distributions: sigma1 and sigma2
    params_shape = 6  # Six parameters for the physics model
    
    # Build discriminator
    def build_discriminator():
        model = Sequential()
        model.add(Dense(128, input_shape=(events_shape,)))  
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dropout(0.1))
        model.add(Dense(64))
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dropout(0.1))
        model.add(Dense(32))
        model.add(LeakyReLU(alpha=0.2))
        model.add(Dropout(0.1))
        model.add(Dense(1))

        events = Input(shape=(events_shape,))
        validity = model(events)

        return Model(events, validity)
    
    # Physics parameters to events conversion function
    def params_to_events(param):
        a = (tf.gather(param, tf.constant([0]))-1.)/2.
        b = tf.gather(param, tf.constant([1]))*3.
        p = tf.gather(param, tf.constant([2]))
        c = (tf.gather(param, tf.constant([3]))-1.)/2.
        d = tf.gather(param, tf.constant([4]))*3
        q = tf.gather(param, tf.constant([5]))
        param = tf.concat([a, b, p, c, d, q], axis=0)
        
        xmin, xmax = 0.1, 1
        dx = 0.01
        x_full_range = tf.range(xmin, xmax, dx)
        x = tf.linspace(0.1, 1, 35)
        nevents = 1
    
        def get_ud(x, p):
            u = p[2]*tf.math.pow(x, p[0]) * tf.math.pow((1-x), p[1])
            d = p[5]*tf.math.pow(x, p[3]) * tf.math.pow((1-x), p[4])
            return u, d
        
        def integral_approx(y, dx):
            return tf.reduce_sum(y[:-1]) * dx
        
        def inverse_cdf(cdf_allx1):
            u = tf.random.uniform(shape=(1*nevents,), minval=0.0, maxval=1.0)

            cdf_sort_indx1 = tf.argsort(cdf_allx1)
            cdf_sort1 = tf.gather(cdf_allx1, cdf_sort_indx1)
            x_sort1 = tf.gather(x, cdf_sort_indx1)
            
            cdf_sort1 = tf.expand_dims(cdf_sort1, 0)
            cdf_sort1 = tf.expand_dims(cdf_sort1, 2)
            x_sort1 = tf.expand_dims(x_sort1, 0)
            x_sort1 = tf.expand_dims(x_sort1, 2)
            u = tf.expand_dims(u, 0)
            u = tf.expand_dims(u, 2)
            events_out1 = tfa.image.interpolate_spline(cdf_sort1, x_sort1, u, order=1)
            events_out1 = tf.squeeze(events_out1)
            events_out1 = tf.reshape(events_out1, (nevents,))
            return events_out1
        
        def gen_events_sigmas(true_params):
            u_full, d_full = get_ud(x_full_range, true_params)
            sigma1 = 4*u_full+d_full
            sigma2 = 4*d_full+u_full

            norm1 = integral_approx(sigma1, dx)
            norm2 = integral_approx(sigma2, dx)

            u, d = get_ud(x, true_params)

            pdf1 = ((4*u)+d)/norm1
            pdf2 = ((4*d)+u)/norm2

            cdf_allx1 = (tf.math.cumsum(pdf1[::-1]*dx)/tf.math.reduce_sum(pdf1*dx))[::-1]
            cdf_allx2 = (tf.math.cumsum(pdf2[::-1]*dx)/tf.math.reduce_sum(pdf2*dx))[::-1]
            
            events1 = inverse_cdf(cdf_allx1)
            events2 = inverse_cdf(cdf_allx2)

            events = tf.concat([tf.expand_dims(events1, 0), tf.expand_dims(events2, 0)], 0)
            return events

        events = (gen_events_sigmas(param) - 0.1)/0.9
        return events
    
    # Vectorized wrapper for params_to_events
    def wrapper_generator(params):
        return tf.vectorized_map(params_to_events, params)
    
    # Build generator
    def build_generator():
        inputs = Input(shape=(noise_dim,))
        
        # Hidden layers
        hidden = Dense(128)(inputs)
        hidden = LeakyReLU(alpha=0.2)(hidden)
        hidden = BatchNormalization()(hidden)
        
        hidden = Dense(128)(hidden)
        hidden = LeakyReLU(alpha=0.2)(hidden)
        hidden = BatchNormalization()(hidden)
        
        hidden = Dense(128)(hidden)
        hidden = LeakyReLU(alpha=0.2)(hidden)
        hidden = BatchNormalization()(hidden)
        
        hidden = Dense(128)(hidden)
        hidden = LeakyReLU(alpha=0.2)(hidden)
        hidden = BatchNormalization()(hidden)
        
        # Output layer
        output = Dense(params_shape, activation="sigmoid")(hidden)
        output = Lambda(wrapper_generator)(output)
        
        return Model(inputs=inputs, outputs=output)
    
    # Build the models
    discriminator = build_discriminator()
    generator = build_generator()
    
    # Compile discriminator
    discriminator.compile(
        loss='mse',
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        metrics=['accuracy']
    )
    
    # Create combined model
    discriminator.trainable = False
    z = Input(shape=(noise_dim,))
    generated_events = generator(z)
    validity = discriminator(generated_events)
    combined = Model(z, validity)
    combined.compile(loss='mse', optimizer=tf.keras.optimizers.Adam(5e-5))
    
    # Return dictionary with all components
    return {
        'discriminator': discriminator,
        'generator': generator,
        'combined': combined,
        'noise_dim': noise_dim,
        'batch_size': batch_size,
        'wrapper_generator': wrapper_generator,
        'params_to_events': params_to_events
    }

def train_gan(gan_components: Dict, 
              train_events: np.ndarray,
              epochs: int, 
              sample_interval: int = 50,
              save_dir: str = "./models",
              verbose: bool = True) -> Dict:
    """
    Train a GAN model for physics simulation.
    
    Args:
        gan_components: GAN components dictionary from build_tf_gan
        train_events: Training data from gen_dataset
        epochs: Number of epochs to train
        sample_interval: Interval for sampling and plotting
        save_dir: Directory to save models
        verbose: Whether to print progress
        
    Returns:
        Dictionary with training history
    """
    check_tensorflow_available()
    
    # Extract components
    discriminator = gan_components['discriminator']
    generator = gan_components['generator']
    combined = gan_components['combined']
    noise_dim = gan_components['noise_dim']
    batch_size = gan_components['batch_size']
    
    # Create save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Prepare labels
    fake = np.zeros((batch_size, 1)) 
    valid = np.ones((batch_size, 1))
    
    # Initialize history
    history = {
        'd_loss': [],
        'd_acc': [],
        'g_loss': []
    }
    
    # Metrics storage
    all_d_loss = []
    all_d_acc = []
    all_g_loss = []
    
    # Training loop
    for epoch in range(epochs):
        # Select random batch of real events
        indices = np.random.randint(0, train_events.shape[1], batch_size)
        evnts = train_events[0][indices]

        # Generate random noise for fake events
        noise = tf.random.normal((batch_size, noise_dim), 0, 1.0)
        
        # Generate fake events
        gen_events = generator.predict(noise)
        
        # Train the discriminator
        d_loss_real = discriminator.train_on_batch(evnts, valid)
        d_loss_fake = discriminator.train_on_batch(gen_events, fake)
        d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

        # Train the generator (to have the discriminator label samples as valid)
        g_loss = combined.train_on_batch(noise, valid)
        
        # Store history
        all_d_loss.append(d_loss[0])
        all_d_acc.append(d_loss[1])
        all_g_loss.append(g_loss)
        
        # Print progress
        if verbose and (epoch % 100 == 0 or epoch == epochs - 1):
            print(f"Epoch {epoch}/{epochs} [D loss: {d_loss[0]:.4f}, acc: {100*d_loss[1]:.1f}%] [G loss: {g_loss:.4f}]")
        
        # Sample and save models at specified intervals
        if epoch % sample_interval == 0 or epoch == epochs - 1:
            if save_dir:
                generator.save(os.path.join(save_dir, "generator.h5"))
                discriminator.save(os.path.join(save_dir, "discriminator.h5"))
    
    # Update history
    history['d_loss'] = all_d_loss
    history['d_acc'] = all_d_acc
    history['g_loss'] = all_g_loss
    
    return history

def generate_gan_events(generator, noise_dim: int, num_events: int = 1000) -> np.ndarray:
    """
    Generate events using a trained GAN generator.
    
    Args:
        generator: Trained generator model
        noise_dim: Noise dimension used in the model
        num_events: Number of events to generate
        
    Returns:
        NumPy array of generated events
    """
    check_tensorflow_available()
    
    # Generate random noise
    noise = tf.random.normal((num_events, noise_dim), 0, 1.0)
    
    # Generate events
    events = generator.predict(noise)
    
    return events

def save_gan_model(model_components: Dict, save_dir: str = "./models"):
    """
    Save GAN model components to disk.
    
    Args:
        model_components: GAN components dictionary
        save_dir: Directory to save models
    """
    check_tensorflow_available()
    
    # Create directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Save models
    model_components['generator'].save(os.path.join(save_dir, "generator.h5"))
    model_components['discriminator'].save(os.path.join(save_dir, "discriminator.h5"))
    
    print(f"Models saved to {save_dir}")

def load_gan_model(model_dir: str, custom_objects: Dict = None) -> Dict:
    """
    Load GAN model components from disk.
    
    Args:
        model_dir: Directory containing saved models
        custom_objects: Custom objects dictionary for model loading
        
    Returns:
        Dictionary with loaded model components
    """
    check_tensorflow_available()
    
    # Check if model files exist
    gen_path = os.path.join(model_dir, "generator.h5")
    disc_path = os.path.join(model_dir, "discriminator.h5")
    
    if not os.path.exists(gen_path) or not os.path.exists(disc_path):
        raise FileNotFoundError(f"Model files not found in {model_dir}")
    
    # Load models
    generator = tf.keras.models.load_model(gen_path, custom_objects=custom_objects)
    discriminator = tf.keras.models.load_model(disc_path, custom_objects=custom_objects)
    
    return {
        'generator': generator,
        'discriminator': discriminator
    }

###########################################
# Visualization Functions
###########################################

def plot_gan_comparison(gan_events: np.ndarray, 
                       real_events: np.ndarray,
                       bins: int = 50,
                       title: str = "GAN vs Real Events"):
    """
    Plot comparison between GAN-generated and real events.
    
    Args:
        gan_events: Events generated by GAN
        real_events: Real events data
        bins: Number of histogram bins
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=(14, 6))
    
    # Sigma1 comparison
    plt.subplot(1, 2, 1)
    plt.hist(real_events[0][:gan_events.shape[0], 0], bins=bins, alpha=0.5, 
             label="Real σ1", color='blue')
    plt.hist(gan_events[:, 0], bins=bins, alpha=0.5, 
             label="GAN σ1", color='red')
    plt.legend(fontsize=12)
    plt.title("Sigma 1 Comparison")
    plt.xlabel("Momentum Fraction (x)")
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    
    # Sigma2 comparison
    plt.subplot(1, 2, 2)
    plt.hist(real_events[0][:gan_events.shape[0], 1], bins=bins, alpha=0.5, 
             label="Real σ2", color='blue')
    plt.hist(gan_events[:, 1], bins=bins, alpha=0.5, 
             label="GAN σ2", color='red')
    plt.legend(fontsize=12)
    plt.title("Sigma 2 Comparison")
    plt.xlabel("Momentum Fraction (x)")
    plt.ylabel("Count")
    plt.grid(alpha=0.3)
    
    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    
    return fig

def plot_training_history(history: Dict):
    """
    Plot GAN training history.
    
    Args:
        history: Training history dictionary
        
    Returns:
        Matplotlib figure
    """
    fig = plt.figure(figsize=(14, 6))
    
    # Plot losses
    plt.subplot(1, 2, 1)
    plt.plot(history['d_loss'], label='Discriminator Loss')
    plt.plot(history['g_loss'], label='Generator Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Plot discriminator accuracy
    plt.subplot(1, 2, 2)
    plt.plot(history['d_acc'], label='Discriminator Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Discriminator Accuracy')
    plt.grid(alpha=0.3)
    
    plt.tight_layout()
    return fig

def visualize_quark_distributions(params: List[float] = None, 
                                  x_range: np.ndarray = None):
    """
    Visualize u and d quark distributions for given parameters.
    
    Args:
        params: Physics parameters [u_a, u_b, u_p, d_a, d_b, d_q]
        x_range: Range of x values
        
    Returns:
        Matplotlib figure
    """
    if params is None:
        params = DEFAULT_TRUTH_PARAMS
    
    if x_range is None:
        x_range = np.linspace(0.1, 1, 1000)
    
    # Calculate distributions
    u = get_u(x_range, params[0], params[1], params[2])
    d = get_d(x_range, params[3], params[4], params[5])
    sigma1 = 4 * u + d
    sigma2 = 4 * d + u
    
    # Create figure
    fig = plt.figure(figsize=(16, 12))
    
    # Plot quark distributions
    plt.subplot(2, 2, 1)
    plt.plot(x_range, u, 'b-', linewidth=2, label='u-quark')
    plt.plot(x_range, d, 'r-', linewidth=2, label='d-quark')
    plt.title('Quark Distributions')
    plt.xlabel('Momentum Fraction (x)')
    plt.ylabel('PDF')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Plot ratio u/d
    plt.subplot(2, 2, 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = np.where(d > 0, u/d, np.nan)
    plt.plot(x_range, ratio, 'g-', linewidth=2)
    plt.title('u/d Ratio')
    plt.xlabel('Momentum Fraction (x)')
    plt.ylabel('Ratio')
    plt.grid(alpha=0.3)
    
    # Plot sigma1 and sigma2
    plt.subplot(2, 2, 3)
    plt.plot(x_range, sigma1, 'b-', linewidth=2, label='σ1 = 4u + d')
    plt.plot(x_range, sigma2, 'r-', linewidth=2, label='σ2 = 4d + u')
    plt.title('Cross Sections')
    plt.xlabel('Momentum Fraction (x)')
    plt.ylabel('Cross Section')
    plt.legend()
    plt.grid(alpha=0.3)
    
    # Plot ratio sigma1/sigma2
    plt.subplot(2, 2, 4)
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio_sigma = np.where(sigma2 > 0, sigma1/sigma2, np.nan)
    plt.plot(x_range, ratio_sigma, 'm-', linewidth=2)
    plt.title('σ1/σ2 Ratio')
    plt.xlabel('Momentum Fraction (x)')
    plt.ylabel('Ratio')
    plt.grid(alpha=0.3)
    
    plt.suptitle(f'Quark Distributions for Parameters: {params}', fontsize=16)
    plt.tight_layout()
    
    return fig

###########################################
# High-Level Interface Functions
###########################################

def prepare_physics_dataset(num_events: int = 100000,
                           truth_params: List[float] = None,
                           plot: bool = True) -> Dict:
    """
    Generate a physics dataset based on truth parameters.
    
    Args:
        num_events: Number of events to generate
        truth_params: Physics parameters (default: DEFAULT_TRUTH_PARAMS)
        plot: Whether to plot distributions
        
    Returns:
        Dictionary with dataset and optionally a figure
    """
    if truth_params is None:
        truth_params = DEFAULT_TRUTH_PARAMS
    
    # Generate dataset
    train_targets, train_events = gen_dataset(1, num_events, truth_params)
    
    result = {
        'train_targets': train_targets,
        'train_events': train_events,
        'num_events': num_events,
        'truth_params': truth_params
    }
    
    # Create visualization if requested
    if plot:
        fig = plot_generated_distributions(train_events)
        result['figure'] = fig
    
    return result

def run_gan_experiment(num_events: int = 50000,
                      truth_params: List[float] = None,
                      batch_size: int = 500,
                      epochs: int = 5000,
                      sample_interval: int = 500,
                      save_dir: str = "./gan_models",
                      verbose: bool = True) -> Dict:
    """
    Run a complete GAN experiment from data generation to trained model.
    
    Args:
        num_events: Number of events to generate
        truth_params: Physics parameters (default: DEFAULT_TRUTH_PARAMS)
        batch_size: Batch size for training
        epochs: Number of training epochs
        sample_interval: Interval for sampling and plotting
        save_dir: Directory to save models
        verbose: Whether to print progress
        
    Returns:
        Dictionary with results and artifacts
    """
    check_tensorflow_available()
    
    if truth_params is None:
        truth_params = DEFAULT_TRUTH_PARAMS
    
    # Create timestamped directory
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    full_save_dir = f"{save_dir}_{timestamp}"
    os.makedirs(full_save_dir, exist_ok=True)
    
    # Generate dataset
    if verbose:
        print("Step 1: Generating physics dataset...")
    data_result = prepare_physics_dataset(num_events, truth_params, plot=True)
    train_events = data_result['train_events']
    
    # Build and train GAN
    if verbose:
        print(f"Step 2: Building and training GAN for {epochs} epochs...")
    gan_components = build_tf_gan(train_events, batch_size=batch_size, truth=truth_params)
    
    # Train the model
    history = train_gan(
        gan_components, 
        train_events, 
        epochs, 
        sample_interval=sample_interval,
        save_dir=full_save_dir,
        verbose=verbose
    )
    
    # Generate comparison events
    if verbose:
        print("Step 3: Generating comparisons...")
    gen_events = generate_gan_events(
        gan_components['generator'],
        gan_components['noise_dim'],
        num_events=min(10000, num_events)
    )
    
    # Create comparison visualization
    comparison_fig = plot_gan_comparison(gen_events, train_events)
    history_fig = plot_training_history(history)
    
    # Return comprehensive results
    results = {
        'components': gan_components,
        'history': history,
        'training_data': data_result,
        'generated_events': gen_events,
        'comparison_fig': comparison_fig,
        'history_fig': history_fig,
        'model_dir': full_save_dir
    }
    
    if verbose:
        print(f"Experiment complete. Models saved to {full_save_dir}")
    return results