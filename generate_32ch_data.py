# ------------------------------------------------------------------------------
# Generate 32-channel measurement data for sample_mic_positions.npy
# ------------------------------------------------------------------------------

import numpy as np
import acoular as ac
from pathlib import Path

# =============================================================================
# Configuration
# =============================================================================

SFREQ = 51200        # Sampling frequency (Hz)
DURATION = 1         # Duration (seconds)
NUM_SAMPLES = SFREQ * DURATION
NUM_MICS = 32
RADIUS = 0.15        # meters

# Output files
MIC_POSITIONS_FILE = Path("sample_mic_positions.npy")
MEASUREMENT_FILE = Path("sample_measurement_32ch.h5")

# =============================================================================
# Load microphone positions
# =============================================================================

print("Loading microphone array geometry...")
positions = np.load(MIC_POSITIONS_FILE)
print(f"✓ Loaded {positions.shape[1]} microphone positions from '{MIC_POSITIONS_FILE}'")

# =============================================================================
# Create MicGeom using the workaround - create from file then override
# =============================================================================

# First create a simple MicGeom and set pos_total directly
mg = ac.MicGeom()
mg.pos_total = positions
print(f"✓ Created MicGeom with {mg.num_mics} mics")

# =============================================================================
# Generate Simulated Measurement Data
# =============================================================================

print("\nGenerating simulated measurement data with 3 sources...")

# Create noise sources at different positions with different levels
# Source 1: Strong source at (-0.1, -0.1, -0.3) - 0 dB reference
n1 = ac.WNoiseGenerator(
    sample_freq=SFREQ,
    num_samples=NUM_SAMPLES,
    seed=1,
    rms=1.0
)
p1 = ac.PointSource(signal=n1, mics=mg, loc=(-0.1, -0.1, -0.3))

# Source 2: Medium source at (0.15, 0, -0.3) - ~ -3 dB
n2 = ac.WNoiseGenerator(
    sample_freq=SFREQ,
    num_samples=NUM_SAMPLES,
    seed=2,
    rms=0.7
)
p2 = ac.PointSource(signal=n2, mics=mg, loc=(0.15, 0, -0.3))

# Source 3: Weak source at (0, 0.1, -0.3) - ~ -6 dB
n3 = ac.WNoiseGenerator(
    sample_freq=SFREQ,
    num_samples=NUM_SAMPLES,
    seed=3,
    rms=0.5
)
p3 = ac.PointSource(signal=n3, mics=mg, loc=(0, 0.1, -0.3))

# Mix all sources
mixed = ac.Mixer(source=p1, sources=[p2, p3])

# Write to HDF5 file
print(f"Writing to {MEASUREMENT_FILE}...")
wh5 = ac.WriteH5(source=mixed, file=MEASUREMENT_FILE)
wh5.save()

print(f"✓ Saved measurement data to '{MEASUREMENT_FILE}'")

# =============================================================================
# Verify the generated files
# =============================================================================

print("\n" + "="*60)
print("VERIFICATION")
print("="*60)

# Verify .npy file
loaded_positions = np.load(MIC_POSITIONS_FILE)
print(f"\n{MIC_POSITIONS_FILE}:")
print(f"  Shape: {loaded_positions.shape}")

# Verify .h5 file
ts = ac.TimeSamples(file=MEASUREMENT_FILE)
print(f"\n{MEASUREMENT_FILE}:")
print(f"  Sample frequency: {ts.sample_freq} Hz")
print(f"  Number of samples: {ts.num_samples}")
print(f"  Number of channels: {ts.num_channels}")

# Verify channel count matches
if loaded_positions.shape[1] == ts.num_channels:
    print(f"\n✓ Channel count matches: {ts.num_channels} microphones")
else:
    print(f"\n✗ MISMATCH: positions have {loaded_positions.shape[1]} mics, data has {ts.num_channels} channels")

print("\n" + "="*60)
print("DONE! Files ready for the Streamlit app.")
print("="*60)
print(f"\nIn the Streamlit app:")
print(f"  1. Select 'Upload Custom Data'")
print(f"  2. Upload '{MIC_POSITIONS_FILE}' as microphone positions")
print(f"  3. Upload '{MEASUREMENT_FILE}' as measurement data")
print(f"\nExpected source locations (beamforming should detect):")
print(f"  Source 1: (-0.1, -0.1) m @ 0 dB (strongest)")
print(f"  Source 2: (0.15, 0) m @ -3 dB")
print(f"  Source 3: (0, 0.1) m @ -6 dB (weakest)")
