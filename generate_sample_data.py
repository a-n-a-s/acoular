# ------------------------------------------------------------------------------
# Generate Sample Data for Beamforming App
# ------------------------------------------------------------------------------
"""
Creates sample microphone positions (.npy) and measurement data (.h5) files
for testing the Streamlit beamforming application.

Generates a 32-microphone circular array and simulates 3 sound sources.
"""

import numpy as np
import acoular as ac
from pathlib import Path
import tempfile

# =============================================================================
# Configuration
# =============================================================================

SFREQ = 51200        # Sampling frequency (Hz)
DURATION = 1         # Duration (seconds)
NUM_SAMPLES = SFREQ * DURATION

# Output files
MIC_POSITIONS_FILE = Path("sample_mic_positions.npy")
MEASUREMENT_FILE = Path("sample_measurement.h5")

# =============================================================================
# Generate Custom Microphone Array Geometry
# =============================================================================

print("Generating microphone array geometry...")

# Circular array with 32 microphones
NUM_MICS = 32
RADIUS = 0.15  # meters

angles = np.linspace(0, 2 * np.pi, NUM_MICS, endpoint=False)
positions = np.zeros((3, NUM_MICS))
positions[0, :] = RADIUS * np.cos(angles)  # x coordinates
positions[1, :] = RADIUS * np.sin(angles)  # y coordinates
positions[2, :] = 0.0                       # z coordinates (all in same plane)

# Save microphone positions
np.save(MIC_POSITIONS_FILE, positions)
print(f"✓ Saved {NUM_MICS} microphone positions to '{MIC_POSITIONS_FILE}'")
print(f"  Array shape: {positions.shape}")
print(f"  X range: {positions[0].min():.3f} to {positions[0].max():.3f} m")
print(f"  Y range: {positions[1].min():.3f} to {positions[1].max():.3f} m")

# =============================================================================
# Generate Simulated Measurement Data
# =============================================================================

print("\nGenerating simulated measurement data...")

# Create MicGeom from XML template, then manually set positions
# We need to create a temporary XML file with our custom positions
xml_content = f"""<?xml version="1.0" encoding="utf-8"?>
<microphones>
{''.join([f'  <mic id="{i+1}"><x>{positions[0,i]:.6f}</x><y>{positions[1,i]:.6f}</y><z>{positions[2,i]:.6f}</z></mic>' for i in range(NUM_MICS)])}
</microphones>
"""

# Write temporary XML and load
temp_xml = Path("temp_custom_array.xml")
temp_xml.write_text(xml_content)
mg_custom = ac.MicGeom(file=temp_xml)
temp_xml.unlink()  # Remove temp file

print(f"✓ Created custom microphone geometry with {mg_custom.num_mics} mics")

# Create noise sources at different positions with different levels
# Source 1: Strong source at (-0.1, -0.1, 0.3) - 0 dB reference
n1 = ac.WNoiseGenerator(
    sample_freq=SFREQ,
    num_samples=NUM_SAMPLES,
    seed=1,
    rms=1.0
)
p1 = ac.PointSource(signal=n1, mics=mg_custom, loc=(-0.1, -0.1, -0.3))

# Source 2: Medium source at (0.15, 0, 0.3) - ~ -3 dB
n2 = ac.WNoiseGenerator(
    sample_freq=SFREQ,
    num_samples=NUM_SAMPLES,
    seed=2,
    rms=0.7
)
p2 = ac.PointSource(signal=n2, mics=mg_custom, loc=(0.15, 0, -0.3))

# Source 3: Weak source at (0, 0.1, 0.3) - ~ -6 dB
n3 = ac.WNoiseGenerator(
    sample_freq=SFREQ,
    num_samples=NUM_SAMPLES,
    seed=3,
    rms=0.5
)
p3 = ac.PointSource(signal=n3, mics=mg_custom, loc=(0, 0.1, -0.3))

# Mix all sources
mixed = ac.Mixer(source=p1, sources=[p2, p3])

# Write to HDF5 file
wh5 = ac.WriteH5(source=mixed, file=MEASUREMENT_FILE)
wh5.save()

print(f"✓ Saved measurement data to '{MEASUREMENT_FILE}'")
print(f"  Sample frequency: {SFREQ} Hz")
print(f"  Duration: {DURATION} s")
print(f"  Number of samples: {NUM_SAMPLES}")
print(f"  Number of channels: {mg_custom.num_mics}")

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
print(f"  dtype: {loaded_positions.dtype}")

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
print(f"\nUpload '{MIC_POSITIONS_FILE}' as microphone positions")
print(f"Upload '{MEASUREMENT_FILE}' as measurement data")
print("\nSource locations (relative to array center):")
print("  Source 1: (-0.1, -0.1, 0.3) m @ 0 dB (strongest)")
print("  Source 2: (0.15, 0, 0.3) m @ -3 dB")
print("  Source 3: (0, 0.1, 0.3) m @ -6 dB (weakest)")
