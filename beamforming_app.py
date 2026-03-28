# ------------------------------------------------------------------------------
# Streamlit App for Acoular Beamforming Analysis
# ------------------------------------------------------------------------------
"""
Interactive Beamforming Visualization with Custom Microphone Array Support
==========================================================================

Upload your own microphone positions and measurement data, or use the demo data.
"""

import tempfile
from pathlib import Path

import acoular as ac
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Acoular Beamforming",
    page_icon="🎯",
    layout="wide",
)

st.title("🎯 Acoular Beamforming Analysis")
st.markdown("""
Interactive acoustic source localization using delay-and-sum beamforming.
Upload custom microphone positions and measurement data, or use the demo data.
""")

# Sidebar configuration
st.sidebar.header("⚙️ Configuration")

# Data source selection
data_source = st.sidebar.radio(
    "Data Source",
    ["Demo Data (three_sources.h5)", "Upload Custom Data"],
)

# Initialize session state
if "mic_positions" not in st.session_state:
    st.session_state.mic_positions = None
if "data_file" not in st.session_state:
    st.session_state.data_file = None


def load_demo_data():
    """Load demo microphone geometry and data file."""
    micgeofile = Path(ac.__file__).parent / "xml" / "array_64.xml"
    mg = ac.MicGeom(file=micgeofile)
    datafile = Path("three_sources.h5")
    if not datafile.exists():
        st.error("Demo data file 'three_sources.h5' not found. Run the demo first:")
        st.code("import acoular\nacoular.demo.run()")
        return None, None
    return mg, datafile


def load_custom_data(mic_file, data_file):
    """Load custom microphone positions and data file."""
    try:
        # Load microphone positions
        if mic_file.name.endswith(".npy"):
            positions = np.load(mic_file)
        elif mic_file.name.endswith(".csv"):
            positions = np.loadtxt(mic_file, delimiter=",", ndmin=2).T
        elif mic_file.name.endswith(".txt"):
            positions = np.loadtxt(mic_file, ndmin=2).T
        else:
            st.error("Unsupported microphone file format. Use .npy, .csv, or .txt")
            return None, None

        # Ensure shape is (3, N)
        if positions.shape[0] != 3:
            if positions.shape[1] == 3:
                positions = positions.T
            else:
                st.error(f"Invalid positions shape. Expected (3, N), got {positions.shape}")
                return None, None

        mg = ac.MicGeom(pos_total=positions)
        st.session_state.mic_positions = positions
        return mg, data_file

    except Exception as e:
        st.error(f"Error loading custom data: {e}")
        return None, None


def visualize_array(mg, title="Microphone Array Geometry"):
    """Create 2D and 3D visualization of microphone array."""
    fig_2d, ax_2d = plt.subplots(figsize=(5, 5))
    ax_2d.scatter(mg.pos[0], mg.pos[1], c="blue", s=50, alpha=0.7)
    ax_2d.set_xlabel("X (m)")
    ax_2d.set_ylabel("Y (m)")
    ax_2d.set_title(f"{title}\n(Top View)")
    ax_2d.grid(True, alpha=0.3)
    ax_2d.set_aspect("equal")

    fig_3d, ax_3d = plt.subplots(figsize=(5, 4), subplot_kw={"projection": "3d"})
    ax_3d.scatter(mg.pos[0], mg.pos[1], mg.pos[2], c="blue", s=30, alpha=0.7)
    ax_3d.set_xlabel("X (m)")
    ax_3d.set_ylabel("Y (m)")
    ax_3d.set_zlabel("Z (m)")
    ax_3d.set_title("3D View")

    return fig_2d, fig_3d


def run_beamforming(ts, mg, rg, freq, bandwidth):
    """Run beamforming analysis."""
    with st.spinner("Processing... This may take a moment."):
        ps = ac.PowerSpectra(source=ts, block_size=128, window="Hanning")
        steer = ac.SteeringVector(grid=rg, mics=mg)
        bb = ac.BeamformerBase(freq_data=ps, steer=steer)
        pm = bb.synthetic(freq, bandwidth)
        Lm = ac.L_p(pm)
        return Lm, ps


# Initialize variables at module level
mg = None
datafile = None

# Main content
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📊 Microphone Array")

    if data_source == "Demo Data (three_sources.h5)":
        mg, datafile = load_demo_data()
        if mg is not None:
            st.success(f"Loaded demo data: {mg.num_mics} microphones")
            fig_2d, fig_3d = visualize_array(mg, "Demo Array (64 mics)")
            st.pyplot(fig_2d)
            with st.expander("3D View"):
                st.pyplot(fig_3d)

    else:
        # Custom data upload
        mic_file = st.file_uploader(
            "Microphone Positions (.npy, .csv, .txt)",
            type=["npy", "csv", "txt"],
            help="Upload file with microphone positions (3 x N array, in meters)",
        )

        data_file = st.file_uploader(
            "Measurement Data (.h5)",
            type=["h5"],
            help="Upload HDF5 file with microphone time series data",
        )

        if mic_file and data_file:
            mg, datafile = load_custom_data(mic_file, data_file)
            if mg is not None:
                st.success(f"Loaded custom array: {mg.num_mics} microphones")
                fig_2d, fig_3d = visualize_array(mg, "Custom Array")
                st.pyplot(fig_2d)
                with st.expander("3D View"):
                    st.pyplot(fig_3d)

                # Show position info
                st.write("**Array Statistics:**")
                st.write(f"- X range: {mg.pos[0].min():.3f} to {mg.pos[0].max():.3f} m")
                st.write(f"- Y range: {mg.pos[1].min():.3f} to {mg.pos[1].max():.3f} m")
                st.write(f"- Z range: {mg.pos[2].min():.3f} to {mg.pos[2].max():.3f} m")
        else:
            st.info("Upload both microphone positions and data file to continue")

with col2:
    st.subheader("🔍 Beamforming Analysis")

    if mg is not None and datafile is not None:
        # Analysis parameters
        st.write("**Analysis Parameters:**")

        col_freq, col_grid = st.columns(2)

        with col_freq:
            freq = st.slider(
                "Center Frequency (Hz)",
                min_value=1000,
                max_value=20000,
                value=8000,
                step=500,
            )
            bandwidth = st.selectbox(
                "Bandwidth",
                [1, 3, 6],
                format_func=lambda x: f"{x}-octave" if x > 1 else "Narrowband",
                index=1,
            )

        with col_grid:
            x_min = st.number_input("X Min (m)", value=-0.2, step=0.05)
            x_max = st.number_input("X Max (m)", value=0.2, step=0.05)
            y_min = st.number_input("Y Min (m)", value=-0.2, step=0.05)
            y_max = st.number_input("Y Max (m)", value=0.2, step=0.05)
            z_pos = st.number_input("Z Position (m)", value=-0.3, step=0.1)
            increment = st.number_input("Grid Increment (m)", value=0.01, step=0.005)

        # Create grid
        rg = ac.RectGrid(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            z=z_pos,
            increment=increment,
        )
        st.write(f"Grid size: {rg.size} points")

        # Run analysis button
        if st.button("🚀 Run Beamforming", type="primary"):
            try:
                # Load time samples - save uploaded file to temp location first
                import tempfile
                if hasattr(datafile, 'read'):  # UploadedFile
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.h5') as tmp:
                        tmp.write(datafile.read())
                        tmp_path = tmp.name
                    ts = ac.TimeSamples(file=tmp_path)
                else:  # Path to existing file (demo data)
                    ts = ac.TimeSamples(file=str(datafile))
                st.write(f"Sample frequency: {ts.sample_freq} Hz")
                st.write(f"Number of samples: {ts.num_samples}")

                # Run beamforming
                Lm, ps = run_beamforming(ts, mg, rg, freq, bandwidth)

                # Display results
                st.subheader("📈 Results")

                # Plot beamforming map
                fig, ax = plt.subplots(figsize=(8, 6))
                im = ax.imshow(
                    Lm.T,
                    origin="lower",
                    vmin=Lm.max() - 10,
                    extent=rg.extent,
                    interpolation="bicubic",
                    cmap="jet",
                )
                ax.set_xlabel("X (m)")
                ax.set_ylabel("Y (m)")
                ax.set_title(f"Beamforming Map @ {freq} Hz ({bandwidth}-octave band)")
                cbar = plt.colorbar(im, ax=ax, label="Sound Pressure Level (dB)")
                st.pyplot(fig)

                # Show statistics
                col_max, col_min = st.columns(2)
                with col_max:
                    st.metric("Max SPL", f"{Lm.max():.2f} dB")
                with col_min:
                    st.metric("Min SPL (shown)", f"{Lm.max() - 10:.2f} dB")

                # Find peaks
                if st.checkbox("Show Source Peaks"):
                    from scipy.ndimage import maximum_filter

                    # Find local maxima
                    neighborhood_size = 5
                    data_max = maximum_filter(Lm, neighborhood_size)
                    peaks = Lm == data_max

                    peak_positions = np.argwhere(peaks)
                    peak_values = Lm[peaks]

                    # Sort by value (descending)
                    sorted_indices = np.argsort(peak_values)[::-1]

                    if len(peak_values) > 0:
                        st.write("**Top 5 Source Locations:**")
                        peak_data = []
                        for i in sorted_indices[:5]:
                            grid_idx = peak_positions[i]
                            x = rg.x[grid_idx[1]]
                            y = rg.y[grid_idx[0]]
                            level = peak_values[i]
                            peak_data.append(
                                {"X (m)": f"{x:.3f}", "Y (m)": f"{y:.3f}", "Level (dB)": f"{level:.2f}"}
                            )
                        st.table(peak_data)

            except Exception as e:
                st.error(f"Error during analysis: {e}")
                st.exception(e)

    else:
        st.info("⬅️ Load data from the left panel to start analysis")

# Footer
st.markdown("---")
st.markdown(
    """
    **About:** Built with [Acoular](https://www.acoular.org/) for acoustic beamforming analysis.
    
    **Data Format:** 
    - Microphone positions: (3, N) array in meters (relative to array center)
    - Measurement data: HDF5 file with time series for each microphone channel
    """
)
