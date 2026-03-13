import numpy as np
from scipy.integrate import solve_ivp
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math

# ====================
# 1. KONFIGURASI & SETUP
# ====================

@dataclass
class TankConfig:
    """Konfigurasi parameter sistem pam air (Water Tank)"""
    # Parameter Geometri Tank
    tank_radius: float = 1.0          # meter
    tank_height_max: float = 3.0      # meter
    
    # Parameter Aliran
    inlet_flow_rate: float = 0.01     # m³/s (Debit inlet)
    outlet_diameter: float = 0.05     # meter (Diameter pipa outlet)
    
    # Parameter Fisika
    discharge_coeff: float = 0.6      # Koefisien debit (Cd)
    gravity: float = 9.81             # m/s²
    
    # Parameter Simulasi
    simulation_time: float = 60.0     # menit
    time_step: float = 1.0            # detik
    initial_height: float = 0.0       # meter
    
    # Mode Operasi
    operation_mode: str = "Simultan"  # "Isi", "Kosong", "Simultan"
    
    # Atribut yang dihitung
    tank_area: float = field(init=False, default=None)
    outlet_area: float = field(init=False, default=None)
    tank_volume_max: float = field(init=False, default=None)
    
    def __post_init__(self):
        """Validasi konfigurasi dan hitung atribut turunan"""
        self.tank_area = math.pi * (self.tank_radius ** 2)
        self.outlet_area = math.pi * ((self.outlet_diameter / 2) ** 2)
        self.tank_volume_max = self.tank_area * self.tank_height_max
        
        if self.inlet_flow_rate < 0:
            st.warning("Peringatan: Debit inlet tidak boleh negatif")
        if self.tank_radius <= 0 or self.tank_height_max <= 0:
            st.error("Error: Dimensi tank harus positif")

    def copy(self):
        """Buat salinan konfigurasi"""
        params = {k: v for k, v in self.__dict__.items() 
                  if k not in ['tank_area', 'outlet_area', 'tank_volume_max']}
        new_config = TankConfig(**params)
        return new_config
    
    def update_parameter(self, parameter_name: str, value: float):
        """Update satu parameter dan hitung ulang atribut turunan"""
        if parameter_name in self.__annotations__:
            setattr(self, parameter_name, value)
            self.__post_init__()
        else:
            raise ValueError(f"Parameter {parameter_name} tidak valid")

# ====================
# 2. MODEL FISIKA
# ====================

class TankPhysics:
    """Model fisika untuk sistem water tank"""
    
    def __init__(self, config: TankConfig):
        self.config = config
    
    def calculate_outlet_flow(self, height: float) -> float:
        """Hitung debit outlet menggunakan Hukum Torricelli"""
        if height <= 0:
            return 0.0
        # Q = Cd * A * sqrt(2gh)
        velocity = math.sqrt(2 * self.config.gravity * height)
        flow = self.config.discharge_coeff * self.config.outlet_area * velocity
        return flow
    
    def calculate_inlet_flow(self, height: float) -> float:
        """Hitung debit inlet berdasarkan mode operasi"""
        if self.config.operation_mode == "Kosong":
            return 0.0
        if height >= self.config.tank_height_max:
            # Stop inlet jika penuh (overflow prevention)
            return 0.0
        return self.config.inlet_flow_rate

    def calculate_fill_time_analytical(self) -> Optional[float]:
        """Estimasi waktu isi penuh (hanya inlet)"""
        if self.config.operation_mode == "Kosong":
            return None
        if self.config.inlet_flow_rate <= 0:
            return None
        volume = self.config.tank_volume_max
        # Asumsi awal kosong
        time_seconds = volume / self.config.inlet_flow_rate
        return time_seconds / 60.0 # menit

    def calculate_empty_time_analytical(self) -> Optional[float]:
        """Estimasi waktu kosong (hanya outlet)"""
        if self.config.operation_mode == "Isi":
            return None
        # Integrasi Torricelli: t = (2 * A_tank / (Cd * A_out * sqrt(2g))) * sqrt(h0)
        if self.config.outlet_area <= 0:
            return None
        numerator = 2 * self.config.tank_area
        denominator = self.config.discharge_coeff * self.config.outlet_area * math.sqrt(2 * self.config.gravity)
        time_seconds = (numerator / denominator) * math.sqrt(self.config.tank_height_max)
        return time_seconds / 60.0 # menit

# ====================
# 3. SISTEM PERSAMAAN DIFERENSIAL
# ====================

class TankODEs:
    """Sistem persamaan diferensial untuk simulasi kontinu"""
    
    def __init__(self, physics_model: TankPhysics):
        self.physics = physics_model
        self.config = physics_model.config
    
    def system_equations(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Sistem persamaan diferensial:
        y = [height]
        
        Returns:
        dy/dt = [dh/dt]
        """
        h = y[0]
        
        # 1. Hitung Aliran
        Q_in = self.physics.calculate_inlet_flow(h)
        Q_out = self.physics.calculate_outlet_flow(h)
        
        # 2. Neraca Massa: A * dh/dt = Q_in - Q_out
        if self.config.tank_area > 0:
            dh_dt = (Q_in - Q_out) / self.config.tank_area
        else:
            dh_dt = 0.0
        
        # 3. Batasan Fisik (Height tidak boleh negatif)
        if h <= 0 and dh_dt < 0:
            dh_dt = 0.0
            
        return np.array([dh_dt])
    
    def get_initial_conditions(self) -> np.ndarray:
        """Kondisi awal sistem"""
        return np.array([self.config.initial_height])

# ====================
# 4. SIMULATOR UTAMA
# ====================

class TankSimulator:
    """Simulator utama proses sistem water tank"""
    
    def __init__(self, config: TankConfig):
        self.config = config
        self.physics = TankPhysics(config)
        self.equations = TankODEs(self.physics)
        
        # Results storage
        self.time_history = None
        self.height_history = None
        self.flow_in_history = None
        self.flow_out_history = None
        self.results = None
    
    def run_simulation(self) -> Dict:
        """Jalankan simulasi"""
        # Setup time
        t_span = (0, self.config.simulation_time * 60)   # Convert to seconds
        t_eval = np.arange(0, self.config.simulation_time * 60, 
                          self.config.time_step)
        
        # Initial conditions
        y0 = self.equations.get_initial_conditions()
        
        # Solve ODE system
        solution = solve_ivp(
            fun=self.equations.system_equations,
            t_span=t_span,
            y0=y0,
            t_eval=t_eval,
            method='RK45',
            rtol=1e-6,
            atol=1e-9,
            dense_output=True
        )
        
        # Store results
        self.time_history = solution.t / 60.0   # Convert to minutes
        self.height_history = solution.y[0]
        
        # Calculate Flow Histories for plotting
        self.flow_in_history = []
        self.flow_out_history = []
        for h in self.height_history:
            self.flow_in_history.append(self.physics.calculate_inlet_flow(h))
            self.flow_out_history.append(self.physics.calculate_outlet_flow(h))
            
        # Calculate metrics
        self.results = self._calculate_metrics()
        
        return self.results
    
    def _calculate_metrics(self) -> Dict:
        """Hitung metrik kinerja sistem"""
        if self.time_history is None:
            raise ValueError("Jalankan simulasi terlebih dahulu")
        
        # 1. Waktu Mencapai Penuh (Threshold 99% max height)
        threshold_full = 0.99 * self.config.tank_height_max
        indices_full = np.where(self.height_history >= threshold_full)[0]
        time_to_full = self.time_history[indices_full[0]] if len(indices_full) > 0 else None
        
        # 2. Waktu Mencapai Kosong (Threshold 1% max height)
        threshold_empty = 0.01 * self.config.tank_height_max
        indices_empty = np.where(self.height_history <= threshold_empty)[0]
        # Ambil index pertama setelah awal (jika awal tidak kosong)
        if len(indices_empty) > 0 and indices_empty[0] > 0:
            time_to_empty = self.time_history[indices_empty[0]]
        elif self.config.initial_height <= threshold_empty:
            time_to_empty = 0.0
        else:
            time_to_empty = None
            
        # 3. Ketinggian Stabil (Steady State)
        final_height = self.height_history[-1]
        is_steady = False
        if len(self.height_history) > 10:
            last_10_std = np.std(self.height_history[-10:])
            if last_10_std < 0.01: # Stabil jika variasi < 1cm
                is_steady = True
        
        # 4. Volume Air Akhir
        final_volume = final_height * self.config.tank_area
        
        metrics = {
            'time_to_full': time_to_full,
            'time_to_empty': time_to_empty,
            'final_height': final_height,
            'final_volume': final_volume,
            'is_steady_state': is_steady,
            'max_height_reached': np.max(self.height_history),
            'analytical_fill_time': self.physics.calculate_fill_time_analytical(),
            'analytical_empty_time': self.physics.calculate_empty_time_analytical()
        }
        
        return metrics

# ====================
# 5. VISUALISASI DENGAN PLOTLY
# ====================

class TankVisualization:
    """Kelas untuk visualisasi hasil simulasi dengan Plotly"""
    
    @staticmethod
    def plot_height_profile(simulator: TankSimulator):
        """Plot profil ketinggian air"""
        fig = go.Figure()
        
        time = simulator.time_history
        height = simulator.height_history
        config = simulator.config
        
        # Tambah garis ketinggian
        fig.add_trace(go.Scatter(
            x=time, 
            y=height,
            mode='lines',
            name='Ketinggian Air',
            line=dict(color='blue', width=3),
            hovertemplate='Waktu: %{x:.1f} menit <br>Ketinggian: %{y:.2f} m <extra></extra>'
        ))
        
        # Tambah garis referensi
        fig.add_hline(y=config.tank_height_max, line_dash="dash", 
                      line_color="red", opacity=0.7,
                      annotation_text=f"Kapasitas Maks ({config.tank_height_max} m)")
        
        fig.add_hline(y=0, line_dash="dot", 
                      line_color="green", opacity=0.5,
                      annotation_text="Dasar Tank")
        
        # Update layout
        fig.update_layout(
            title=dict(
                text='Profil Ketinggian Air Dalam Pam',
                font=dict(size=20, family="Arial, sans-serif", color="darkblue")
            ),
            xaxis_title="Waktu (menit)",
            yaxis_title="Ketinggian (m)",
            hovermode="x unified",
            showlegend=True,
            height=500,
            template="plotly_white"
        )
        
        return fig

    @staticmethod
    def plot_flow_metrics(simulator: TankSimulator):
        """Plot metrik aliran dalam subplot"""
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=('Debit Aliran Inlet vs Outlet', 
                            'Volume Air Tersimpan'),
            vertical_spacing=0.15
        )
        
        time = simulator.time_history
        
        # Plot 1: Flow Rates
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=simulator.flow_in_history,
                mode='lines',
                name='Debit Inlet',
                line=dict(color='green', width=2.5),
                hovertemplate='Waktu: %{x:.1f} menit <br>Debit: %{y:.4f} m³/s <extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=simulator.flow_out_history,
                mode='lines',
                name='Debit Outlet',
                line=dict(color='red', width=2.5),
                hovertemplate='Waktu: %{x:.1f} menit <br>Debit: %{y:.4f} m³/s <extra></extra>'
            ),
            row=1, col=1
        )
        
        # Plot 2: Volume
        volume_history = simulator.height_history * simulator.config.tank_area
        fig.add_trace(
            go.Scatter(
                x=time, 
                y=volume_history,
                mode='lines',
                name='Volume',
                line=dict(color='purple', width=2.5),
                hovertemplate='Waktu: %{x:.1f} menit <br>Volume: %{y:.2f} m³ <extra></extra>'
            ),
            row=2, col=1
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            showlegend=True,
            hovermode="x unified",
            template="plotly_white"
        )
        
        fig.update_xaxes(title_text="Waktu (menit)", row=2, col=1)
        fig.update_yaxes(title_text="Debit (m³/s)", row=1, col=1)
        fig.update_yaxes(title_text="Volume (m³)", row=2, col=1)
        
        return fig

    @staticmethod
    def plot_comparison_chart(simulators: List[TankSimulator], 
                              labels: List[str]):
        """Plot perbandingan beberapa simulasi"""
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Perbandingan Profil Ketinggian', 
                            'Perbandingan Metrik Kinerja'),
            horizontal_spacing=0.1
        )
        
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
        
        # Plot 1: Height comparison
        for i, sim in enumerate(simulators):
            fig.add_trace(
                go.Scatter(
                    x=sim.time_history,
                    y=sim.height_history,
                    mode='lines',
                    name=labels[i],
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate='Waktu: %{x:.1f} menit <br>Tinggi: %{y:.2f} m <extra>' + labels[i] + '</extra>'
                ),
                row=1, col=1
            )
        
        # Plot 2: Metrics comparison (bar chart)
        metrics = ['time_to_full', 'time_to_empty', 'final_height']
        metric_labels = ['Waktu Penuh (mnt)', 'Waktu Kosong (mnt)', 'Tinggi Akhir (m)']
        
        for i, sim in enumerate(simulators):
            values = []
            for m in metrics:
                val = sim.results.get(m)
                values.append(0 if val is None else val)
            
            fig.add_trace(
                go.Bar(
                    name=labels[i],
                    x=metric_labels,
                    y=values,
                    marker_color=colors[i % len(colors)],
                    opacity=0.7,
                    showlegend=False,
                    hovertemplate='Metrik: %{x} <br>Nilai: %{y:.2f} <extra>' + labels[i] + '</extra>'
                ),
                row=1, col=2
            )
        
        # Update layout
        fig.update_layout(
            height=500,
            showlegend=True,
            barmode='group',
            hovermode="closest",
            template="plotly_white"
        )
        
        fig.update_xaxes(title_text="Waktu (menit)", row=1, col=1)
        fig.update_yaxes(title_text="Ketinggian (m)", row=1, col=1)
        fig.update_yaxes(title_text="Nilai", row=1, col=2)
        
        return fig

# ====================
# 6. ANALISIS SENSITIVITAS
# ====================

class SensitivityAnalysis:
    """Analisis sensitivitas parameter"""
    
    @staticmethod
    def analyze_parameter_sensitivity(base_config: TankConfig,
                                      parameter_name: str,
                                      values: List[float]) -> Dict:
        """
        Analisis sensitivitas untuk satu parameter
        """
        results = []
        
        for value in values:
            config = base_config.copy()
            config.update_parameter(parameter_name, value)
            
            simulator = TankSimulator(config)
            metrics = simulator.run_simulation()
            
            results.append({
                'value': value,
                'simulator': simulator,
                'metrics': metrics
            })
        
        return {
            'parameter': parameter_name,
            'results': results
        }

# ====================
# 7. APLIKASI STREAMLIT
# ====================

def create_sidebar():
    """Buat sidebar untuk input parameter"""
    st.sidebar.title("⚙️ Parameter Sistem Pam")
    
    st.sidebar.subheader("Geometri Tank")
    tank_radius = st.sidebar.slider("Radius Tank (m)", 0.5, 5.0, 1.0, 0.1)
    tank_height_max = st.sidebar.slider("Ketinggian Maks (m)", 1.0, 10.0, 3.0, 0.5)
    
    st.sidebar.subheader("Parameter Aliran")
    inlet_flow_rate = st.sidebar.slider("Debit Inlet (m³/s)", 0.001, 0.1, 0.01, 0.001)
    outlet_diameter = st.sidebar.slider("Diameter Outlet (m)", 0.01, 0.2, 0.05, 0.01)
    
    st.sidebar.subheader("Mode Operasi")
    operation_mode = st.sidebar.selectbox(
        "Skenario",
        ["Simultan", "Isi Saja", "Kosong Saja"]
    )
    
    st.sidebar.subheader("Parameter Simulasi")
    simulation_time = st.sidebar.slider("Waktu Simulasi (menit)", 10, 240, 60, 10)
    initial_height = st.sidebar.slider("Ketinggian Awal (m)", 0.0, tank_height_max, 0.0, 0.1)
    
    # Advanced parameters
    with st.sidebar.expander("Parameter Lanjutan"):
        discharge_coeff = st.slider("Koefisien Debit (Cd)", 0.5, 1.0, 0.6, 0.05)
        gravity = st.slider("Gravitasi (m/s²)", 9.7, 9.9, 9.81, 0.01)
    
    # Buat konfigurasi
    config = TankConfig(
        tank_radius=tank_radius,
        tank_height_max=tank_height_max,
        inlet_flow_rate=inlet_flow_rate,
        outlet_diameter=outlet_diameter,
        operation_mode=operation_mode,
        simulation_time=float(simulation_time),
        initial_height=initial_height,
        discharge_coeff=discharge_coeff,
        gravity=gravity
    )
    
    return config

def display_results(simulator, results):
    """Tampilkan hasil simulasi"""
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Waktu Isi Penuh", 
                  f"{results['time_to_full']:.1f} menit" if results['time_to_full'] else "Tidak Tercapai",
                  delta=None)
        st.metric("Ketinggian Maks", f"{results['max_height_reached']:.2f} m")
    
    with col2:
        st.metric("Waktu Kosong", 
                  f"{results['time_to_empty']:.1f} menit" if results['time_to_empty'] else "Tidak Tercapai",
                  delta=None)
        st.metric("Ketinggian Akhir", f"{results['final_height']:.2f} m")
    
    with col3:
        st.metric("Volume Akhir", f"{results['final_volume']:.2f} m³")
        st.metric("Kapasitas Total", f"{simulator.config.tank_volume_max:.2f} m³")
    
    with col4:
        status = "Stabil" if results['is_steady_state'] else "Dinamis"
        st.metric("Status Sistem", status)
        if results['is_steady_state']:
            st.success("✅ Sistem mencapai steady-state")

def calculate_optimal_size():
    """Fitur kalkulator ukuran optimal"""
    st.subheader("🧮 Kalkulator Ukuran Pam Optimal")
    st.markdown("Hitung estimasi ukuran pam berdasarkan kebutuhan penghuni asrama.")
    
    col1, col2 = st.columns(2)
    with col1:
        occupants = st.number_input("Jumlah Penghuni (orang)", min_value=1, value=50)
        consumption = st.number_input("Konsumsi Air (L/orang/hari)", min_value=50, value=150)
        autonomy = st.number_input("Cadangan (hari)", min_value=1, value=1)
    
    with col2:
        total_demand_liters = occupants * consumption * autonomy
        total_demand_m3 = total_demand_liters / 1000.0
        
        st.info(f"**Kebutuhan Total:** {total_demand_liters:,.0f} Liter ({total_demand_m3:.2f} m³)")
        
        # Rekomendasi sederhana (asumsi tinggi tank 3m)
        rec_height = 3.0
        rec_area = total_demand_m3 / rec_height
        rec_radius = math.sqrt(rec_area / math.pi)
        
        st.success(f"**Rekomendasi Ukuran:** Radius ≈ {rec_radius:.2f} m (Tinggi {rec_height} m)")
        st.caption("Catatan: Tambahkan faktor keamanan 20% untuk kapasitas nyata.")

def main():
    """Aplikasi utama Streamlit"""
    st.set_page_config(
        page_title="Simulasi Sistem Pam Air",
        page_icon="💧",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Header
    st.title("💧 Simulasi Kontinu Sistem Distribusi Air (Water Tank)")
    st.markdown("""
    Aplikasi ini mensimulasikan dinamika ketinggian air dalam pam silinder menggunakan 
    **Persamaan Diferensial Ordinary (ODE)** dan **Hukum Torricelli**.
    Sesuaikan parameter di sidebar untuk menjawab studi kasus distribusi air asrama.
    """)
    
    # Sidebar untuk input parameter
    config = create_sidebar()
    
    # Jalankan simulasi
    with st.spinner("Menjalankan simulasi fisika..."):
        simulator = TankSimulator(config)
        results = simulator.run_simulation()
    
    # Tampilkan hasil
    st.success("✅ Simulasi selesai!")
    display_results(simulator, results)
    
    # Tab untuk visualisasi
    tab1, tab2, tab3, tab4 = st.tabs(["📈 Profil Ketinggian", "📊 Metrik Aliran", "🔍 Analisis Sensitivitas", "📋 Data & Optimalisasi"])
    
    with tab1:
        st.subheader("Profil Ketinggian Air Terhadap Waktu")
        fig_temp = TankVisualization.plot_height_profile(simulator)
        st.plotly_chart(fig_temp, width="stretch")
        
        # Penjelasan Fisika
        with st.expander("📖 Penjelasan Model Fisika"):
            st.latex(r"\frac{dh}{dt} = \frac{1}{A} (Q_{in} - C_d \cdot a_{out} \cdot \sqrt{2gh})")
            st.markdown("""
            - **Neraca Massa:** Laju perubahan volume = Aliran Masuk - Aliran Keluar
            - **Hukum Torricelli:** Kecepatan keluar bergantung pada akar ketinggian air ($\sqrt{2gh}$)
            - **Kondisi Batas:** Ketinggian tidak boleh negatif dan tidak melebihi kapasitas maksimal
            """)
    
    with tab2:
        st.subheader("Detail Aliran dan Volume")
        fig_quality = TankVisualization.plot_flow_metrics(simulator)
        st.plotly_chart(fig_quality, width="stretch")
        
        # Evaluasi Kinerja
        st.subheader("Evaluasi Kinerja Sistem")
        col1, col2 = st.columns(2)
        with col1:
            if results['time_to_full']:
                st.success(f"⏱️ Pam penuh dalam {results['time_to_full']:.1f} menit")
            else:
                st.warning("⚠️ Pam tidak mencapai kapasitas penuh dalam waktu simulasi")
        
        with col2:
            if results['is_steady_state']:
                st.info(f"⚖️ Sistem stabil pada ketinggian {results['final_height']:.2f} m")
            else:
                st.info("📈 Sistem masih dalam kondisi dinamis")
    
    with tab3:
        st.subheader("Analisis Sensitivitas Parameter")
        
        param_options = {
            "Debit Inlet": "inlet_flow_rate",
            "Diameter Outlet": "outlet_diameter",
            "Radius Tank": "tank_radius"
        }
        
        selected_param = st.selectbox(
            "Pilih parameter untuk analisis sensitivitas:",
            list(param_options.keys())
        )
        
        param_name = param_options[selected_param]
        
        # Buat range nilai
        if param_name == "inlet_flow_rate":
            values = [0.005, 0.01, 0.015, 0.02, 0.025]
        elif param_name == "outlet_diameter":
            values = [0.03, 0.04, 0.05, 0.06, 0.07]
        else:  # tank_radius
            values = [0.8, 1.0, 1.2, 1.5, 2.0]
        
        if st.button("Jalankan Analisis Sensitivitas", type="primary"):
            with st.spinner(f"Menganalisis sensitivitas {selected_param}..."):
                analysis = SensitivityAnalysis.analyze_parameter_sensitivity(
                    config, param_name, values
                )
                
                # Simulasi perbandingan
                scenarios = []
                labels = []
                
                for i, result in enumerate(analysis['results']):
                    scenarios.append(result['simulator'])
                    labels.append(f"{selected_param} = {result['value']}")
                
                if len(scenarios) > 1:
                    fig_comp = TankVisualization.plot_comparison_chart(scenarios, labels)
                    st.plotly_chart(fig_comp, width="stretch")
                    
                    st.markdown("**Kesimpulan Sensitivitas:**")
                    st.write(f"Perubahan **{selected_param}** berpengaruh signifikan terhadap waktu pengisian/pengosongan dan ketinggian stabil.")
    
    with tab4:
        # Kalkulator Optimalisasi
        calculate_optimal_size()
        
        st.divider()
        
        # Data Simulasi
        st.subheader("Data Simulasi Mentah")
        data = {
            'Waktu (menit)': simulator.time_history,
            'Ketinggian (m)': simulator.height_history,
            'Debit Inlet (m³/s)': simulator.flow_in_history,
            'Debit Outlet (m³/s)': simulator.flow_out_history
        }
        
        df = pd.DataFrame(data)
        
        st.dataframe(
    df.style.format({
        'Waktu (menit)': '{:.1f}',
        'Ketinggian (m)': '{:.3f}',
        'Debit Inlet (m³/s)': '{:.5f}',
        'Debit Outlet (m³/s)': '{:.5f}'
    }),
    width="stretch",
    height=400
)
        
        # Download button
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Data sebagai CSV",
            data=csv,
            file_name="hasil_simulasi_pam_air.csv",
            mime="text/csv"
        )
        
        # Tampilkan parameter simulasi
        with st.expander("📋 Parameter Simulasi Lengkap"):
            param_dict = {
                "Radius Tank": f"{config.tank_radius} m",
                "Ketinggian Maks": f"{config.tank_height_max} m",
                "Debit Inlet": f"{config.inlet_flow_rate} m³/s",
                "Diameter Outlet": f"{config.outlet_diameter} m",
                "Mode Operasi": config.operation_mode,
                "Waktu Simulasi": f"{config.simulation_time} menit"
            }
            
            for param, value in param_dict.items():
                st.write(f"**{param}:** {value}")

    # Footer
    st.markdown("---")
    st.caption("Modul Praktikum 4: Continuous Simulation - Studi Kasus Sistem Distribusi Air")

if __name__ == "__main__":
    main()