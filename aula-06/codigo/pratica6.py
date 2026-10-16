# GELE7317 - Processamento de Sinais I
# Aula Prática 6 (AP6) - Projeto de Filtros IIR
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são estudados os fundamentos de projeto, análise e implementação
# de filtros digitais IIR a partir de blocos biquad (2ª ordem):
# 1. Blocos básicos de 2ª ordem (Passa-baixas, Passa-altas, Passa-faixas e Notch).
# 2. Projeto de filtro passa-faixas por associação em cascata de blocos de 2ª ordem.
# 3. Projeto de filtro rejeita-faixas por associação em paralelo de blocos de 2ª ordem.
# 4. Análise de sensibilidade e estabilidade sob quantização de coeficientes (Forma Direta vs. SOS).
# 5. Filtragem e recuperação de sinal de áudio real (handel.wav) corrompido por
#    interferências senoidais (100 Hz e 2000 Hz) e ruído branco aditivo.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
import soundfile as sf

# Configuração de diretórios robusta
script_dir = os.path.dirname(os.path.abspath(__file__))
pasta_base = os.path.abspath(os.path.join(script_dir, ".."))
pasta_dados = os.path.join(pasta_base, "dados")
pasta_res = os.path.join(pasta_base, "resultados")
os.makedirs(pasta_res, exist_ok=True)

# Configuração estética dos gráficos
plt.rcParams.update({
    "figure.titlesize": 13,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.4
})


# ==============================================================================
# Funções Auxiliares de Projeto e Visualização
# ==============================================================================

def plot_pole_zero(zeros, poles, ax, title="Polos e Zeros"):
    """Desenha o diagrama de polos e zeros no plano z com o círculo unitário."""
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), "k--", alpha=0.5, label="|z|=1")
    ax.axhline(0, color="gray", linestyle=":", alpha=0.5)
    ax.axvline(0, color="gray", linestyle=":", alpha=0.5)
    
    if len(zeros) > 0:
        ax.plot(np.real(zeros), np.imag(zeros), "o", markersize=7,
                markerfacecolor="none", markeredgecolor="blue", markeredgewidth=1.6, label="Zeros")
    if len(poles) > 0:
        ax.plot(np.real(poles), np.imag(poles), "x", markersize=7,
                color="red", markeredgewidth=1.8, label="Polos")
        
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal")
    ax.set_xlabel(r"Re$(z)$")
    ax.set_ylabel(r"Im$(z)$")
    ax.set_title(title)
    ax.legend(loc="upper right", framealpha=0.8)
    ax.grid(True)


def quantize_vector(v, bits):
    """
    Quantiza um vetor de coeficientes em ponto fixo com b bits.
    Utiliza representação com sinal e escala dinâmica normalizada pelo valor máximo.
    """
    if bits >= 32:
        return np.array(v, dtype=float)
    v_arr = np.array(v, dtype=float)
    v_max = np.max(np.abs(v_arr))
    if v_max == 0:
        return v_arr
    # Escala para (bits - 1) bits de magnitude fracionária
    scale = (2 ** (bits - 1)) - 1
    v_q = np.round((v_arr / v_max) * scale) / scale * v_max
    return v_q


# ==============================================================================
# Questão 1: Blocos Componentes Básicos de 2ª Ordem (fs = 20000 Hz)
# ==============================================================================
print("=" * 70)
print("Questão 1: Blocos Componentes Básicos de 2ª Ordem (fs = 20000 Hz)")
print("=" * 70)

fs1 = 20000.0

def proj_lp2(fc, fs, r):
    """Filtro Passa-Baixas de 2ª ordem por posicionamento de polos e zeros."""
    theta = 2.0 * np.pi * fc / fs
    b_unnorm = np.array([1.0, 2.0, 1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r**2])
    # Normalização para ganho unitário em DC (w = 0)
    g = (1.0 - 2.0 * r * np.cos(theta) + r**2) / 4.0
    b = g * b_unnorm
    return b, a

def proj_hp2(fc, fs, r):
    """Filtro Passa-Altas de 2ª ordem por posicionamento de polos e zeros."""
    theta = 2.0 * np.pi * fc / fs
    b_unnorm = np.array([1.0, -2.0, 1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r**2])
    # Normalização para ganho unitário em Nyquist (w = pi)
    g = (1.0 + 2.0 * r * np.cos(theta) + r**2) / 4.0
    b = g * b_unnorm
    return b, a

def proj_bp2(fc, fs, r):
    """Filtro Passa-Faixas (Ressonador) de 2ª ordem."""
    theta = 2.0 * np.pi * fc / fs
    b_unnorm = np.array([1.0, 0.0, -1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r**2])
    # Normalização para ganho unitário na frequência central
    num_mag = 2.0 * np.sin(theta)
    den_mag = (1.0 - r) * np.sqrt(1.0 - 2.0 * r * np.cos(2.0 * theta) + r**2)
    g = den_mag / num_mag if num_mag != 0 else (1.0 - r)
    b = g * b_unnorm
    return b, a

def proj_notch2(fc, fs, r):
    """Filtro Rejeita-Faixa de Banda Estreita (Notch) de 2ª ordem."""
    theta = 2.0 * np.pi * fc / fs
    b_unnorm = np.array([1.0, -2.0 * np.cos(theta), 1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r**2])
    # Normalização para ganho unitário em DC (w = 0)
    den_dc = 1.0 - 2.0 * r * np.cos(theta) + r**2
    num_dc = 2.0 - 2.0 * np.cos(theta)
    g = den_dc / num_dc if num_dc != 0 else (1.0 + r**2) / 2.0
    b = g * b_unnorm
    return b, a

# Especificações dos 4 filtros
filtros_q1 = {
    "Passa-baixas (fc=1000 Hz)": (proj_lp2, 1000.0),
    "Passa-altas (fc=2000 Hz)": (proj_hp2, 2000.0),
    "Passa-faixas (fc=7000 Hz)": (proj_bp2, 7000.0),
    "Notch (fc=3000 Hz)": (proj_notch2, 3000.0)
}

# (1) Gráfico das 4 respostas para r padrão (r = 0.90)
r_nominal = 0.90
fig, axes = plt.subplots(4, 2, figsize=(13, 14))
w_freq = np.linspace(0, fs1 / 2.0, 1500)

for idx, (nome, (funcao, fc)) in enumerate(filtros_q1.items()):
    b, a = funcao(fc, fs1, r_nominal)
    w, h = signal.freqz(b, a, worN=w_freq, fs=fs1)
    zeros = np.roots(b)
    poles = np.roots(a)
    
    print(f"\n{nome}:")
    print(f"  b = {np.round(b, 5)}")
    print(f"  a = {np.round(a, 5)}")
    print(f"  Polos: {np.round(poles, 4)} (Módulo: {np.round(np.abs(poles), 4)})")
    print(f"  Zeros: {np.round(zeros, 4)}")
    
    # Resposta em frequência (magnitude em dB)
    mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-6))
    axes[idx, 0].plot(w, mag_db, color="#1f77b4", label=f"Magnitude (r={r_nominal})")
    axes[idx, 0].axvline(fc, color="red", linestyle="--", alpha=0.7, label=f"fc = {fc:.0f} Hz")
    axes[idx, 0].set_title(f"{nome} - Resposta em Frequência")
    axes[idx, 0].set_xlabel("Frequência (Hz)")
    axes[idx, 0].set_ylabel("Magnitude (dB)")
    axes[idx, 0].set_ylim(-60, 5)
    axes[idx, 0].grid(True)
    axes[idx, 0].legend(loc="lower right")
    
    # Diagrama de polos e zeros
    plot_pole_zero(zeros, poles, axes[idx, 1], title=f"{nome} - Polos e Zeros (r={r_nominal})")

plt.tight_layout()
caminho_q1_base = os.path.join(pasta_res, "q1_biquads_respostas_polos.png")
plt.savefig(caminho_q1_base, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q1_base}")

# (2) Investigação do efeito da variação de r nos 4 filtros
r_valores = [0.70, 0.85, 0.95, 0.99]
cores_r = ["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728"]

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
axes_flat = axes.flatten()

for idx, (nome, (funcao, fc)) in enumerate(filtros_q1.items()):
    ax = axes_flat[idx]
    for r_val, cor in zip(r_valores, cores_r):
        b, a = funcao(fc, fs1, r_val)
        w, h = signal.freqz(b, a, worN=w_freq, fs=fs1)
        mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-6))
        # Largura de banda aproximada 3-dB: BW ~= (fs / pi) * (1 - r)
        bw_teorica = (fs1 / np.pi) * (1.0 - r_val)
        ax.plot(w, mag_db, label=f"r = {r_val} (BW $\\approx$ {bw_teorica:.0f} Hz)", color=cor)
        
    ax.axvline(fc, color="black", linestyle=":", alpha=0.6)
    ax.set_title(f"Efeito de r: {nome}")
    ax.set_xlabel("Frequência (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.set_ylim(-60, 5)
    ax.grid(True)
    ax.legend(loc="lower right", framealpha=0.85)

plt.tight_layout()
caminho_q1_r = os.path.join(pasta_res, "q1_efeito_r_seletividade.png")
plt.savefig(caminho_q1_r, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q1_r}")


# ==============================================================================
# Questão 2: Filtro Passa-Faixas (6000 Hz a 8000 Hz) em Cascata
# ==============================================================================
print("\n" + "=" * 70)
print("Questão 2: Passa-Faixas (fc1 = 6000 Hz, fc2 = 8000 Hz) em Cascata")
print("=" * 70)

fc1_q2 = 6000.0
fc2_q2 = 8000.0
r_q2 = 0.90

# Bloco 1: Passa-altas com corte em fc1 = 6000 Hz
b_hp, a_hp = proj_hp2(fc1_q2, fs1, r_q2)
# Bloco 2: Passa-baixas com corte em fc2 = 8000 Hz
b_lp, a_lp = proj_lp2(fc2_q2, fs1, r_q2)

# Associação em cascata: H(z) = H_hp(z) * H_lp(z)
b_cascata = np.convolve(b_hp, b_lp)
a_cascata = np.convolve(a_hp, a_lp)

# Normalização de ganho na faixa de passagem
w_bp, h_cascata = signal.freqz(b_cascata, a_cascata, worN=w_freq, fs=fs1)
max_gain_bp = np.max(np.abs(h_cascata))
b_cascata /= max_gain_bp

w_bp, h_cascata = signal.freqz(b_cascata, a_cascata, worN=w_freq, fs=fs1)
zeros_cascata = np.roots(b_cascata)
poles_cascata = np.roots(a_cascata)

# Comparação com o passa-faixas de 2ª ordem simples da Questão 1 (fc = 7000 Hz)
b_q1c, a_q1c = proj_bp2(7000.0, fs1, r_q2)
w_bp, h_q1c = signal.freqz(b_q1c, a_q1c, worN=w_freq, fs=fs1)

print(f"Filtro Passa-Faixas em Cascata:")
print(f"  Numerador b (ordem 4): {np.round(b_cascata, 5)}")
print(f"  Denominador a (ordem 4): {np.round(a_cascata, 5)}")
print(f"  Polos: {np.round(poles_cascata, 4)}")
print(f"  Zeros: {np.round(zeros_cascata, 4)}")

fig, (ax_mag, ax_pz) = plt.subplots(1, 2, figsize=(13, 5))
ax_mag.plot(w_bp, 20 * np.log10(np.maximum(np.abs(h_cascata), 1e-6)),
            color="#1f77b4", label="Passa-faixas Cascata HP(6k) * LP(8k)")
ax_mag.plot(w_bp, 20 * np.log10(np.maximum(np.abs(h_q1c), 1e-6)),
            color="#ff7f0e", linestyle="--", label="Passa-faixas Q1(c) (7000 Hz - 2ª ordem)")
ax_mag.axvspan(fc1_q2, fc2_q2, color="green", alpha=0.15, label="Banda de Passagem [6 kHz, 8 kHz]")
ax_mag.axvline(fc1_q2, color="gray", linestyle=":")
ax_mag.axvline(fc2_q2, color="gray", linestyle=":")
ax_mag.set_title("Passa-Faixas: Cascata de 2ª Ordem vs. Ressonador Simples")
ax_mag.set_xlabel("Frequência (Hz)")
ax_mag.set_ylabel("Magnitude (dB)")
ax_mag.set_ylim(-65, 5)
ax_mag.grid(True)
ax_mag.legend(loc="lower center")

plot_pole_zero(zeros_cascata, poles_cascata, ax_pz, title="Polos e Zeros da Cascata (Ordem 4)")

plt.tight_layout()
caminho_q2 = os.path.join(pasta_res, "q2_passa_faixas_cascata.png")
plt.savefig(caminho_q2, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q2}")


# ==============================================================================
# Questão 3: Filtro Rejeita-Faixas (1000 Hz a 4000 Hz) em Paralelo
# ==============================================================================
print("\n" + "=" * 70)
print("Questão 3: Rejeita-Faixas (fc1 = 1000 Hz, fc2 = 4000 Hz) em Paralelo")
print("=" * 70)

fc1_q3 = 1000.0
fc2_q3 = 4000.0
r_q3 = 0.90

# Bloco 1: Passa-baixas com corte em fc1 = 1000 Hz
b_lp3, a_lp3 = proj_lp2(fc1_q3, fs1, r_q3)
# Bloco 2: Passa-altas com corte em fc2 = 4000 Hz
b_hp3, a_hp3 = proj_hp2(fc2_q3, fs1, r_q3)

# Associação em paralelo: H(z) = H_lp(z) + H_hp(z)
# B(z) = B_lp * A_hp + B_hp * A_lp
# A(z) = A_lp * A_hp
b_paralelo = np.convolve(b_lp3, a_hp3) + np.convolve(b_hp3, a_lp3)
a_paralelo = np.convolve(a_lp3, a_hp3)

# Normalização de ganho em DC
w_bs, h_paralelo = signal.freqz(b_paralelo, a_paralelo, worN=w_freq, fs=fs1)
gain_dc_bs = np.abs(h_paralelo[0])
b_paralelo /= gain_dc_bs

w_bs, h_paralelo = signal.freqz(b_paralelo, a_paralelo, worN=w_freq, fs=fs1)
zeros_paralelo = np.roots(b_paralelo)
poles_paralelo = np.roots(a_paralelo)

# Comparação com o filtro Notch pontual de 2ª ordem da Questão 1 (fc = 3000 Hz)
b_q1d, a_q1d = proj_notch2(3000.0, fs1, r_q3)
w_bs, h_q1d = signal.freqz(b_q1d, a_q1d, worN=w_freq, fs=fs1)

print(f"Filtro Rejeita-Faixas em Paralelo:")
print(f"  Numerador b (ordem 4): {np.round(b_paralelo, 5)}")
print(f"  Denominador a (ordem 4): {np.round(a_paralelo, 5)}")
print(f"  Polos: {np.round(poles_paralelo, 4)}")
print(f"  Zeros: {np.round(zeros_paralelo, 4)}")

fig, (ax_mag, ax_pz) = plt.subplots(1, 2, figsize=(13, 5))
ax_mag.plot(w_bs, 20 * np.log10(np.maximum(np.abs(h_paralelo), 1e-6)),
            color="#2ca02c", label="Rejeita-faixas Paralelo LP(1k) + HP(4k)")
ax_mag.plot(w_bs, 20 * np.log10(np.maximum(np.abs(h_q1d), 1e-6)),
            color="#d62728", linestyle="--", label="Notch Q1(d) (3000 Hz - 2ª ordem)")
ax_mag.axvspan(fc1_q3, fc2_q3, color="red", alpha=0.12, label="Banda Rejeitada [1 kHz, 4 kHz]")
ax_mag.axvline(fc1_q3, color="gray", linestyle=":")
ax_mag.axvline(fc2_q3, color="gray", linestyle=":")
ax_mag.set_title("Rejeita-Faixas: Paralelo de 2ª Ordem vs. Notch Estreito")
ax_mag.set_xlabel("Frequência (Hz)")
ax_mag.set_ylabel("Magnitude (dB)")
ax_mag.set_ylim(-65, 5)
ax_mag.grid(True)
ax_mag.legend(loc="lower right")

plot_pole_zero(zeros_paralelo, poles_paralelo, ax_pz, title="Polos e Zeros do Paralelo (Ordem 4)")

plt.tight_layout()
caminho_q3 = os.path.join(pasta_res, "q3_rejeita_faixas_paralelo.png")
plt.savefig(caminho_q3, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q3}")


# ==============================================================================
# Questão 4: Quantização de Coeficientes (b in {2, 4, 8, 16, 32} bits)
# ==============================================================================
print("\n" + "=" * 70)
print("Questão 4: Quantização de Coeficientes (Forma Direta vs. Biquads SOS)")
print("=" * 70)

bits_lista = [32, 16, 8, 4, 2]
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Painel Superior: Filtro Passa-Faixas da Q2 (Forma Direta vs. Cascata SOS)
ax_q2_dir = axes[0, 0]
ax_q2_sos = axes[0, 1]
# Painel Inferior: Filtro Rejeita-Faixas da Q3 (Forma Direta vs. Paralelo SOS)
ax_q3_dir = axes[1, 0]
ax_q3_sos = axes[1, 1]

# Cores para cada número de bits
cores_bits = {32: "black", 16: "blue", 8: "green", 4: "orange", 2: "red"}

# Avaliação para Q2 (Passa-faixas)
print("Análise de Estabilidade sob Quantização - Passa-Faixas (Q2):")
for b_bits in bits_lista:
    # 1. Forma Direta (quantiza polinômio global de ordem 4)
    b_dir_q = quantize_vector(b_cascata, b_bits)
    a_dir_q = quantize_vector(a_cascata, b_bits)
    if a_dir_q[0] != 0:
        b_dir_q /= a_dir_q[0]
        a_dir_q /= a_dir_q[0]
    poles_dir_q = np.roots(a_dir_q)
    max_pole_dir = np.max(np.abs(poles_dir_q)) if len(poles_dir_q) > 0 else 0
    estavel_dir = max_pole_dir < 1.0
    
    w, h_dir_q = signal.freqz(b_dir_q, a_dir_q, worN=w_freq, fs=fs1)
    mag_dir_q = 20 * np.log10(np.maximum(np.abs(h_dir_q), 1e-6))
    lbl_dir = f"{b_bits} bits ({'Estável' if estavel_dir else 'INSTÁVEL'}, |p|max={max_pole_dir:.3f})"
    ax_q2_dir.plot(w, mag_dir_q, label=lbl_dir, color=cores_bits[b_bits],
                   linestyle="-" if b_bits >= 8 else "--")
    
    # 2. Forma Cascata (quantiza cada biquad de 2ª ordem individualmente)
    b_hp_q = quantize_vector(b_hp, b_bits)
    a_hp_q = quantize_vector(a_hp, b_bits)
    b_lp_q = quantize_vector(b_lp, b_bits)
    a_lp_q = quantize_vector(a_lp, b_bits)
    if a_hp_q[0] != 0:
        b_hp_q /= a_hp_q[0]; a_hp_q /= a_hp_q[0]
    if a_lp_q[0] != 0:
        b_lp_q /= a_lp_q[0]; a_lp_q /= a_lp_q[0]
        
    poles_sos_q = np.concatenate([np.roots(a_hp_q), np.roots(a_lp_q)])
    max_pole_sos = np.max(np.abs(poles_sos_q)) if len(poles_sos_q) > 0 else 0
    estavel_sos = max_pole_sos < 1.0
    
    w, h_hp_q = signal.freqz(b_hp_q, a_hp_q, worN=w_freq, fs=fs1)
    w, h_lp_q = signal.freqz(b_lp_q, a_lp_q, worN=w_freq, fs=fs1)
    h_sos_q = h_hp_q * h_lp_q
    mag_sos_q = 20 * np.log10(np.maximum(np.abs(h_sos_q) / max_gain_bp, 1e-6))
    lbl_sos = f"{b_bits} bits ({'Estável' if estavel_sos else 'INSTÁVEL'}, |p|max={max_pole_sos:.3f})"
    ax_q2_sos.plot(w, mag_sos_q, label=lbl_sos, color=cores_bits[b_bits],
                   linestyle="-" if b_bits >= 8 else "--")
    
    print(f"  b = {b_bits:2d} bits | Forma Direta: |p|max={max_pole_dir:.4f} ({'OK' if estavel_dir else 'INSTÁVEL'}) | "
          f"Cascata SOS: |p|max={max_pole_sos:.4f} ({'OK' if estavel_sos else 'INSTÁVEL'})")

ax_q2_dir.set_title("Q2 (Passa-Faixas) - Quantização na Forma Direta")
ax_q2_dir.set_xlabel("Frequência (Hz)"); ax_q2_dir.set_ylabel("Magnitude (dB)")
ax_q2_dir.set_ylim(-65, 10); ax_q2_dir.grid(True); ax_q2_dir.legend(loc="lower center", fontsize=8)

ax_q2_sos.set_title("Q2 (Passa-Faixas) - Quantização em Biquads (Cascata)")
ax_q2_sos.set_xlabel("Frequência (Hz)"); ax_q2_sos.set_ylabel("Magnitude (dB)")
ax_q2_sos.set_ylim(-65, 10); ax_q2_sos.grid(True); ax_q2_sos.legend(loc="lower center", fontsize=8)

# Avaliação para Q3 (Rejeita-faixas)
print("\nAnálise de Estabilidade sob Quantização - Rejeita-Faixas (Q3):")
for b_bits in bits_lista:
    # 1. Forma Direta
    b_dir_q3 = quantize_vector(b_paralelo, b_bits)
    a_dir_q3 = quantize_vector(a_paralelo, b_bits)
    if a_dir_q3[0] != 0:
        b_dir_q3 /= a_dir_q3[0]; a_dir_q3 /= a_dir_q3[0]
    poles_dir_q3 = np.roots(a_dir_q3)
    max_pole_dir3 = np.max(np.abs(poles_dir_q3)) if len(poles_dir_q3) > 0 else 0
    estavel_dir3 = max_pole_dir3 < 1.0
    
    w, h_dir_q3 = signal.freqz(b_dir_q3, a_dir_q3, worN=w_freq, fs=fs1)
    mag_dir_q3 = 20 * np.log10(np.maximum(np.abs(h_dir_q3), 1e-6))
    lbl_dir3 = f"{b_bits} bits ({'Estável' if estavel_dir3 else 'INSTÁVEL'}, |p|max={max_pole_dir3:.3f})"
    ax_q3_dir.plot(w, mag_dir_q3, label=lbl_dir3, color=cores_bits[b_bits],
                   linestyle="-" if b_bits >= 8 else "--")
    
    # 2. Forma Paralela (quantiza cada biquad individualmente e soma)
    b_lp3_q = quantize_vector(b_lp3, b_bits)
    a_lp3_q = quantize_vector(a_lp3, b_bits)
    b_hp3_q = quantize_vector(b_hp3, b_bits)
    a_hp3_q = quantize_vector(a_hp3, b_bits)
    if a_lp3_q[0] != 0:
        b_lp3_q /= a_lp3_q[0]; a_lp3_q /= a_lp3_q[0]
    if a_hp3_q[0] != 0:
        b_hp3_q /= a_hp3_q[0]; a_hp3_q /= a_hp3_q[0]
        
    poles_par_q = np.concatenate([np.roots(a_lp3_q), np.roots(a_hp3_q)])
    max_pole_par = np.max(np.abs(poles_par_q)) if len(poles_par_q) > 0 else 0
    estavel_par = max_pole_par < 1.0
    
    w, h_lp3_q = signal.freqz(b_lp3_q, a_lp3_q, worN=w_freq, fs=fs1)
    w, h_hp3_q = signal.freqz(b_hp3_q, a_hp3_q, worN=w_freq, fs=fs1)
    h_par_q = (h_lp3_q + h_hp3_q) / gain_dc_bs
    mag_par_q = 20 * np.log10(np.maximum(np.abs(h_par_q), 1e-6))
    lbl_par = f"{b_bits} bits ({'Estável' if estavel_par else 'INSTÁVEL'}, |p|max={max_pole_par:.3f})"
    ax_q3_sos.plot(w, mag_par_q, label=lbl_par, color=cores_bits[b_bits],
                   linestyle="-" if b_bits >= 8 else "--")
    
    print(f"  b = {b_bits:2d} bits | Forma Direta: |p|max={max_pole_dir3:.4f} ({'OK' if estavel_dir3 else 'INSTÁVEL'}) | "
          f"Paralelo SOS: |p|max={max_pole_par:.4f} ({'OK' if estavel_par else 'INSTÁVEL'})")

ax_q3_dir.set_title("Q3 (Rejeita-Faixas) - Quantização na Forma Direta")
ax_q3_dir.set_xlabel("Frequência (Hz)"); ax_q3_dir.set_ylabel("Magnitude (dB)")
ax_q3_dir.set_ylim(-65, 10); ax_q3_dir.grid(True); ax_q3_dir.legend(loc="lower right", fontsize=8)

ax_q3_sos.set_title("Q3 (Rejeita-Faixas) - Quantização em Biquads (Paralelo)")
ax_q3_sos.set_xlabel("Frequência (Hz)"); ax_q3_sos.set_ylabel("Magnitude (dB)")
ax_q3_sos.set_ylim(-65, 10); ax_q3_sos.grid(True); ax_q3_sos.legend(loc="lower right", fontsize=8)

plt.tight_layout()
caminho_q4 = os.path.join(pasta_res, "q4_quantizacao_direta_vs_sos.png")
plt.savefig(caminho_q4, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q4}")


# ==============================================================================
# Questão 5: Remoção de Interferências em Sinal de Áudio Real (handel.wav)
# ==============================================================================
print("\n" + "=" * 70)
print("Questão 5: Remoção de Interferências em Áudio Real (handel.wav)")
print("=" * 70)

# Carrega sinal original
caminho_audio = os.path.join(pasta_dados, "handel.wav")
x_audio, fs_audio = sf.read(caminho_audio)
x_audio = x_audio.astype(float)
N_audio = len(x_audio)
t_audio = np.arange(N_audio) / fs_audio

print(f"Áudio carregado: {caminho_audio}")
print(f"  Amostras: {N_audio} ({N_audio / fs_audio:.2f} s), Taxa: {fs_audio} Hz")

# Construção das interferências analíticas
# 0.05 * cos(200*pi*t) -> f1 = 100 Hz
# 0.075 * sin(4000*pi*t) -> f2 = 2000 Hz
f_hum = 100.0
f_tone = 2000.0
interf_hum = 0.05 * np.cos(200.0 * np.pi * t_audio)
interf_tone = 0.075 * np.sin(4000.0 * np.pi * t_audio)
interf_tonal = interf_hum + interf_tone

# Variâncias de ruído branco especificadas
variancias = [0.01, 0.1, 1.0]
np.random.seed(42)  # Reprodutibilidade

sinais_contaminados = {}
for sig2 in variancias:
    ruido = np.random.normal(0, np.sqrt(sig2), N_audio)
    y = x_audio + interf_tonal + ruido
    sinais_contaminados[sig2] = y

# Item 5(a): Comparação no domínio do tempo e frequência
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
fft_freqs = np.fft.rfftfreq(N_audio, d=1.0 / fs_audio)
fft_x = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(x_audio)) / N_audio, 1e-7))

for idx, sig2 in enumerate(variancias):
    y = sinais_contaminados[sig2]
    fft_y = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(y)) / N_audio, 1e-7))
    
    # Domínio do Tempo (zoom em 25 ms para evidenciar forma de onda)
    t_zoom = (t_audio >= 1.0) & (t_audio <= 1.03)
    axes[idx, 0].plot(t_audio[t_zoom] * 1000, x_audio[t_zoom], "k-", alpha=0.7, label="Original x(t)")
    axes[idx, 0].plot(t_audio[t_zoom] * 1000, y[t_zoom], color="#d62728", alpha=0.8,
                      label=f"Contaminado y(t) ($\\sigma^2={sig2}$)")
    axes[idx, 0].set_title(f"Tempo: x(t) vs. y(t) ($\\sigma^2 = {sig2}$)")
    axes[idx, 0].set_xlabel("Tempo (ms)")
    axes[idx, 0].set_ylabel("Amplitude")
    axes[idx, 0].grid(True)
    axes[idx, 0].legend(loc="upper right")
    
    # Domínio da Frequência
    axes[idx, 1].plot(fft_freqs, fft_y, color="#d62728", alpha=0.7,
                      label=f"Espectro y(t) ($\\sigma^2={sig2}$)")
    axes[idx, 1].plot(fft_freqs, fft_x, color="black", alpha=0.5, label="Espectro Original x(t)")
    axes[idx, 1].axvline(f_hum, color="blue", linestyle="--", alpha=0.8, label="Interf. 100 Hz")
    axes[idx, 1].axvline(f_tone, color="green", linestyle="--", alpha=0.8, label="Interf. 2000 Hz")
    axes[idx, 1].set_title(f"Espectro de Magnitude ($\\sigma^2 = {sig2}$)")
    axes[idx, 1].set_xlabel("Frequência (Hz)")
    axes[idx, 1].set_ylabel("Magnitude (dB)")
    axes[idx, 1].set_ylim(-80, 5)
    axes[idx, 1].grid(True)
    axes[idx, 1].legend(loc="lower left", fontsize=8)

plt.tight_layout()
caminho_q5a = os.path.join(pasta_res, "q5a_sinal_contaminado_espectro.png")
plt.savefig(caminho_q5a, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q5a}")

# Item 5(c): Projeto do sistema de filtragem em cascata de blocos de 2ª ordem
# - Bloco 1: Notch em f1 = 100 Hz (elimina zumbido da rede)
# - Bloco 2: Notch em f2 = 2000 Hz (elimina tom de alta frequência)
# - Bloco 3: Passa-baixas de 2ª ordem em fc = 3400 Hz (atenua ruído branco fora da banda do coro)
r_notch = 0.985
b_n100, a_n100 = proj_notch2(f_hum, fs_audio, r_notch)
b_n2000, a_n2000 = proj_notch2(f_tone, fs_audio, r_notch)
b_lp_audio, a_lp_audio = proj_lp2(3400.0, fs_audio, 0.75)

# Matriz SOS para filtragem numéricamente estável
sos_sistema = np.array([
    np.concatenate([b_n100, a_n100]),
    np.concatenate([b_n2000, a_n2000]),
    np.concatenate([b_lp_audio, a_lp_audio])
])

print("\nSistema de Filtragem em Cascata (3 Seções de 2ª Ordem - SOS):")
print(f"  Seção 1 (Notch 100 Hz):  b = {np.round(b_n100, 4)}, a = {np.round(a_n100, 4)}")
print(f"  Seção 2 (Notch 2000 Hz): b = {np.round(b_n2000, 4)}, a = {np.round(a_n2000, 4)}")
print(f"  Seção 3 (LP 3400 Hz):    b = {np.round(b_lp_audio, 4)}, a = {np.round(a_lp_audio, 4)}")

# Resposta em frequência individual e global
w_audio = np.linspace(0, fs_audio / 2.0, 1500)
w, h_n100 = signal.freqz(b_n100, a_n100, worN=w_audio, fs=fs_audio)
w, h_n2000 = signal.freqz(b_n2000, a_n2000, worN=w_audio, fs=fs_audio)
w, h_lp_aud = signal.freqz(b_lp_audio, a_lp_audio, worN=w_audio, fs=fs_audio)
h_total = h_n100 * h_n2000 * h_lp_aud

fig, (ax_resp, ax_pz) = plt.subplots(1, 2, figsize=(14, 5))
ax_resp.plot(w, 20 * np.log10(np.maximum(np.abs(h_n100), 1e-4)), ":", label="Notch 100 Hz (r=0.985)")
ax_resp.plot(w, 20 * np.log10(np.maximum(np.abs(h_n2000), 1e-4)), "--", label="Notch 2000 Hz (r=0.985)")
ax_resp.plot(w, 20 * np.log10(np.maximum(np.abs(h_lp_aud), 1e-4)), "-.", label="Passa-Baixas 3400 Hz")
ax_resp.plot(w, 20 * np.log10(np.maximum(np.abs(h_total), 1e-4)), "k-", linewidth=1.8, label="Cascata Total H(z)")
ax_resp.set_title("Resposta em Frequência do Sistema Restaurador")
ax_resp.set_xlabel("Frequência (Hz)")
ax_resp.set_ylabel("Magnitude (dB)")
ax_resp.set_ylim(-50, 5)
ax_resp.grid(True)
ax_resp.legend(loc="lower left")

# Polos e zeros combinados
zeros_totais = np.concatenate([np.roots(b_n100), np.roots(b_n2000), np.roots(b_lp_audio)])
polos_totais = np.concatenate([np.roots(a_n100), np.roots(a_n2000), np.roots(a_lp_audio)])
plot_pole_zero(zeros_totais, polos_totais, ax_pz, title="Polos e Zeros da Cascata Restauradora")

plt.tight_layout()
caminho_q5c = os.path.join(pasta_res, "q5c_filtros_recuperacao.png")
plt.savefig(caminho_q5c, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q5c}")

# Item 5(d) e (e): Filtragem do sinal contaminado e avaliação quantitativa
sinais_recuperados = {}
metricas_desempenho = []

pot_x = np.mean(x_audio ** 2)

for sig2 in variancias:
    y = sinais_contaminados[sig2]
    # Filtragem via SOS (cascata numérica estável)
    x_rec = signal.sosfilt(sos_sistema, y)
    sinais_recuperados[sig2] = x_rec
    
    # Métricas Quantitativas
    erro_in = y - x_audio
    erro_out = x_rec - x_audio
    
    mse_in = np.mean(erro_in ** 2)
    mse_out = np.mean(erro_out ** 2)
    
    snr_in = 10 * np.log10(pot_x / mse_in)
    snr_out = 10 * np.log10(pot_x / mse_out)
    delta_snr = snr_out - snr_in
    
    pot_res = mse_out
    
    metricas_desempenho.append({
        "sigma2": sig2,
        "mse_in": mse_in,
        "mse_out": mse_out,
        "snr_in": snr_in,
        "snr_out": snr_out,
        "delta_snr": delta_snr,
        "pot_res": pot_res
    })

print("\nDesempenho Quantitativo do Sistema de Filtragem:")
print(f"{'sigma^2':<10} | {'SNR In (dB)':<12} | {'SNR Out (dB)':<13} | {'Ganho SNR (dB)':<15} | {'MSE In':<12} | {'MSE Out':<12}")
print("-" * 85)
for m in metricas_desempenho:
    print(f"{m['sigma2']:<10.2e} | {m['snr_in']:<12.2f} | {m['snr_out']:<13.2f} | "
          f"{m['delta_snr']:<+15.2f} | {m['mse_in']:<12.4e} | {m['mse_out']:<12.4e}")

# Gráfico comparativo do sinal recuperado x_rec(t)
fig, axes = plt.subplots(3, 2, figsize=(14, 10))
for idx, sig2 in enumerate(variancias):
    y = sinais_contaminados[sig2]
    x_rec = sinais_recuperados[sig2]
    fft_rec = 20 * np.log10(np.maximum(np.abs(np.fft.rfft(x_rec)) / N_audio, 1e-7))
    
    # Tempo (zoom 25 ms)
    t_zoom = (t_audio >= 1.0) & (t_audio <= 1.03)
    axes[idx, 0].plot(t_audio[t_zoom] * 1000, x_audio[t_zoom], "k-", linewidth=1.5, label="Original x(t)")
    axes[idx, 0].plot(t_audio[t_zoom] * 1000, x_rec[t_zoom], color="#1f77b4", linewidth=1.2,
                      label=f"Recuperado x_hat(t) ($\\sigma^2={sig2}$)")
    axes[idx, 0].set_title(f"Tempo: Original vs. Recuperado ($\\sigma^2 = {sig2}$)")
    axes[idx, 0].set_xlabel("Tempo (ms)")
    axes[idx, 0].set_ylabel("Amplitude")
    axes[idx, 0].grid(True)
    axes[idx, 0].legend(loc="upper right")
    
    # Frequência
    axes[idx, 1].plot(fft_freqs, fft_rec, color="#1f77b4", label=f"Espectro x_hat(t) ($\\sigma^2={sig2}$)")
    axes[idx, 1].plot(fft_freqs, fft_x, color="black", alpha=0.4, label="Original x(t)")
    axes[idx, 1].axvline(f_hum, color="red", linestyle=":", alpha=0.5)
    axes[idx, 1].axvline(f_tone, color="red", linestyle=":", alpha=0.5)
    axes[idx, 1].set_title(f"Espectro: Original vs. Recuperado ($\\sigma^2 = {sig2}$)")
    axes[idx, 1].set_xlabel("Frequência (Hz)")
    axes[idx, 1].set_ylabel("Magnitude (dB)")
    axes[idx, 1].set_ylim(-80, 5)
    axes[idx, 1].grid(True)
    axes[idx, 1].legend(loc="lower left", fontsize=8)

plt.tight_layout()
caminho_q5d = os.path.join(pasta_res, "q5d_audio_recuperado_comparacao.png")
plt.savefig(caminho_q5d, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q5d}")

# Item 5(g): Quantização dos coeficientes do filtro de recuperação (b in {2, 4, 8, 16})
# Comparação entre implementação direta do filtro de ordem 6 vs. cascata SOS
bits_audio = [16, 8, 4, 2]

# Filtro completo de ordem 6 (Forma Direta)
b_tot = np.convolve(np.convolve(b_n100, b_n2000), b_lp_audio)
a_tot = np.convolve(np.convolve(a_n100, a_n2000), a_lp_audio)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
ax_mag_dir = axes[0, 0]
ax_mag_sos = axes[0, 1]
ax_snr_comp = axes[1, 0]
ax_pz_audio = axes[1, 1]

snr_audio_dir = []
snr_audio_sos = []

print("\nQuantização de Coeficientes no Filtro de Áudio (sigma^2 = 0.01):")
y_teste = sinais_contaminados[0.01]

for b_bits in bits_audio:
    # 1. Forma Direta
    b_tot_q = quantize_vector(b_tot, b_bits)
    a_tot_q = quantize_vector(a_tot, b_bits)
    if a_tot_q[0] != 0:
        b_tot_q /= a_tot_q[0]; a_tot_q /= a_tot_q[0]
    p_dir_q = np.roots(a_tot_q)
    max_p_dir = np.max(np.abs(p_dir_q)) if len(p_dir_q) > 0 else 0
    estavel_dir = max_p_dir < 1.0
    
    w, h_d_q = signal.freqz(b_tot_q, a_tot_q, worN=w_audio, fs=fs_audio)
    ax_mag_dir.plot(w, 20 * np.log10(np.maximum(np.abs(h_d_q), 1e-4)),
                    label=f"{b_bits} bits ({'Estável' if estavel_dir else 'INSTÁVEL'})",
                    color=cores_bits[b_bits])
    
    if estavel_dir:
        x_rec_d = signal.lfilter(b_tot_q, a_tot_q, y_teste)
        snr_d = 10 * np.log10(pot_x / np.mean((x_rec_d - x_audio) ** 2))
    else:
        snr_d = -np.inf
    snr_audio_dir.append(snr_d)
    
    # 2. Forma Cascata (SOS)
    sos_q = np.zeros_like(sos_sistema)
    for s_idx in range(3):
        b_sec = quantize_vector(sos_sistema[s_idx, :3], b_bits)
        a_sec = quantize_vector(sos_sistema[s_idx, 3:], b_bits)
        if a_sec[0] != 0:
            b_sec /= a_sec[0]; a_sec /= a_sec[0]
        sos_q[s_idx, :3] = b_sec
        sos_q[s_idx, 3:] = a_sec
        
    p_sos_q = np.concatenate([np.roots(sos_q[0, 3:]), np.roots(sos_q[1, 3:]), np.roots(sos_q[2, 3:])])
    max_p_sos = np.max(np.abs(p_sos_q)) if len(p_sos_q) > 0 else 0
    estavel_sos = max_p_sos < 1.0
    
    w, h_s_q = signal.sosfreqz(sos_q, worN=w_audio, fs=fs_audio)
    ax_mag_sos.plot(w, 20 * np.log10(np.maximum(np.abs(h_s_q), 1e-4)),
                    label=f"{b_bits} bits ({'Estável' if estavel_sos else 'INSTÁVEL'})",
                    color=cores_bits[b_bits])
    
    if estavel_sos:
        x_rec_s = signal.sosfilt(sos_q, y_teste)
        snr_s = 10 * np.log10(pot_x / np.mean((x_rec_s - x_audio) ** 2))
    else:
        snr_s = -np.inf
    snr_audio_sos.append(snr_s)
    
    print(f"  b = {b_bits:2d} bits | Direta: SNR = {snr_d:6.2f} dB (|p|={max_p_dir:.4f}) | "
          f"SOS: SNR = {snr_s:6.2f} dB (|p|={max_p_sos:.4f})")

ax_mag_dir.set_title("Filtro Restaurador - Forma Direta Quantizada")
ax_mag_dir.set_xlabel("Frequência (Hz)"); ax_mag_dir.set_ylabel("Magnitude (dB)")
ax_mag_dir.set_ylim(-55, 10); ax_mag_dir.grid(True); ax_mag_dir.legend(loc="lower left", fontsize=8)

ax_mag_sos.set_title("Filtro Restaurador - Cascata SOS Quantizada")
ax_mag_sos.set_xlabel("Frequência (Hz)"); ax_mag_sos.set_ylabel("Magnitude (dB)")
ax_mag_sos.set_ylim(-55, 10); ax_mag_sos.grid(True); ax_mag_sos.legend(loc="lower left", fontsize=8)

# Comparação de SNR recuperada
x_indices = np.arange(len(bits_audio))
width = 0.35
# Truncamento de SNR para plot visual quando instável
snr_d_plot = [max(val, -20) for val in snr_audio_dir]
snr_s_plot = [max(val, -20) for val in snr_audio_sos]
ax_snr_comp.bar(x_indices - width / 2, snr_d_plot, width, label="Forma Direta (Ordem 6)", color="#d62728")
ax_snr_comp.bar(x_indices + width / 2, snr_s_plot, width, label="Cascata SOS (3 Biquads)", color="#1f77b4")
ax_snr_comp.set_xticks(x_indices)
ax_snr_comp.set_xticklabels([f"{b} bits" for b in bits_audio])
ax_snr_comp.set_ylabel("SNR de Saída (dB)")
ax_snr_comp.set_title("Degradação de SNR: Direta vs. Cascata SOS")
ax_snr_comp.grid(True)
ax_snr_comp.legend()

# Polos do SOS de 8 bits vs original
sos_8bits = np.zeros_like(sos_sistema)
for s_idx in range(3):
    b_sec = quantize_vector(sos_sistema[s_idx, :3], 8)
    a_sec = quantize_vector(sos_sistema[s_idx, 3:], 8)
    if a_sec[0] != 0:
        b_sec /= a_sec[0]; a_sec /= a_sec[0]
    sos_8bits[s_idx, :3] = b_sec
    sos_8bits[s_idx, 3:] = a_sec
zeros_8b = np.concatenate([np.roots(sos_8bits[0, :3]), np.roots(sos_8bits[1, :3]), np.roots(sos_8bits[2, :3])])
polos_8b = np.concatenate([np.roots(sos_8bits[0, 3:]), np.roots(sos_8bits[1, 3:]), np.roots(sos_8bits[2, 3:])])
plot_pole_zero(zeros_8b, polos_8b, ax_pz_audio, title="Polos e Zeros do SOS (8 bits)")

plt.tight_layout()
caminho_q5g = os.path.join(pasta_res, "q5g_quantizacao_audio_sos.png")
plt.savefig(caminho_q5g, dpi=300)
plt.close()
print(f"Figura salva: {caminho_q5g}")

print("\nTodos os experimentos da Prática 6 foram executados com sucesso!")
