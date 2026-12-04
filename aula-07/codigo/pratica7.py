# GELE7317 - Processamento de Sinais I
# Aula Prática 7 - Projeto de Filtros IIR
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são desenvolvidos o projeto, a análise de estabilidade e a avaliação
# de sensibilidade numérica de filtros digitais IIR baseados em seções de 2ª ordem:
# 1. Projeto analítico de blocos básicos de 2ª ordem (Passa-baixas, Passa-altas,
#    Passa-faixas e Notch), resposta em magnitude e fase, diagrama de polos e zeros
#    e estudo paramétrico de r sobre seletividade, largura de banda e estabilidade.
# 2. Síntese de filtro passa-faixas (6000 a 8000 Hz) em cascata de blocos de 2ª ordem.
# 3. Síntese de filtro rejeita-faixas (1000 a 4000 Hz) em paralelo de blocos de 2ª ordem.
# 4. Quantização de coeficientes em b in {2, 4, 8, 16, 32} bits (Forma Direta vs.
#    blocos de 2ª ordem) com resposta em frequência e diagramas completos de polos e zeros.
# 5. Análise espectral, restauração em cascata SOS e quantização em b in {2, 4, 8, 16} bits
#    do sinal de áudio handel.wav contaminado por tons senoidais e ruído branco.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal
import soundfile as sf

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

# Configuração de diretórios relativa ao script
script_dir = os.path.dirname(os.path.abspath(__file__))
pasta_base = os.path.abspath(os.path.join(script_dir, ".."))
pasta_dados = os.path.join(pasta_base, "dados")
pasta_res = os.path.join(pasta_base, "resultados")
os.makedirs(pasta_res, exist_ok=True)

plt.rcParams.update({
    "figure.titlesize": 12,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 7.5,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.35
})


# ==============================================================================
# Funções de Projeto de Blocos de 2ª Ordem, Quantização e Visualização
# ==============================================================================

def projetar_lp_2ordem(fc, fs, r):
    """Bloco Passa-Baixas de 2ª ordem com zeros em z = -1 e ganho unitário em DC."""
    theta = 2.0 * np.pi * fc / fs
    b_base = np.array([1.0, 2.0, 1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r ** 2])
    ganho = (1.0 - 2.0 * r * np.cos(theta) + r ** 2) / 4.0
    return ganho * b_base, a


def projetar_hp_2ordem(fc, fs, r):
    """Bloco Passa-Altas de 2ª ordem com zeros em z = +1 e ganho unitário em Nyquist."""
    theta = 2.0 * np.pi * fc / fs
    b_base = np.array([1.0, -2.0, 1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r ** 2])
    ganho = (1.0 + 2.0 * r * np.cos(theta) + r ** 2) / 4.0
    return ganho * b_base, a


def projetar_bp_2ordem(fc, fs, r):
    """Bloco Passa-Faixas (ressonador) de 2ª ordem com zeros em z = +/-1 e ganho unitário em fc."""
    theta = 2.0 * np.pi * fc / fs
    b_base = np.array([1.0, 0.0, -1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r ** 2])
    num_mag = 2.0 * abs(np.sin(theta))
    den_mag = (1.0 - r) * np.sqrt(1.0 - 2.0 * r * np.cos(2.0 * theta) + r ** 2)
    ganho = den_mag / num_mag if num_mag > 1e-12 else (1.0 - r)
    return ganho * b_base, a


def projetar_notch_2ordem(fc, fs, r):
    """Bloco Notch de 2ª ordem com zeros sobre o círculo unitário em e^{+/-j*theta}."""
    theta = 2.0 * np.pi * fc / fs
    b_base = np.array([1.0, -2.0 * np.cos(theta), 1.0])
    a = np.array([1.0, -2.0 * r * np.cos(theta), r ** 2])
    den_dc = 1.0 - 2.0 * r * np.cos(theta) + r ** 2
    num_dc = 2.0 - 2.0 * np.cos(theta)
    ganho = den_dc / num_dc if num_dc > 1e-12 else (1.0 + r ** 2) / 2.0
    return ganho * b_base, a


def quantizar_vetor_ponto_fixo(vetor, bits):
    """Quantiza coeficientes em ponto fixo com sinal (b bits) normalizado pelo valor de pico."""
    arr = np.array(vetor, dtype=float)
    if bits >= 32:
        return arr.copy()
    v_max = np.max(np.abs(arr))
    if v_max == 0.0:
        return arr.copy()
    niveis = (2 ** (bits - 1)) - 1
    if niveis <= 0:
        return arr.copy()
    return np.round((arr / v_max) * niveis) / niveis * v_max


def raizes_seguras(polinomio):
    """Calcula raízes removendo eventuais coeficientes líderes nulos após quantização severa."""
    p = np.trim_zeros(np.asarray(polinomio, dtype=float), "f")
    if len(p) <= 1:
        return np.array([], dtype=complex)
    return np.roots(p)


def plotar_diagrama_pz(zeros, polos, ax, titulo="Polos e Zeros", zeros_orig=None, polos_orig=None):
    """Plota o diagrama de polos e zeros no plano z destacando raízes instáveis (|p| >= 1)."""
    ang = np.linspace(0.0, 2.0 * np.pi, 240)
    ax.plot(np.cos(ang), np.sin(ang), "k--", linewidth=1.0, alpha=0.55, label="|z|=1")
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.8, alpha=0.5)

    if zeros_orig is not None and len(zeros_orig) > 0:
        ax.plot(np.real(zeros_orig), np.imag(zeros_orig), "o", markersize=5.5,
                markerfacecolor="none", markeredgecolor="lightgray", markeredgewidth=1.2, label="Z orig.")
    if polos_orig is not None and len(polos_orig) > 0:
        ax.plot(np.real(polos_orig), np.imag(polos_orig), "x", markersize=5.5,
                color="lightgray", markeredgewidth=1.2, label="P orig.")

    if len(zeros) > 0:
        ax.plot(np.real(zeros), np.imag(zeros), "o", markersize=6.5,
                markerfacecolor="none", markeredgecolor="#1f77b4", markeredgewidth=1.6, label="Zeros")
    if len(polos) > 0:
        instaveis = np.abs(polos) >= 1.0 - 1e-9
        estaveis = ~instaveis
        if np.any(estaveis):
            ax.plot(np.real(polos[estaveis]), np.imag(polos[estaveis]), "x", markersize=6.8,
                    color="#2ca02c" if polos_orig is not None else "#d62728",
                    markeredgewidth=1.8, label="Polos estáveis" if polos_orig is not None else "Polos")
        if np.any(instaveis):
            ax.plot(np.real(polos[instaveis]), np.imag(polos[instaveis]), "X", markersize=8.0,
                    color="#d62728", markeredgewidth=1.8, label="Polos INSTÁVEIS")

    todos = [np.array([1.15 + 0j])]
    if len(zeros) > 0:
        todos.append(zeros[np.isfinite(zeros)])
    if len(polos) > 0:
        todos.append(polos[np.isfinite(polos)])
    concat = np.concatenate(todos)
    lim = float(np.clip(max(1.22, np.max(np.abs(concat)) * 1.15), 1.22, 2.6))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(titulo, fontsize=9)
    ax.set_xlabel("Re(z)")
    ax.set_ylabel("Im(z)")
    ax.grid(True)
    ax.legend(loc="upper right", fontsize=6.8, framealpha=0.85)


# ==============================================================================
# Questão 1: Blocos Componentes Básicos de 2ª Ordem (fs = 20000 Hz)
# ==============================================================================
print("=" * 72)
print("Questão 1: Blocos Componentes Básicos de 2ª Ordem (fs = 20000 Hz)")
print("=" * 72)

fs_proj = 20000.0
f_grid = np.linspace(0.0, fs_proj / 2.0, 2000)

especificacoes_q1 = [
    ("(a) Passa-baixas (fc = 1000 Hz)", projetar_lp_2ordem, 1000.0),
    ("(b) Passa-altas (fc = 2000 Hz)", projetar_hp_2ordem, 2000.0),
    ("(c) Passa-faixas (fc = 7000 Hz)", projetar_bp_2ordem, 7000.0),
    ("(d) Notch (fc = 3000 Hz)", projetar_notch_2ordem, 3000.0),
]

r_padrao = 0.90
fig1a, axs1a = plt.subplots(4, 3, figsize=(15, 14))

for idx, (nome, func_proj, fc_alvo) in enumerate(especificacoes_q1):
    b_f, a_f = func_proj(fc_alvo, fs_proj, r_padrao)
    _, h_f = signal.freqz(b_f, a_f, worN=f_grid, fs=fs_proj)
    z_f, p_f = raizes_seguras(b_f), raizes_seguras(a_f)

    bw_aprox = (fs_proj / np.pi) * (1.0 - r_padrao)
    print(f"\n{nome} [r = {r_padrao}]:")
    print(f"  H(z): b = {np.round(b_f, 6)}, a = {np.round(a_f, 6)}")
    print(f"  Polos: {np.round(p_f, 4)} (|p| = {np.abs(p_f[0]):.4f}) | Zeros: {np.round(z_f, 4)}")
    print(f"  BW_3dB aprox = {bw_aprox:.1f} Hz | Fator Q aprox = {fc_alvo / bw_aprox:.2f}")

    # Coluna 0: Magnitude (dB)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_f), 1e-5))
    axs1a[idx, 0].plot(f_grid, mag_db, color="#1f77b4", label=f"r = {r_padrao}")
    axs1a[idx, 0].axvline(fc_alvo, color="#d62728", linestyle="--", alpha=0.75, label=f"fc = {fc_alvo:.0f} Hz")
    axs1a[idx, 0].axhline(-3.0, color="gray", linestyle=":", alpha=0.6, label="-3 dB")
    axs1a[idx, 0].set_ylim(-65, 10)
    axs1a[idx, 0].set_title(f"{nome} — Magnitude")
    axs1a[idx, 0].set_xlabel("Frequência (Hz)")
    axs1a[idx, 0].set_ylabel("Magnitude (dB)")
    axs1a[idx, 0].grid(True)
    axs1a[idx, 0].legend(loc="lower right")

    # Coluna 1: Fase Desembrulhada (rad)
    fase_rad = np.unwrap(np.angle(h_f))
    axs1a[idx, 1].plot(f_grid, fase_rad, color="#9467bd")
    axs1a[idx, 1].axvline(fc_alvo, color="#d62728", linestyle="--", alpha=0.75)
    axs1a[idx, 1].set_title(f"{nome} — Fase Desembrulhada")
    axs1a[idx, 1].set_xlabel("Frequência (Hz)")
    axs1a[idx, 1].set_ylabel("Fase (rad)")
    axs1a[idx, 1].grid(True)

    # Coluna 2: Polos e Zeros
    plotar_diagrama_pz(z_f, p_f, axs1a[idx, 2], titulo=f"{nome} — Polos e Zeros")

fig1a.tight_layout()
fig1a.savefig(os.path.join(pasta_res, "q1_biquads_respostas_polos.png"), dpi=300)
plt.close(fig1a)

# Investigação da variação de r in {0.70, 0.85, 0.95, 0.99} sobre seletividade, BW e trajetória dos polos
r_lista = [0.70, 0.85, 0.95, 0.99]
cores_r = ["#2ca02c", "#ff7f0e", "#1f77b4", "#d62728"]

fig1b, axs1b = plt.subplots(2, 3, figsize=(16, 9))
eixos_mag_r = [axs1b[0, 0], axs1b[0, 1], axs1b[1, 0], axs1b[1, 1]]

for idx, (nome, func_proj, fc_alvo) in enumerate(especificacoes_q1):
    ax_m = eixos_mag_r[idx]
    for r_val, cor_r in zip(r_lista, cores_r):
        b_r, a_r = func_proj(fc_alvo, fs_proj, r_val)
        _, h_r = signal.freqz(b_r, a_r, worN=f_grid, fs=fs_proj)
        bw_r = (fs_proj / np.pi) * (1.0 - r_val)
        ax_m.plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_r), 1e-5)),
                  color=cor_r, label=f"r={r_val} (BW≈{bw_r:.0f} Hz)")
    ax_m.axvline(fc_alvo, color="black", linestyle=":", alpha=0.6)
    ax_m.set_ylim(-60, 8)
    ax_m.set_title(f"Variação de r — {nome}")
    ax_m.set_xlabel("Frequência (Hz)")
    ax_m.set_ylabel("Magnitude (dB)")
    ax_m.grid(True)
    ax_m.legend(loc="lower right")

# Coluna direita de fig1b: Trajetória radial dos polos p = r e^{+/-j*theta} e resposta temporal (amortecimento)
ax_traj = axs1b[0, 2]
ang_c = np.linspace(0, 2 * np.pi, 240)
ax_traj.plot(np.cos(ang_c), np.sin(ang_c), "k--", alpha=0.6, label="|z|=1 (Limite BIBO)")
for r_val, cor_r in zip(r_lista + [1.03], cores_r + ["magenta"]):
    theta_ex = 2.0 * np.pi * 3000.0 / fs_proj
    polos_r = np.array([r_val * np.exp(1j * theta_ex), r_val * np.exp(-1j * theta_ex)])
    est_txt = "INSTÁVEL" if r_val >= 1.0 else "Estável"
    ax_traj.plot(np.real(polos_r), np.imag(polos_r), "X" if r_val >= 1.0 else "x",
                 color=cor_r, markersize=7.5, markeredgewidth=1.8, label=f"r={r_val} ({est_txt})")
ax_traj.axhline(0, color="gray", linestyle=":", alpha=0.5)
ax_traj.axvline(0, color="gray", linestyle=":", alpha=0.5)
ax_traj.set_xlim(-1.2, 1.2); ax_traj.set_ylim(-1.2, 1.2); ax_traj.set_aspect("equal")
ax_traj.set_title("Trajetória dos Polos com r (fc = 3000 Hz)")
ax_traj.set_xlabel("Re(z)"); ax_traj.set_ylabel("Im(z)"); ax_traj.grid(True)
ax_traj.legend(loc="lower left", fontsize=7)

ax_imp_r = axs1b[1, 2]
imp_x = np.zeros(120); imp_x[0] = 1.0
for r_val, cor_r in zip([0.70, 0.90, 0.98], ["#2ca02c", "#1f77b4", "#d62728"]):
    b_r, a_r = projetar_bp_2ordem(7000.0, fs_proj, r_val)
    h_imp = signal.lfilter(b_r, a_r, imp_x)
    ax_imp_r.plot(np.arange(120), h_imp, color=cor_r, alpha=0.85, label=f"r={r_val} (τ≈{-1/np.log(r_val):.1f} am.)")
ax_imp_r.set_title("Resposta ao Impulso vs. r (Amortecimento r^n)")
ax_imp_r.set_xlabel("Amostra n"); ax_imp_r.set_ylabel("h[n]"); ax_imp_r.grid(True); ax_imp_r.legend()

fig1b.tight_layout()
fig1b.savefig(os.path.join(pasta_res, "q1_efeito_r_seletividade.png"), dpi=300)
plt.close(fig1b)


# ==============================================================================
# Questão 2: Passa-Faixas (fc1 = 6000 Hz, fc2 = 8000 Hz) em Cascata
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 2: Filtro Passa-Faixas (6000 a 8000 Hz) em Cascata de 2ª Ordem")
print("=" * 72)

fc1_q2, fc2_q2, r_q2 = 6000.0, 8000.0, 0.90
b_hp2, a_hp2 = projetar_hp_2ordem(fc1_q2, fs_proj, r_q2)
b_lp2, a_lp2 = projetar_lp_2ordem(fc2_q2, fs_proj, r_q2)

b_casc_raw = np.convolve(b_hp2, b_lp2)
a_casc = np.convolve(a_hp2, a_lp2)
_, h_casc_raw = signal.freqz(b_casc_raw, a_casc, worN=f_grid, fs=fs_proj)
ganho_pico_q2 = float(np.max(np.abs(h_casc_raw)))
b_casc = b_casc_raw / ganho_pico_q2
# Incorpora fator de escala simetricamente nos dois blocos da cascata para equivalência exata
b_hp2_norm = b_hp2 / np.sqrt(ganho_pico_q2)
b_lp2_norm = b_lp2 / np.sqrt(ganho_pico_q2)

_, h_casc = signal.freqz(b_casc, a_casc, worN=f_grid, fs=fs_proj)
z_casc, p_casc = raizes_seguras(b_casc), raizes_seguras(a_casc)

b_bp_q1, a_bp_q1 = projetar_bp_2ordem(7000.0, fs_proj, r_q2)
_, h_bp_q1 = signal.freqz(b_bp_q1, a_bp_q1, worN=f_grid, fs=fs_proj)

print(f"Cascata 4ª ordem: b = {np.round(b_casc, 6)}, a = {np.round(a_casc, 6)}")

fig2, (ax2_m, ax2_p, ax2_pz) = plt.subplots(1, 3, figsize=(16, 4.8))
ax2_m.plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_casc), 1e-5)), color="#1f77b4",
           label="Cascata 4ª Ordem: HP(6 kHz) × LP(8 kHz)")
ax2_m.plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_bp_q1), 1e-5)), "--", color="#ff7f0e",
           label="Ressonador 2ª Ordem Q1(c) (fc = 7 kHz)")
ax2_m.axvspan(fc1_q2, fc2_q2, color="#2ca02c", alpha=0.14, label="Faixa Alvo [6, 8] kHz")
ax2_m.set_ylim(-65, 5)
ax2_m.set_title("Magnitude: Cascata de 2ª Ordem vs. Q1(c)")
ax2_m.set_xlabel("Frequência (Hz)"); ax2_m.set_ylabel("Magnitude (dB)")
ax2_m.grid(True); ax2_m.legend(loc="lower center")

ax2_p.plot(f_grid, np.unwrap(np.angle(h_casc)), color="#1f77b4", label="Cascata 4ª Ordem")
ax2_p.plot(f_grid, np.unwrap(np.angle(h_bp_q1)), "--", color="#ff7f0e", label="Ressonador Q1(c)")
ax2_p.set_title("Resposta de Fase Desembrulhada")
ax2_p.set_xlabel("Frequência (Hz)"); ax2_p.set_ylabel("Fase (rad)")
ax2_p.grid(True); ax2_p.legend()

plotar_diagrama_pz(z_casc, p_casc, ax2_pz, titulo="Polos e Zeros — Passa-Faixas em Cascata")
fig2.tight_layout()
fig2.savefig(os.path.join(pasta_res, "q2_passa_faixas_cascata.png"), dpi=300)
plt.close(fig2)


# ==============================================================================
# Questão 3: Rejeita-Faixas (fc1 = 1000 Hz, fc2 = 4000 Hz) em Paralelo
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 3: Filtro Rejeita-Faixas (1000 a 4000 Hz) em Paralelo de 2ª Ordem")
print("=" * 72)

fc1_q3, fc2_q3, r_q3 = 1000.0, 4000.0, 0.90
b_lp3, a_lp3 = projetar_lp_2ordem(fc1_q3, fs_proj, r_q3)
b_hp3, a_hp3 = projetar_hp_2ordem(fc2_q3, fs_proj, r_q3)

b_par_raw = np.convolve(b_lp3, a_hp3) + np.convolve(b_hp3, a_lp3)
a_par = np.convolve(a_lp3, a_hp3)
_, h_par_raw = signal.freqz(b_par_raw, a_par, worN=f_grid, fs=fs_proj)
ganho_dc_q3 = float(np.abs(h_par_raw[0]))
b_par = b_par_raw / ganho_dc_q3
b_lp3_norm = b_lp3 / ganho_dc_q3
b_hp3_norm = b_hp3 / ganho_dc_q3

_, h_par = signal.freqz(b_par, a_par, worN=f_grid, fs=fs_proj)
z_par, p_par = raizes_seguras(b_par), raizes_seguras(a_par)

b_nt_q1, a_nt_q1 = projetar_notch_2ordem(3000.0, fs_proj, r_q3)
_, h_nt_q1 = signal.freqz(b_nt_q1, a_nt_q1, worN=f_grid, fs=fs_proj)

print(f"Paralelo 4ª ordem: b = {np.round(b_par, 6)}, a = {np.round(a_par, 6)}")

fig3, (ax3_m, ax3_p, ax3_pz) = plt.subplots(1, 3, figsize=(16, 4.8))
ax3_m.plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_par), 1e-5)), color="#2ca02c",
           label="Paralelo 4ª Ordem: LP(1 kHz) + HP(4 kHz)")
ax3_m.plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_nt_q1), 1e-5)), "--", color="#d62728",
           label="Notch 2ª Ordem Q1(d) (fc = 3 kHz)")
ax3_m.axvspan(fc1_q3, fc2_q3, color="#d62728", alpha=0.12, label="Faixa Rejeitada [1, 4] kHz")
ax3_m.set_ylim(-65, 5)
ax3_m.set_title("Magnitude: Paralelo de 2ª Ordem vs. Notch Q1(d)")
ax3_m.set_xlabel("Frequência (Hz)"); ax3_m.set_ylabel("Magnitude (dB)")
ax3_m.grid(True); ax3_m.legend(loc="lower right")

ax3_p.plot(f_grid, np.unwrap(np.angle(h_par)), color="#2ca02c", label="Paralelo 4ª Ordem")
ax3_p.plot(f_grid, np.unwrap(np.angle(h_nt_q1)), "--", color="#d62728", label="Notch Q1(d)")
ax3_p.set_title("Resposta de Fase Desembrulhada")
ax3_p.set_xlabel("Frequência (Hz)"); ax3_p.set_ylabel("Fase (rad)")
ax3_p.grid(True); ax3_p.legend()

plotar_diagrama_pz(z_par, p_par, ax3_pz, titulo="Polos e Zeros — Rejeita-Faixas em Paralelo")
fig3.tight_layout()
fig3.savefig(os.path.join(pasta_res, "q3_rejeita_faixas_paralelo.png"), dpi=300)
plt.close(fig3)


# ==============================================================================
# Questão 4: Quantização b in {2, 4, 8, 16, 32} bits (Q2 e Q3: Direta vs. Blocos)
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 4: Quantização de Coeficientes b in {2, 4, 8, 16, 32} bits (Q2 e Q3)")
print("=" * 72)

bits_q4 = [32, 16, 8, 4, 2]
cores_bits = {32: "black", 16: "#1f77b4", 8: "#2ca02c", 4: "#ff7f0e", 2: "#d62728"}

fig4_freq, axs4_f = plt.subplots(2, 2, figsize=(14, 9.5))
fig4_pz, axs4_pz = plt.subplots(4, 5, figsize=(18, 14))

# Referências originais float64
axs4_f[0, 0].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_casc), 1e-5)), "k:", linewidth=1.8, label="Original (float64)")
axs4_f[0, 1].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_casc), 1e-5)), "k:", linewidth=1.8, label="Original (float64)")
axs4_f[1, 0].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_par), 1e-5)), "k:", linewidth=1.8, label="Original (float64)")
axs4_f[1, 1].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(h_par), 1e-5)), "k:", linewidth=1.8, label="Original (float64)")

print("Resumo de Estabilidade |p|_max na Questão 4:")
print(f"{'Bits':<5} | {'Q2 Direta':<18} | {'Q2 Cascata':<18} | {'Q3 Direta':<18} | {'Q3 Paralelo':<18}")
print("-" * 86)

for col_b, b_bits in enumerate(bits_q4):
    # --- Q2 Forma Direta ---
    bd2 = quantizar_vetor_ponto_fixo(b_casc, b_bits)
    ad2 = quantizar_vetor_ponto_fixo(a_casc, b_bits)
    if ad2[0] != 0.0:
        bd2 /= ad2[0]; ad2 /= ad2[0]
    zd2, pd2 = raizes_seguras(bd2), raizes_seguras(ad2)
    mp_d2 = float(np.max(np.abs(pd2))) if len(pd2) > 0 else 0.0
    est_d2 = mp_d2 < 1.0 - 1e-9
    _, hd2 = signal.freqz(bd2, ad2, worN=f_grid, fs=fs_proj)
    axs4_f[0, 0].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(hd2), 1e-5)), color=cores_bits[b_bits],
                      linestyle="-" if est_d2 else "--",
                      label=f"{b_bits}b ({'OK' if est_d2 else 'INSTÁVEL'}, |p|={mp_d2:.3f})")
    plotar_diagrama_pz(zd2, pd2, axs4_pz[0, col_b],
                       titulo=f"Q2 Direta — {b_bits}b ({'OK' if est_d2 else 'INST.'})",
                       zeros_orig=z_casc, polos_orig=p_casc)

    # --- Q2 Blocos em Cascata ---
    bhp_q = quantizar_vetor_ponto_fixo(b_hp2_norm, b_bits)
    ahp_q = quantizar_vetor_ponto_fixo(a_hp2, b_bits)
    blp_q = quantizar_vetor_ponto_fixo(b_lp2_norm, b_bits)
    alp_q = quantizar_vetor_ponto_fixo(a_lp2, b_bits)
    if ahp_q[0] != 0.0:
        bhp_q /= ahp_q[0]; ahp_q /= ahp_q[0]
    if alp_q[0] != 0.0:
        blp_q /= alp_q[0]; alp_q /= alp_q[0]
    zc2 = np.concatenate([raizes_seguras(bhp_q), raizes_seguras(blp_q)])
    pc2 = np.concatenate([raizes_seguras(ahp_q), raizes_seguras(alp_q)])
    mp_c2 = float(np.max(np.abs(pc2))) if len(pc2) > 0 else 0.0
    est_c2 = mp_c2 < 1.0 - 1e-9
    _, h_hp_q = signal.freqz(bhp_q, ahp_q, worN=f_grid, fs=fs_proj)
    _, h_lp_q = signal.freqz(blp_q, alp_q, worN=f_grid, fs=fs_proj)
    hc2 = h_hp_q * h_lp_q
    axs4_f[0, 1].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(hc2), 1e-5)), color=cores_bits[b_bits],
                      linestyle="-" if est_c2 else "--",
                      label=f"{b_bits}b ({'OK' if est_c2 else 'INSTÁVEL'}, |p|={mp_c2:.3f})")
    plotar_diagrama_pz(zc2, pc2, axs4_pz[1, col_b],
                       titulo=f"Q2 Cascata — {b_bits}b ({'OK' if est_c2 else 'INST.'})",
                       zeros_orig=z_casc, polos_orig=p_casc)

    # --- Q3 Forma Direta ---
    bd3 = quantizar_vetor_ponto_fixo(b_par, b_bits)
    ad3 = quantizar_vetor_ponto_fixo(a_par, b_bits)
    if ad3[0] != 0.0:
        bd3 /= ad3[0]; ad3 /= ad3[0]
    zd3, pd3 = raizes_seguras(bd3), raizes_seguras(ad3)
    mp_d3 = float(np.max(np.abs(pd3))) if len(pd3) > 0 else 0.0
    est_d3 = mp_d3 < 1.0 - 1e-9
    _, hd3 = signal.freqz(bd3, ad3, worN=f_grid, fs=fs_proj)
    axs4_f[1, 0].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(hd3), 1e-5)), color=cores_bits[b_bits],
                      linestyle="-" if est_d3 else "--",
                      label=f"{b_bits}b ({'OK' if est_d3 else 'INSTÁVEL'}, |p|={mp_d3:.3f})")
    plotar_diagrama_pz(zd3, pd3, axs4_pz[2, col_b],
                       titulo=f"Q3 Direta — {b_bits}b ({'OK' if est_d3 else 'INST.'})",
                       zeros_orig=z_par, polos_orig=p_par)

    # --- Q3 Blocos em Paralelo ---
    blp3_q = quantizar_vetor_ponto_fixo(b_lp3_norm, b_bits)
    alp3_q = quantizar_vetor_ponto_fixo(a_lp3, b_bits)
    bhp3_q = quantizar_vetor_ponto_fixo(b_hp3_norm, b_bits)
    ahp3_q = quantizar_vetor_ponto_fixo(a_hp3, b_bits)
    if alp3_q[0] != 0.0:
        blp3_q /= alp3_q[0]; alp3_q /= alp3_q[0]
    if ahp3_q[0] != 0.0:
        bhp3_q /= ahp3_q[0]; ahp3_q /= ahp3_q[0]
    b_par_q_eq = np.convolve(blp3_q, ahp3_q) + np.convolve(bhp3_q, alp3_q)
    zp3 = raizes_seguras(b_par_q_eq)
    pp3 = np.concatenate([raizes_seguras(alp3_q), raizes_seguras(ahp3_q)])
    mp_p3 = float(np.max(np.abs(pp3))) if len(pp3) > 0 else 0.0
    est_p3 = mp_p3 < 1.0 - 1e-9
    _, h_lp3_q = signal.freqz(blp3_q, alp3_q, worN=f_grid, fs=fs_proj)
    _, h_hp3_q = signal.freqz(bhp3_q, ahp3_q, worN=f_grid, fs=fs_proj)
    hp3 = h_lp3_q + h_hp3_q
    axs4_f[1, 1].plot(f_grid, 20.0 * np.log10(np.maximum(np.abs(hp3), 1e-5)), color=cores_bits[b_bits],
                      linestyle="-" if est_p3 else "--",
                      label=f"{b_bits}b ({'OK' if est_p3 else 'INSTÁVEL'}, |p|={mp_p3:.3f})")
    plotar_diagrama_pz(zp3, pp3, axs4_pz[3, col_b],
                       titulo=f"Q3 Paralelo — {b_bits}b ({'OK' if est_p3 else 'INST.'})",
                       zeros_orig=z_par, polos_orig=p_par)

    s1 = f"{mp_d2:.4f} ({'OK' if est_d2 else 'INST.'})"
    s2 = f"{mp_c2:.4f} ({'OK' if est_c2 else 'INST.'})"
    s3 = f"{mp_d3:.4f} ({'OK' if est_d3 else 'INST.'})"
    s4 = f"{mp_p3:.4f} ({'OK' if est_p3 else 'INST.'})"
    print(f"{b_bits:<5d} | {s1:<18} | {s2:<18} | {s3:<18} | {s4:<18}")

titulos_q4f = [
    ("Q2 Passa-Faixas — Quantização no Filtro Resultante (Forma Direta)", "lower center"),
    ("Q2 Passa-Faixas — Quantização em Cada Bloco (Cascata SOS)", "lower center"),
    ("Q3 Rejeita-Faixas — Quantização no Filtro Resultante (Forma Direta)", "lower right"),
    ("Q3 Rejeita-Faixas — Quantização em Cada Bloco (Paralelo SOS)", "lower right"),
]
for ax_i, (tit_i, loc_i) in zip(axs4_f.ravel(), titulos_q4f):
    ax_i.set_title(tit_i)
    ax_i.set_xlabel("Frequência (Hz)"); ax_i.set_ylabel("Magnitude (dB)")
    ax_i.set_ylim(-68, 12); ax_i.grid(True); ax_i.legend(loc=loc_i, fontsize=7.5)

fig4_freq.tight_layout()
fig4_freq.savefig(os.path.join(pasta_res, "q4_quantizacao_direta_vs_sos.png"), dpi=300)
plt.close(fig4_freq)

fig4_pz.tight_layout()
fig4_pz.savefig(os.path.join(pasta_res, "q4_quantizacao_polos_zeros.png"), dpi=300)
plt.close(fig4_pz)


# ==============================================================================
# Questão 5: Filtragem e Recuperação de Áudio Real (handel.wav) em Cascata IIR
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 5: Análise, Restauração IIR em Cascata e Quantização (handel.wav)")
print("=" * 72)

x_audio, fs_audio = sf.read(os.path.join(pasta_dados, "handel.wav"))
x_audio = x_audio.astype(float)
n_audio = len(x_audio)
t_audio = np.arange(n_audio) / fs_audio
pot_x = float(np.mean(x_audio ** 2))

f_hum, f_tone = 100.0, 2000.0
interf_tonal = 0.05 * np.cos(200.0 * np.pi * t_audio) + 0.075 * np.sin(4000.0 * np.pi * t_audio)

variancias_q5 = [0.01, 0.1, 1.0]
np.random.seed(42)  # Semente idêntica para consistência exata com a Aula Prática 8 (FIR)
sinais_contaminados = {}
for sig2 in variancias_q5:
    sinais_contaminados[sig2] = x_audio + interf_tonal + np.random.normal(0.0, np.sqrt(sig2), n_audio)

# 5(a) Comparação x(t) e y(t) no tempo (sinal completo + zoom) e na frequência
freqs_rfft = np.fft.rfftfreq(n_audio, d=1.0 / fs_audio)
esp_x_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(x_audio)) / n_audio, 1e-7))

fig5a, axs5a = plt.subplots(3, 3, figsize=(16, 10.5))
z_mask = (t_audio >= 1.00) & (t_audio <= 1.03)

for idx_s, sig2 in enumerate(variancias_q5):
    y_s = sinais_contaminados[sig2]
    esp_y_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(y_s)) / n_audio, 1e-7))

    axs5a[idx_s, 0].plot(t_audio, y_s, color="#ff9896", alpha=0.65, label=f"y(t) ($\\sigma^2={sig2}$)")
    axs5a[idx_s, 0].plot(t_audio, x_audio, color="black", alpha=0.75, linewidth=0.8, label="x(t) original")
    axs5a[idx_s, 0].set_title(f"Sinal Completo no Tempo ($\\sigma^2 = {sig2}$)")
    axs5a[idx_s, 0].set_xlabel("Tempo (s)"); axs5a[idx_s, 0].set_ylabel("Amplitude")
    axs5a[idx_s, 0].grid(True); axs5a[idx_s, 0].legend(loc="upper right")

    axs5a[idx_s, 1].plot(t_audio[z_mask] * 1000.0, y_s[z_mask], color="#d62728", alpha=0.75, label="y(t)")
    axs5a[idx_s, 1].plot(t_audio[z_mask] * 1000.0, x_audio[z_mask], "k-", linewidth=1.4, label="x(t)")
    axs5a[idx_s, 1].set_title(f"Zoom Temporal 30 ms ($\\sigma^2 = {sig2}$)")
    axs5a[idx_s, 1].set_xlabel("Tempo (ms)"); axs5a[idx_s, 1].set_ylabel("Amplitude")
    axs5a[idx_s, 1].grid(True); axs5a[idx_s, 1].legend(loc="upper right")

    axs5a[idx_s, 2].plot(freqs_rfft, esp_y_db, color="#d62728", alpha=0.7, label="Contaminado y(t)")
    axs5a[idx_s, 2].plot(freqs_rfft, esp_x_db, color="black", alpha=0.55, label="Original x(t)")
    axs5a[idx_s, 2].axvline(f_hum, color="#1f77b4", linestyle="--", label="Tom 100 Hz")
    axs5a[idx_s, 2].axvline(f_tone, color="#2ca02c", linestyle="--", label="Tom 2000 Hz")
    axs5a[idx_s, 2].set_ylim(-85, 5)
    axs5a[idx_s, 2].set_title(f"Espectro de Magnitude ($\\sigma^2 = {sig2}$)")
    axs5a[idx_s, 2].set_xlabel("Frequência (Hz)"); axs5a[idx_s, 2].set_ylabel("Magnitude (dB)")
    axs5a[idx_s, 2].grid(True); axs5a[idx_s, 2].legend(loc="lower left", fontsize=7)

fig5a.tight_layout()
fig5a.savefig(os.path.join(pasta_res, "q5a_sinal_contaminado_espectro.png"), dpi=300)
plt.close(fig5a)

# 5(b) Análise espectral dedicada: energia acumulada do coro vs. raias tonais e piso de ruído branco
fig5b, (ax5b_psd, ax5b_cum) = plt.subplots(1, 2, figsize=(14, 4.8))
f_welch, psd_x = signal.welch(x_audio, fs=fs_audio, nperseg=2048)
_, psd_y001 = signal.welch(sinais_contaminados[0.01], fs=fs_audio, nperseg=2048)
ax5b_psd.semilogy(f_welch, psd_y001, color="#d62728", alpha=0.8, label="PSD Contaminado ($\\sigma^2=0.01$)")
ax5b_psd.semilogy(f_welch, psd_x, color="black", alpha=0.85, label="PSD Original handel.wav")
ax5b_psd.axvline(100.0, color="#1f77b4", linestyle="--", label="Raias estreitas -> Filtros Notch (100 e 2000 Hz)")
ax5b_psd.axvline(2000.0, color="#1f77b4", linestyle="--")
ax5b_psd.axvspan(3400.0, fs_audio / 2.0, color="orange", alpha=0.2, label="Acima de 3.4 kHz -> Filtro Passa-Baixas")
ax5b_psd.set_title("Densidade Espectral de Potência (Welch) e Estratégia de Filtragem")
ax5b_psd.set_xlabel("Frequência (Hz)"); ax5b_psd.set_ylabel("PSD ($V^2$/Hz)")
ax5b_psd.grid(True, which="both"); ax5b_psd.legend(fontsize=7.5)

ener_espectral_x = np.abs(np.fft.rfft(x_audio)) ** 2
ener_cum_pct = np.cumsum(ener_espectral_x) / np.sum(ener_espectral_x) * 100.0
ax5b_cum.plot(freqs_rfft, ener_cum_pct, color="#1f77b4", linewidth=1.8)
ax5b_cum.axvline(3400.0, color="#d62728", linestyle="--", label="Corte LP = 3400 Hz (>99.5% da energia vocal)")
ax5b_cum.axhline(99.5, color="gray", linestyle=":")
ax5b_cum.set_title("Distribuição Acumulada de Energia de handel.wav")
ax5b_cum.set_xlabel("Frequência (Hz)"); ax5b_cum.set_ylabel("Energia Acumulada (%)")
ax5b_cum.grid(True); ax5b_cum.legend(loc="lower right")

fig5b.tight_layout()
fig5b.savefig(os.path.join(pasta_res, "q5b_analise_espectral_interferencias.png"), dpi=300)
plt.close(fig5b)

# 5(c) Projeto em cascata SOS mostrando CADA filtro individual (H_k(z), PZ, Magnitude e Fase) + Cascata Total
r_notch_aud = 0.985
b_n100, a_n100 = projetar_notch_2ordem(f_hum, fs_audio, r_notch_aud)
b_n2000, a_n2000 = projetar_notch_2ordem(f_tone, fs_audio, r_notch_aud)
b_lp_aud, a_lp_aud = projetar_lp_2ordem(3400.0, fs_audio, 0.75)

sos_sistema = np.array([
    np.concatenate([b_n100, a_n100]),
    np.concatenate([b_n2000, a_n2000]),
    np.concatenate([b_lp_aud, a_lp_aud]),
])

secoes_info = [
    ("Seção 1: Notch 100 Hz (r=0.985)", b_n100, a_n100, "#1f77b4"),
    ("Seção 2: Notch 2000 Hz (r=0.985)", b_n2000, a_n2000, "#2ca02c"),
    ("Seção 3: Passa-Baixas 3400 Hz (r=0.75)", b_lp_aud, a_lp_aud, "#ff7f0e"),
]

print("\nFunções de Transferência Individuais da Cascata SOS:")
for tit_s, bs, as_, _ in secoes_info:
    print(f"  {tit_s}:")
    print(f"    b = {np.round(bs, 6)}, a = {np.round(as_, 6)}")

f_aud_grid = np.linspace(0.0, fs_audio / 2.0, 2000)
fig5c = plt.figure(figsize=(16, 11.5))
gs5c = fig5c.add_gridspec(3, 4)

for idx_sec, (tit_s, bs, as_, cor_s) in enumerate(secoes_info):
    _, hs = signal.freqz(bs, as_, worN=f_aud_grid, fs=fs_audio)
    zs, ps = raizes_seguras(bs), raizes_seguras(as_)

    ax_m = fig5c.add_subplot(gs5c[idx_sec, 0])
    ax_m.plot(f_aud_grid, 20.0 * np.log10(np.maximum(np.abs(hs), 1e-4)), color=cor_s)
    ax_m.set_ylim(-55, 5)
    ax_m.set_title(f"Magnitude — {tit_s}")
    ax_m.set_xlabel("Frequência (Hz)"); ax_m.set_ylabel("dB"); ax_m.grid(True)

    ax_ph = fig5c.add_subplot(gs5c[idx_sec, 1])
    ax_ph.plot(f_aud_grid, np.unwrap(np.angle(hs)), color=cor_s)
    ax_ph.set_title(f"Fase — {tit_s}")
    ax_ph.set_xlabel("Frequência (Hz)"); ax_ph.set_ylabel("rad"); ax_ph.grid(True)

    ax_pz_s = fig5c.add_subplot(gs5c[idx_sec, 2])
    plotar_diagrama_pz(zs, ps, ax_pz_s, titulo=f"PZ — Seção {idx_sec+1}")

_, h_sos_tot = signal.sosfreqz(sos_sistema, worN=f_aud_grid, fs=fs_audio)
ax_tot_m = fig5c.add_subplot(gs5c[0, 3])
ax_tot_m.plot(f_aud_grid, 20.0 * np.log10(np.maximum(np.abs(h_sos_tot), 1e-4)), "k-", linewidth=1.6)
ax_tot_m.set_ylim(-55, 5); ax_tot_m.set_title("Magnitude — Cascata Total H(z)")
ax_tot_m.set_xlabel("Frequência (Hz)"); ax_tot_m.set_ylabel("dB"); ax_tot_m.grid(True)

ax_tot_ph = fig5c.add_subplot(gs5c[1, 3])
ax_tot_ph.plot(f_aud_grid, np.unwrap(np.angle(h_sos_tot)), "k-", linewidth=1.5)
ax_tot_ph.set_title("Fase — Cascata Total H(z)")
ax_tot_ph.set_xlabel("Frequência (Hz)"); ax_tot_ph.set_ylabel("rad"); ax_tot_ph.grid(True)

ax_tot_pz = fig5c.add_subplot(gs5c[2, 3])
z_all = np.concatenate([raizes_seguras(b_n100), raizes_seguras(b_n2000), raizes_seguras(b_lp_aud)])
p_all = np.concatenate([raizes_seguras(a_n100), raizes_seguras(a_n2000), raizes_seguras(a_lp_aud)])
plotar_diagrama_pz(z_all, p_all, ax_tot_pz, titulo="PZ — Cascata Total (6ª Ordem)")

fig5c.tight_layout()
fig5c.savefig(os.path.join(pasta_res, "q5c_filtros_recuperacao.png"), dpi=300)
plt.close(fig5c)

# 5(d) e 5(e) Filtragem e Avaliação Quantitativa (comparando x(t), y(t) e x_hat(t))
sinais_recuperados = {}
metricas_q5 = []

for sig2 in variancias_q5:
    y_in = sinais_contaminados[sig2]
    x_rec = signal.sosfilt(sos_sistema, y_in)
    sinais_recuperados[sig2] = x_rec

    mse_in = float(np.mean((y_in - x_audio) ** 2))
    mse_out = float(np.mean((x_rec - x_audio) ** 2))
    snr_in = float(10.0 * np.log10(pot_x / mse_in))
    snr_out = float(10.0 * np.log10(pot_x / mse_out))
    metricas_q5.append({
        "sigma2": sig2, "snr_in": snr_in, "snr_out": snr_out,
        "ganho_snr": snr_out - snr_in, "mse_in": mse_in, "mse_out": mse_out
    })

print("\nDesempenho Quantitativo da Cascata IIR:")
print(f"{'sigma^2':<8} | {'SNR In (dB)':<12} | {'SNR Out (dB)':<13} | {'Ganho SNR':<11} | {'MSE In':<11} | {'Pot. Ruído Res. (MSE Out)':<15}")
print("-" * 88)
for m in metricas_q5:
    print(f"{m['sigma2']:<8.2f} | {m['snr_in']:>11.2f} | {m['snr_out']:>12.2f} | "
          f"{m['ganho_snr']:>+10.2f} | {m['mse_in']:<11.4e} | {m['mse_out']:<15.4e}")

fig5d, axs5d = plt.subplots(3, 3, figsize=(16, 10.5))
for idx_s, sig2 in enumerate(variancias_q5):
    y_in = sinais_contaminados[sig2]
    x_rec = sinais_recuperados[sig2]
    esp_y_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(y_in)) / n_audio, 1e-7))
    esp_r_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(x_rec)) / n_audio, 1e-7))

    axs5d[idx_s, 0].plot(t_audio, y_in, color="#ff9896", alpha=0.5, label="Contaminado y(t)")
    axs5d[idx_s, 0].plot(t_audio, x_audio, color="black", alpha=0.75, linewidth=0.9, label="Original x(t)")
    axs5d[idx_s, 0].plot(t_audio, x_rec, color="#1f77b4", alpha=0.8, linewidth=0.8, label="Recuperado x_hat(t)")
    axs5d[idx_s, 0].set_title(f"Tempo Completo: x(t), y(t) e x_hat(t) ($\\sigma^2={sig2}$)")
    axs5d[idx_s, 0].set_xlabel("Tempo (s)"); axs5d[idx_s, 0].set_ylabel("Amplitude")
    axs5d[idx_s, 0].grid(True); axs5d[idx_s, 0].legend(loc="upper right", fontsize=7)

    axs5d[idx_s, 1].plot(t_audio[z_mask] * 1000.0, y_in[z_mask], color="#d62728", alpha=0.35, label="Contaminado y(t)")
    axs5d[idx_s, 1].plot(t_audio[z_mask] * 1000.0, x_audio[z_mask], "k-", linewidth=1.5, label="Original x(t)")
    axs5d[idx_s, 1].plot(t_audio[z_mask] * 1000.0, x_rec[z_mask], color="#1f77b4", linewidth=1.2, label="Recuperado x_hat(t)")
    axs5d[idx_s, 1].set_title(f"Zoom 30 ms: x(t), y(t) e x_hat(t) ($\\sigma^2={sig2}$)")
    axs5d[idx_s, 1].set_xlabel("Tempo (ms)"); axs5d[idx_s, 1].set_ylabel("Amplitude")
    axs5d[idx_s, 1].grid(True); axs5d[idx_s, 1].legend(loc="upper right", fontsize=7)

    axs5d[idx_s, 2].plot(freqs_rfft, esp_y_db, color="#ff9896", alpha=0.55, label="Contaminado y(t)")
    axs5d[idx_s, 2].plot(freqs_rfft, esp_x_db, color="black", alpha=0.6, label="Original x(t)")
    axs5d[idx_s, 2].plot(freqs_rfft, esp_r_db, color="#1f77b4", alpha=0.85, label="Recuperado x_hat(t)")
    axs5d[idx_s, 2].set_ylim(-85, 5)
    axs5d[idx_s, 2].set_title(f"Espectro: x(t), y(t) e x_hat(t) ($\\sigma^2={sig2}$)")
    axs5d[idx_s, 2].set_xlabel("Frequência (Hz)"); axs5d[idx_s, 2].set_ylabel("Magnitude (dB)")
    axs5d[idx_s, 2].grid(True); axs5d[idx_s, 2].legend(loc="lower left", fontsize=7)

fig5d.tight_layout()
fig5d.savefig(os.path.join(pasta_res, "q5d_audio_recuperado_comparacao.png"), dpi=300)
plt.close(fig5d)

# Painel gráfico das métricas 5(e)
fig5e, (ax5e_s, ax5e_m) = plt.subplots(1, 2, figsize=(13, 4.6))
px = np.arange(len(variancias_q5))
larg = 0.34
ax5e_s.bar(px - larg / 2, [m["snr_in"] for m in metricas_q5], larg, color="#d62728", label="Entrada Contaminada y(t)")
ax5e_s.bar(px + larg / 2, [m["snr_out"] for m in metricas_q5], larg, color="#1f77b4", label="Saída Recuperada x_hat(t)")
ax5e_s.set_xticks(px); ax5e_s.set_xticklabels([f"$\\sigma^2 = {v}$" for v in variancias_q5])
ax5e_s.set_ylabel("SNR (dB)"); ax5e_s.set_title("Relação Sinal-Ruído Antes e Após a Cascata IIR")
ax5e_s.grid(True); ax5e_s.legend()

ax5e_m.bar(px - larg / 2, [m["mse_in"] for m in metricas_q5], larg, color="#d62728", label="Potência de Ruído Entrada")
ax5e_m.bar(px + larg / 2, [m["mse_out"] for m in metricas_q5], larg, color="#2ca02c", label="Potência do Ruído Residual (MSE)")
ax5e_m.set_yscale("log")
ax5e_m.set_xticks(px); ax5e_m.set_xticklabels([f"$\\sigma^2 = {v}$" for v in variancias_q5])
ax5e_m.set_ylabel("MSE / Potência do Ruído Residual (log)")
ax5e_m.set_title("Redução do Erro Quadrático Médio (MSE)")
ax5e_m.grid(True, which="both"); ax5e_m.legend()

fig5e.tight_layout()
fig5e.savefig(os.path.join(pasta_res, "q5e_metricas_desempenho.png"), dpi=300)
plt.close(fig5e)

# 5(g) Quantização b in {2, 4, 8, 16} bits: Resposta em Frequência, TODOS os Diagramas PZ, Estabilidade e SNR
bits_q5g = [16, 8, 4, 2]
b_tot6 = np.convolve(np.convolve(b_n100, b_n2000), b_lp_aud)
a_tot6 = np.convolve(np.convolve(a_n100, a_n2000), a_lp_aud)
y_teste_001 = sinais_contaminados[0.01]

fig5g = plt.figure(figsize=(17, 13))
gs5g = fig5g.add_gridspec(3, 4)
ax_g_dir = fig5g.add_subplot(gs5g[0, 0:2])
ax_g_sos = fig5g.add_subplot(gs5g[0, 2:4])

ax_g_dir.plot(f_aud_grid, 20.0 * np.log10(np.maximum(np.abs(h_sos_tot), 1e-4)), "k:", linewidth=1.8, label="Original (float64)")
ax_g_sos.plot(f_aud_grid, 20.0 * np.log10(np.maximum(np.abs(h_sos_tot), 1e-4)), "k:", linewidth=1.8, label="Original (float64)")

print("\nQuantização no Sistema Restaurador de Áudio (sigma^2 = 0.01):")
print(f"{'Bits':<5} | {'Direta |p|max':<15} | {'Direta SNR':<14} | {'SOS |p|max':<15} | {'SOS SNR':<14}")
print("-" * 74)

for idx_b, b_val in enumerate(bits_q5g):
    # Forma Direta (ordem 6)
    bd6 = quantizar_vetor_ponto_fixo(b_tot6, b_val)
    ad6 = quantizar_vetor_ponto_fixo(a_tot6, b_val)
    if ad6[0] != 0.0:
        bd6 /= ad6[0]; ad6 /= ad6[0]
    zd6, pd6 = raizes_seguras(bd6), raizes_seguras(ad6)
    mp_d6 = float(np.max(np.abs(pd6))) if len(pd6) > 0 else 0.0
    est_d6 = mp_d6 < 1.0 - 1e-9
    _, hd6 = signal.freqz(bd6, ad6, worN=f_aud_grid, fs=fs_audio)
    ax_g_dir.plot(f_aud_grid, 20.0 * np.log10(np.maximum(np.abs(hd6), 1e-4)),
                  color=cores_bits[b_val], linestyle="-" if est_d6 else "--",
                  label=f"{b_val}b ({'Estável' if est_d6 else 'INSTÁVEL'}, |p|={mp_d6:.3f})")
    if est_d6:
        xr_d = signal.lfilter(bd6, ad6, y_teste_001)
        snr_d6 = float(10.0 * np.log10(pot_x / np.mean((xr_d - x_audio) ** 2))) if np.all(np.isfinite(xr_d)) else -np.inf
    else:
        snr_d6 = -np.inf

    ax_pzd = fig5g.add_subplot(gs5g[1, idx_b])
    snr_txt_d = f"{snr_d6:.2f} dB" if np.isfinite(snr_d6) else "INSTÁVEL"
    plotar_diagrama_pz(zd6, pd6, ax_pzd, titulo=f"Direta {b_val}b ({snr_txt_d})",
                       zeros_orig=z_all, polos_orig=p_all)

    # Cascata SOS (3 seções de 2ª ordem)
    sos_q = np.zeros_like(sos_sistema)
    z_sos_l, p_sos_l = [], []
    for s_i in range(3):
        bs_q = quantizar_vetor_ponto_fixo(sos_sistema[s_i, :3], b_val)
        as_q = quantizar_vetor_ponto_fixo(sos_sistema[s_i, 3:], b_val)
        if as_q[0] != 0.0:
            bs_q /= as_q[0]; as_q /= as_q[0]
        sos_q[s_i, :3] = bs_q
        sos_q[s_i, 3:] = as_q
        z_sos_l.append(raizes_seguras(bs_q))
        p_sos_l.append(raizes_seguras(as_q))
    zs6 = np.concatenate(z_sos_l)
    ps6 = np.concatenate(p_sos_l)
    mp_s6 = float(np.max(np.abs(ps6))) if len(ps6) > 0 else 0.0
    est_s6 = mp_s6 < 1.0 - 1e-9
    _, hs6 = signal.sosfreqz(sos_q, worN=f_aud_grid, fs=fs_audio)
    ax_g_sos.plot(f_aud_grid, 20.0 * np.log10(np.maximum(np.abs(hs6), 1e-4)),
                  color=cores_bits[b_val], linestyle="-" if est_s6 else "--",
                  label=f"{b_val}b ({'Estável' if est_s6 else 'INSTÁVEL'}, |p|={mp_s6:.3f})")
    if est_s6:
        xr_s = signal.sosfilt(sos_q, y_teste_001)
        snr_s6 = float(10.0 * np.log10(pot_x / np.mean((xr_s - x_audio) ** 2))) if np.all(np.isfinite(xr_s)) else -np.inf
    else:
        snr_s6 = -np.inf

    ax_pzs = fig5g.add_subplot(gs5g[2, idx_b])
    snr_txt_s = f"{snr_s6:.2f} dB" if np.isfinite(snr_s6) else "INSTÁVEL"
    plotar_diagrama_pz(zs6, ps6, ax_pzs, titulo=f"Cascata SOS {b_val}b ({snr_txt_s})",
                       zeros_orig=z_all, polos_orig=p_all)

    print(f"{b_val:<5d} | {mp_d6:<15.4f} | {snr_txt_d:<14} | {mp_s6:<15.4f} | {snr_txt_s:<14}")

ax_g_dir.set_title("Resposta em Frequência Quantizada — Forma Direta (6ª Ordem)")
ax_g_dir.set_xlabel("Frequência (Hz)"); ax_g_dir.set_ylabel("Magnitude (dB)")
ax_g_dir.set_ylim(-58, 12); ax_g_dir.grid(True); ax_g_dir.legend(loc="lower left")

ax_g_sos.set_title("Resposta em Frequência Quantizada — Cascata de Blocos de 2ª Ordem (SOS)")
ax_g_sos.set_xlabel("Frequência (Hz)"); ax_g_sos.set_ylabel("Magnitude (dB)")
ax_g_sos.set_ylim(-58, 12); ax_g_sos.grid(True); ax_g_sos.legend(loc="lower left")

fig5g.tight_layout()
fig5g.savefig(os.path.join(pasta_res, "q5g_quantizacao_audio_sos.png"), dpi=300)
plt.close(fig5g)

print("\nTodos os experimentos e figuras da Prática 7 (Filtros IIR) foram concluídos com sucesso!")
