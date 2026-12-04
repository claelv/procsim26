# GELE7317 - Processamento de Sinais I
# Aula Prática 8 - Projeto de Filtros FIR
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são desenvolvidas do zero (sem uso de funções prontas de projeto
# de filtros) as rotinas de síntese e análise de filtros digitais FIR de fase
# linear pelo método das janelas:
# 1. Projeto de filtros FIR (Passa-baixas, Passa-altas, Passa-faixas e Rejeita-faixas)
#    para M in {20, 50, 100} com as janelas retangular, triangular, Bartlett,
#    Hamming, Hann e Blackman.
# 2. Derivação analítica da resposta ao impulso ideal hd[n] para respostas de módulo
#    arbitrárias em partes e projeto FIR para M in {50, 100}.
# 3. Filtragem e restauração do sinal de áudio handel.wav contaminado por tons
#    interferentes (100 Hz e 2000 Hz) e ruído branco (sigma^2 in {0.01, 0.1, 1.0}),
#    quantização de coeficientes em b in {2, 4, 8, 16} bits e comparação completa
#    com os filtros IIR da Aula Prática 7 (AP6 do roteiro).

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf

# Configuração de diretórios relativa ao script
script_dir = os.path.dirname(os.path.abspath(__file__))
pasta_base = os.path.abspath(os.path.join(script_dir, ".."))
pasta_dados = os.path.join(pasta_base, "dados")
pasta_res = os.path.join(pasta_base, "resultados")
os.makedirs(pasta_res, exist_ok=True)

plt.rcParams.update({
    "figure.titlesize": 12,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "grid.alpha": 0.35,
    "lines.linewidth": 1.3
})


# ==============================================================================
# Implementação Própria das Janelas e Rotinas de Projeto e Análise FIR
# ==============================================================================

def janela_retangular(m_ordem):
    """Janela retangular de ordem M (comprimento L = M + 1)."""
    return np.ones(m_ordem + 1, dtype=float)


def janela_triangular(m_ordem):
    """
    Janela triangular de ordem M (L = M + 1 amostras, extremos não-nulos).
    Para L = M + 1 ímpar (M par): w[n] = 1 - 2*|n - M/2| / (M + 2).
    """
    n = np.arange(m_ordem + 1, dtype=float)
    return 1.0 - (2.0 * np.abs(n - m_ordem / 2.0)) / (m_ordem + 2.0)


def janela_bartlett(m_ordem):
    """
    Janela de Bartlett de ordem M (L = M + 1 amostras, extremos nulos w[0]=w[M]=0).
    w[n] = 1 - 2*|n - M/2| / M.
    """
    n = np.arange(m_ordem + 1, dtype=float)
    return 1.0 - (2.0 * np.abs(n - m_ordem / 2.0)) / float(m_ordem)


def janela_hann(m_ordem):
    """Janela de Hann (Hanning) de ordem M: w[n] = 0.5 - 0.5*cos(2*pi*n/M)."""
    n = np.arange(m_ordem + 1, dtype=float)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(m_ordem))


def janela_hamming(m_ordem):
    """Janela de Hamming de ordem M: w[n] = 0.54 - 0.46*cos(2*pi*n/M)."""
    n = np.arange(m_ordem + 1, dtype=float)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / float(m_ordem))


def janela_blackman(m_ordem):
    """Janela de Blackman de ordem M: w[n] = 0.42 - 0.5*cos(2*pi*n/M) + 0.08*cos(4*pi*n/M)."""
    n = np.arange(m_ordem + 1, dtype=float)
    return (0.42
            - 0.50 * np.cos(2.0 * np.pi * n / float(m_ordem))
            + 0.08 * np.cos(4.0 * np.pi * n / float(m_ordem)))


def hd_passa_baixas(wc, m_ordem):
    """Resposta ao impulso ideal causal deslocada de alpha = M/2 para passa-baixas."""
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = np.sin(wc * m[nz]) / (np.pi * m[nz])
    hd[~nz] = wc / np.pi
    return hd


def hd_passa_altas(wc, m_ordem):
    """Resposta ao impulso ideal causal deslocada de alpha = M/2 para passa-altas."""
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = -np.sin(wc * m[nz]) / (np.pi * m[nz])
    hd[~nz] = 1.0 - (wc / np.pi)
    return hd


def hd_passa_faixas(wc1, wc2, m_ordem):
    """Resposta ao impulso ideal causal deslocada de alpha = M/2 para passa-faixas."""
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = (np.sin(wc2 * m[nz]) - np.sin(wc1 * m[nz])) / (np.pi * m[nz])
    hd[~nz] = (wc2 - wc1) / np.pi
    return hd


def hd_rejeita_faixas(wc1, wc2, m_ordem):
    """Resposta ao impulso ideal causal deslocada de alpha = M/2 para rejeita-faixas."""
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = (np.sin(wc1 * m[nz]) - np.sin(wc2 * m[nz])) / (np.pi * m[nz])
    hd[~nz] = 1.0 - ((wc2 - wc1) / np.pi)
    return hd


def projetar_fir_janela(tipo, fc, fs, m_ordem, func_janela):
    """
    Projeta filtro FIR de fase linear Tipo I pelo método das janelas:
    h[n] = hd[n] * w[n], 0 <= n <= M.
    """
    w_jan = func_janela(m_ordem)
    if tipo == "lp":
        wc = 2.0 * np.pi * fc / fs
        hd = hd_passa_baixas(wc, m_ordem)
    elif tipo == "hp":
        wc = 2.0 * np.pi * fc / fs
        hd = hd_passa_altas(wc, m_ordem)
    elif tipo == "bp":
        wc1 = 2.0 * np.pi * fc[0] / fs
        wc2 = 2.0 * np.pi * fc[1] / fs
        hd = hd_passa_faixas(wc1, wc2, m_ordem)
    elif tipo == "bs":
        wc1 = 2.0 * np.pi * fc[0] / fs
        wc2 = 2.0 * np.pi * fc[1] / fs
        hd = hd_rejeita_faixas(wc1, wc2, m_ordem)
    else:
        raise ValueError(f"Tipo desconhecido: {tipo}")
    return hd * w_jan


def calcular_resposta_frequencia(b, a=None, n_pontos=4096, fs=None):
    """
    Calcula a resposta em frequência H(e^{jw}) em [0, pi] (ou [0, fs/2])
    diretamente pela definição da DTFT via FFT com zero-padding.
    """
    n_fft = 2 * n_pontos
    h_num = np.fft.rfft(b, n=n_fft)[:n_pontos]
    if a is not None:
        h_den = np.fft.rfft(a, n=n_fft)[:n_pontos]
        h_resp = np.divide(h_num, h_den, out=np.zeros_like(h_num), where=np.abs(h_den) > 1e-15)
    else:
        h_resp = h_num
    w_rad = np.linspace(0.0, np.pi, n_pontos, endpoint=False)
    eixo_f = w_rad if fs is None else (w_rad * fs / (2.0 * np.pi))
    return eixo_f, h_resp


def extrair_zeros_polos_fir(h, tol_rel=1e-12):
    """
    Obtém os zeros finitos e a multiplicidade de polos na origem z = 0 de H(z).
    Remove coeficientes extremos numericamente nulos (~1e-16) para evitar raízes espúrias.
    """
    h_arr = np.asarray(h, dtype=float)
    m_ordem = len(h_arr) - 1
    max_abs = np.max(np.abs(h_arr))
    if max_abs == 0.0:
        return np.array([]), 0
    idx = np.where(np.abs(h_arr) > tol_rel * max_abs)[0]
    zeros_finais = int(m_ordem - idx[-1])
    h_util = h_arr[idx[0]:idx[-1] + 1]
    num_polos_origem = m_ordem - zeros_finais
    if len(h_util) <= 1:
        return np.array([]), num_polos_origem
    zeros = np.roots(h_util)
    return zeros, num_polos_origem


def plotar_polos_zeros_fir(zeros, num_polos_origem, ax, titulo="Polos e Zeros"):
    """Plota o diagrama de polos e zeros ajustando os limites para não cortar raízes."""
    ang = np.linspace(0.0, 2.0 * np.pi, 240)
    ax.plot(np.cos(ang), np.sin(ang), "k--", linewidth=0.9, alpha=0.6)
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=0.7)
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=0.7)

    if len(zeros) > 0:
        ax.plot(np.real(zeros), np.imag(zeros), "o", markersize=3.8,
                markerfacecolor="none", markeredgecolor="#1f77b4", markeredgewidth=1.0, label="Zeros")
    if num_polos_origem > 0:
        ax.plot(0.0, 0.0, "rx", markersize=6.0, markeredgewidth=1.5, label=f"Polos ({num_polos_origem})")
        ax.annotate(f"{num_polos_origem}", xy=(0.05, 0.05), fontsize=7, color="red", fontweight="bold")

    max_r = np.max(np.abs(zeros)) if len(zeros) > 0 else 1.0
    lim = max(1.3, min(max_r * 1.12, 4.8))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(titulo, fontsize=8.5)
    ax.set_xlabel("Re(z)", fontsize=7.5)
    ax.set_ylabel("Im(z)", fontsize=7.5)
    ax.grid(True, alpha=0.3)


def filtrar_fir(h, x, compensar_atraso=True):
    """
    Filtra o sinal x[n] pela equação de convolução discreta y[n] = sum_{k=0}^M h[k]*x[n-k].
    Se compensar_atraso=True, compensa o atraso de grupo determinístico tau = M/2.
    """
    conv_completa = np.convolve(x, h, mode="full")
    n_amostras = len(x)
    if compensar_atraso:
        atraso = (len(h) - 1) // 2
        return conv_completa[atraso:atraso + n_amostras]
    return conv_completa[:n_amostras]


def quantizar_coeficientes(v, bits):
    """Quantiza um vetor de coeficientes em ponto fixo uniforme com sinal de b bits."""
    v_arr = np.asarray(v, dtype=float)
    v_max = np.max(np.abs(v_arr))
    if v_max == 0.0:
        return v_arr.copy()
    escala = (2 ** (bits - 1)) - 1
    if escala <= 0:
        return np.zeros_like(v_arr)
    return np.round((v_arr / v_max) * escala) / escala * v_max


# Rotina própria da equação a diferenças biquad para reproduzir os dados de comparação da AP6
def filtrar_biquad_ap6(b, a, x):
    """Implementa a equação a diferenças direta de 2ª ordem sem usar scipy.signal."""
    y = np.zeros_like(x, dtype=float)
    b0, b1, b2 = b[0], b[1], b[2]
    a1, a2 = a[1], a[2]
    x1 = 0.0
    x2 = 0.0
    y1 = 0.0
    y2 = 0.0
    for n_idx in range(len(x)):
        xn = x[n_idx]
        yn = b0 * xn + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = xn
        y2 = y1
        y1 = yn
        y[n_idx] = yn
    return y


# ==============================================================================
# Questão 1: Projeto de Filtros FIR Clássicos (fs = 20000 Hz)
# ==============================================================================
print("=" * 72)
print("Questão 1: Projeto de Filtros FIR pelo Método das Janelas (fs = 20 kHz)")
print("=" * 72)

fs_q1 = 20000.0
ordens_q1 = [20, 50, 100]
janelas_q1 = [
    ("Retangular", janela_retangular, "#d62728"),
    ("Triangular", janela_triangular, "#ff7f0e"),
    ("Bartlett", janela_bartlett, "#8c564b"),
    ("Hann", janela_hann, "#2ca02c"),
    ("Hamming", janela_hamming, "#1f77b4"),
    ("Blackman", janela_blackman, "#9467bd"),
]

# Figura comparativa das 6 janelas no tempo e na frequência (M = 50)
fig, (ax_wt, ax_wf) = plt.subplots(1, 2, figsize=(13, 4.8))
m_exemplo = 50
n_ex = np.arange(m_exemplo + 1)
for nome_j, func_j, cor_j in janelas_q1:
    wj = func_j(m_exemplo)
    ax_wt.plot(n_ex, wj, marker="o", markersize=2.8, color=cor_j, label=nome_j)
    w_norm, hw_j = calcular_resposta_frequencia(wj / np.sum(wj), n_pontos=4096)
    ax_wf.plot(w_norm / np.pi, 20.0 * np.log10(np.maximum(np.abs(hw_j), 1e-6)),
               color=cor_j, label=nome_j)

ax_wt.set_title("Funções de Janela no Domínio do Tempo (M = 50)")
ax_wt.set_xlabel("Amostra n")
ax_wt.set_ylabel("Amplitude w[n]")
ax_wt.grid(True)
ax_wt.legend(loc="upper right")

ax_wf.set_title("Espectro de Magnitude Normalizado das Janelas (M = 50)")
ax_wf.set_xlabel(r"Frequência Normalizada ($\omega / \pi$)")
ax_wf.set_ylabel("Magnitude (dB)")
ax_wf.set_xlim(0.0, 0.5)
ax_wf.set_ylim(-100.0, 5.0)
ax_wf.grid(True)
ax_wf.legend(loc="upper right")

plt.tight_layout()
plt.savefig(os.path.join(pasta_res, "q1_janelas_tempo_freq.png"), dpi=300)
plt.close()

especs_q1 = [
    ("q1a_passa_baixas", "Passa-Baixas (fc = 1000 Hz)", "lp", 1000.0, (0.0, 3000.0)),
    ("q1b_passa_altas", "Passa-Altas (fc = 2000 Hz)", "hp", 2000.0, (0.0, 4500.0)),
    ("q1c_passa_faixas", "Passa-Faixas (fc1 = 500 Hz, fc2 = 2000 Hz)", "bp", (500.0, 2000.0), (0.0, 3500.0)),
    ("q1d_rejeita_faixas", "Rejeita-Faixas (fc1 = 1000 Hz, fc2 = 2500 Hz)", "bs", (1000.0, 2500.0), (0.0, 4000.0)),
]

for prefixo, titulo_f, codigo_tipo, fc_val, zoom_f in especs_q1:
    print(f"\nProjetando {titulo_f}:")
    # Figura 1 do filtro: Resposta em Frequência (Magnitude dB, Detalhe Linear e Fase) para M in {20, 50, 100}
    fig_freq, axs_freq = plt.subplots(3, 3, figsize=(16, 11))
    # Figura 2 do filtro: Respostas ao Impulso (linha superior por ordem) + Polos e Zeros (3 x 6)
    fig_ipz, axs_ipz = plt.subplots(6, 3, figsize=(15, 18))

    for col_m, m_ord in enumerate(ordens_q1):
        ax_db = axs_freq[0, col_m]
        ax_lin = axs_freq[1, col_m]
        ax_ph = axs_freq[2, col_m]

        for row_j, (nome_j, func_j, cor_j) in enumerate(janelas_q1):
            h_fir = projetar_fir_janela(codigo_tipo, fc_val, fs_q1, m_ord, func_j)
            f_hz, h_resp = calcular_resposta_frequencia(h_fir, n_pontos=2048, fs=fs_q1)
            mag_abs = np.abs(h_resp)
            mag_db = 20.0 * np.log10(np.maximum(mag_abs, 1e-6))
            fase_rad = np.unwrap(np.angle(h_resp))

            ax_db.plot(f_hz, mag_db, color=cor_j, label=nome_j)
            ax_lin.plot(f_hz, mag_abs, color=cor_j, label=nome_j)
            ax_ph.plot(f_hz, fase_rad, color=cor_j, label=nome_j)

            # Subgráfico de resposta ao impulso e diagrama PZ lado a lado?
            # Na figura 6x3: linhas pares (0,2,4) ou organizadas por janela (6 linhas x 3 ordens)
            # Para mostrar TANTO resposta ao impulso QUANTO polos/zeros de todas as 18 combinações,
            # salvamos os 18 diagramas PZ em grade 3x6 e as respostas ao impulso sobrepostas/separadas!
            zeros_f, n_polos = extrair_zeros_polos_fir(h_fir)
            if m_ord == 50 and nome_j in ("Retangular", "Triangular", "Bartlett", "Hamming", "Blackman"):
                atenuacao_stop = np.min(mag_db)
                print(f"  M={m_ord:3d} | {nome_j:10s} | Zeros finitos={len(zeros_f):2d} | Polos@0={n_polos:2d} | Pico |H|={np.max(mag_abs):.4f}")

        # Linhas de corte de referência
        cortes = [fc_val] if np.isscalar(fc_val) else list(fc_val)
        for c_hz in cortes:
            ax_db.axvline(c_hz, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
            ax_lin.axvline(c_hz, color="black", linestyle="--", linewidth=0.9, alpha=0.7)

        ax_db.set_title(f"{titulo_f} — Magnitude dB (M = {m_ord})")
        ax_db.set_xlabel("Frequência (Hz)")
        ax_db.set_ylabel("Magnitude (dB)")
        ax_db.set_xlim(0.0, fs_q1 / 2.0)
        ax_db.set_ylim(-100.0, 5.0)
        ax_db.grid(True)
        if col_m == 2:
            ax_db.legend(loc="lower right", fontsize=7.5)

        ax_lin.set_title(f"Detalhe Linear e Efeito de Gibbs (M = {m_ord})")
        ax_lin.set_xlabel("Frequência (Hz)")
        ax_lin.set_ylabel("|H(f)| Linear")
        ax_lin.set_xlim(*zoom_f)
        ax_lin.set_ylim(-0.05, 1.18)
        ax_lin.grid(True)

        ax_ph.set_title(f"Fase Desembrulhada (M = {m_ord})")
        ax_ph.set_xlabel("Frequência (Hz)")
        ax_ph.set_ylabel("Fase (rad)")
        ax_ph.set_xlim(*zoom_f)
        ax_ph.grid(True)

    plt.close(fig_ipz)
    fig_freq.tight_layout()
    fig_freq.savefig(os.path.join(pasta_res, f"{prefixo}_completo.png"), dpi=300)
    plt.close(fig_freq)

    # Figura dedicada para Resposta ao Impulso h[n] + Diagramas de Polos e Zeros (todas as 6 janelas e 3 ordens)
    fig_pz_imp, axs_all = plt.subplots(4, 6, figsize=(19, 12.5))
    # Linha 0: Respostas ao impulso h[n] das 6 janelas comparando M = 20, 50, 100
    for j_idx, (nome_j, func_j, cor_j) in enumerate(janelas_q1):
        ax_imp = axs_all[0, j_idx]
        for m_ord, estilo, alfa in [(100, "-", 0.45), (50, "-", 0.85), (20, "--", 1.0)]:
            h_fir = projetar_fir_janela(codigo_tipo, fc_val, fs_q1, m_ord, func_j)
            eixo_sim = np.arange(m_ord + 1) - m_ord / 2.0
            ax_imp.plot(eixo_sim, h_fir, linestyle=estilo, alpha=alfa, label=f"M={m_ord}")
        ax_imp.set_title(f"h[n] Centrada — {nome_j}", fontsize=8.5)
        ax_imp.set_xlabel("n - M/2", fontsize=7.5)
        ax_imp.set_ylabel("h[n]", fontsize=7.5)
        ax_imp.grid(True, alpha=0.3)
        if j_idx == 0:
            ax_imp.legend(fontsize=7)

        # Linhas 1, 2, 3: Polos e Zeros para M = 20, M = 50, M = 100
        for m_row, m_ord in enumerate(ordens_q1, start=1):
            h_fir = projetar_fir_janela(codigo_tipo, fc_val, fs_q1, m_ord, func_j)
            zeros_f, n_polos = extrair_zeros_polos_fir(h_fir)
            plotar_polos_zeros_fir(zeros_f, n_polos, axs_all[m_row, j_idx],
                                   titulo=f"PZ {nome_j} (M={m_ord})")

    fig_pz_imp.suptitle(f"{titulo_f} — Respostas ao Impulso h[n] e Diagramas de Polos e Zeros", fontsize=13)
    fig_pz_imp.tight_layout(rect=[0, 0, 1, 0.97])
    fig_pz_imp.savefig(os.path.join(pasta_res, f"{prefixo}_impulso_pz.png"), dpi=260)
    plt.close(fig_pz_imp)
    print(f"  Figuras salvas: {prefixo}_completo.png e {prefixo}_impulso_pz.png")


# ==============================================================================
# Questão 2: Derivação da Resposta ao Impulso Ideal e Projeto FIR (M in {50, 100})
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 2: Respostas de Módulo em Partes (M in {50, 100})")
print("=" * 72)

ordens_q2 = [50, 100]
janelas_q2 = [
    ("Retangular", janela_retangular, "#d62728"),
    ("Triangular", janela_triangular, "#ff7f0e"),
    ("Hann", janela_hann, "#2ca02c"),
    ("Hamming", janela_hamming, "#1f77b4"),
    ("Blackman", janela_blackman, "#9467bd"),
]


# (a) Escada de dois níveis: |H(e^{jw})| = 2 (|w|<=pi/6), 1 (pi/6<|w|<=pi/3), 0 (caso contrário)
def hd_q2a(m_ordem):
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = (np.sin(np.pi * m[nz] / 6.0) + np.sin(np.pi * m[nz] / 3.0)) / (np.pi * m[nz])
    hd[~nz] = 0.5
    return hd


def mag_ideal_q2a(w_rad):
    mag = np.zeros_like(w_rad)
    mag[w_rad <= np.pi / 3.0] = 1.0
    mag[w_rad <= np.pi / 6.0] = 2.0
    return mag


# (b) Triangular entre -2*wc e +2*wc com altura 1 em w=0 (adotando wc = pi/4 -> 2*wc = pi/2)
wc_q2b = np.pi / 4.0


def hd_q2b(m_ordem, wc=wc_q2b):
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = (np.sin(wc * m[nz]) ** 2) / (np.pi * wc * (m[nz] ** 2))
    hd[~nz] = wc / np.pi
    return hd


def mag_ideal_q2b(w_rad, wc=wc_q2b):
    return np.maximum(0.0, 1.0 - w_rad / (2.0 * wc))


# (c) Rampa linear 4|w|/pi em [0, pi/4] + patamar 1 em [pi/4, pi/2]
def hd_q2c(m_ordem):
    alpha = m_ordem / 2.0
    m = np.arange(m_ordem + 1, dtype=float) - alpha
    hd = np.zeros(m_ordem + 1, dtype=float)
    nz = m != 0.0
    hd[nz] = (np.sin(np.pi * m[nz] / 2.0) / (np.pi * m[nz])
              + 4.0 * (np.cos(np.pi * m[nz] / 4.0) - 1.0) / ((np.pi ** 2) * (m[nz] ** 2)))
    hd[~nz] = 3.0 / 8.0
    return hd


def mag_ideal_q2c(w_rad):
    mag = np.zeros_like(w_rad)
    rampa = w_rad <= (np.pi / 4.0)
    patamar = (w_rad > (np.pi / 4.0)) & (w_rad <= (np.pi / 2.0))
    mag[rampa] = 4.0 * w_rad[rampa] / np.pi
    mag[patamar] = 1.0
    return mag


casos_q2 = [
    ("q2a_escada", "Q2(a) Módulo em Escada (2 em [0, π/6], 1 em [π/6, π/3])", hd_q2a, mag_ideal_q2a, 2.25),
    ("q2b_triangular", "Q2(b) Módulo Triangular (1 - |ω|/(2ωc), com 2ωc = π/2)", hd_q2b, mag_ideal_q2b, 1.15),
    ("q2c_rampa_patamar", "Q2(c) Módulo Rampa [0, π/4] + Patamar [π/4, π/2]", hd_q2c, mag_ideal_q2c, 1.20),
]

for pref_q2, tit_q2, func_hd, func_ideal, y_max_lin in casos_q2:
    print(f"\nProcessando {tit_q2}:")
    fig = plt.figure(figsize=(18, 13))
    gs = fig.add_gridspec(4, 5)

    # Linha 0: Col 0 = Resposta ao impulso ideal e janeladas; Col 1-2 = Mag Linear M=50,100; Col 3-4 = Mag dB M=50,100
    ax_imp50 = fig.add_subplot(gs[0, 0])
    hd_100 = func_hd(100)
    n_sim100 = np.arange(101) - 50
    ax_imp50.stem(n_sim100[25:76], hd_100[25:76], linefmt="b-", markerfmt="bo", basefmt="k-")
    ax_imp50.axes.lines[0].set_markersize(2.8)
    ax_imp50.set_title("Resposta Ideal Central hd[n]")
    ax_imp50.set_xlabel("n - α")
    ax_imp50.set_ylabel("hd[n]")
    ax_imp50.grid(True)

    for idx_m, m_ord in enumerate(ordens_q2):
        ax_lin = fig.add_subplot(gs[0, 1 + idx_m])
        ax_db = fig.add_subplot(gs[0, 3 + idx_m])
        hd_m = func_hd(m_ord)
        w_rad_ref = np.linspace(0.0, np.pi, 2048, endpoint=False)
        ideal_mag = func_ideal(w_rad_ref)
        ax_lin.plot(w_rad_ref / np.pi, ideal_mag, "k--", linewidth=1.6, label="Ideal")

        for j_idx, (nome_j, func_j, cor_j) in enumerate(janelas_q2):
            h_proj = hd_m * func_j(m_ord)
            w_rad, h_resp = calcular_resposta_frequencia(h_proj, n_pontos=2048)
            mag_abs = np.abs(h_resp)
            mag_db = 20.0 * np.log10(np.maximum(mag_abs, 1e-6))
            erro_l2 = np.sqrt(np.mean((mag_abs - ideal_mag) ** 2))
            print(f"  M={m_ord:3d} | {nome_j:10s} | RMSE(|H| vs Ideal) = {erro_l2:.5f}")

            ax_lin.plot(w_rad / np.pi, mag_abs, color=cor_j, label=nome_j)
            ax_db.plot(w_rad / np.pi, mag_db, color=cor_j, label=nome_j)

            # Linha 1: Respostas ao impulso janeladas (M=50 e M=100 sobrepostas por janela)
            if idx_m == 0:
                ax_hj = fig.add_subplot(gs[1, j_idx])
                h_50 = func_hd(50) * func_j(50)
                h_100_w = func_hd(100) * func_j(100)
                ax_hj.plot(np.arange(101) - 50, h_100_w, color=cor_j, alpha=0.45, label="M=100")
                ax_hj.plot(np.arange(51) - 25, h_50, color="black", linestyle="--", linewidth=1.0, label="M=50")
                ax_hj.set_title(f"h[n] Janelada — {nome_j}")
                ax_hj.set_xlabel("n - M/2")
                ax_hj.set_ylabel("h[n]")
                ax_hj.grid(True)
                if j_idx == 0:
                    ax_hj.legend(fontsize=7.5)

            # Linhas 2 e 3: Diagramas de Polos e Zeros para M=50 (linha 2) e M=100 (linha 3)
            ax_pz = fig.add_subplot(gs[2 + idx_m, j_idx])
            zeros_q2, polos_q2 = extrair_zeros_polos_fir(h_proj)
            plotar_polos_zeros_fir(zeros_q2, polos_q2, ax_pz, titulo=f"PZ {nome_j} (M={m_ord})")

        ax_lin.set_title(f"|H(e^jω)| Linear (M = {m_ord})")
        ax_lin.set_xlabel("ω / π (rad/amostra)")
        ax_lin.set_ylabel("Magnitude")
        ax_lin.set_ylim(-0.05, y_max_lin)
        ax_lin.grid(True)
        if idx_m == 0:
            ax_lin.legend(fontsize=7)

        ax_db.set_title(f"|H(e^jω)| em dB (M = {m_ord})")
        ax_db.set_xlabel("ω / π (rad/amostra)")
        ax_db.set_ylabel("Magnitude (dB)")
        ax_db.set_ylim(-95.0, 10.0)
        ax_db.grid(True)

    fig.suptitle(tit_q2, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    caminho_q2 = os.path.join(pasta_res, f"{pref_q2}_completo.png")
    fig.savefig(caminho_q2, dpi=280)
    plt.close(fig)
    print(f"  Figura salva: {caminho_q2}")


# ==============================================================================
# Questão 3: Filtragem FIR de Áudio Corrompido (handel.wav) e Comparação com AP6
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 3: Restauração FIR do Sinal handel.wav e Comparação com AP6 (IIR)")
print("=" * 72)

caminho_handel = os.path.join(pasta_dados, "handel.wav")
x_audio, fs_audio = sf.read(caminho_handel)
x_audio = x_audio.astype(float)
n_total = len(x_audio)
t_audio = np.arange(n_total, dtype=float) / fs_audio
pot_x = np.mean(x_audio ** 2)

# Reconstrução exata do sinal contaminado y(t) (mesma semente da AP6 para comparação justa)
f_hum = 100.0
f_tone = 2000.0
interf_tonal = 0.05 * np.cos(200.0 * np.pi * t_audio) + 0.075 * np.sin(4000.0 * np.pi * t_audio)

variancias_ruido = [0.01, 0.1, 1.0]
np.random.seed(42)
sinais_y = {}
for sig2 in variancias_ruido:
    ruido_branco = np.random.normal(0.0, np.sqrt(sig2), n_total)
    sinais_y[sig2] = x_audio + interf_tonal + ruido_branco

# 3(a) Projeto do sistema FIR em cascata (implementação própria com janela de Hamming):
# - Bloco FIR 1: Passa-Altas (fc = 230 Hz, M = 100, Hamming) -> suprime tom de 100 Hz (>44 dB) e ruído <180 Hz
# - Bloco FIR 2: Rejeita-Faixas (fc1 = 1800 Hz, fc2 = 2200 Hz, M = 100, Hamming) -> suprime tom de 2000 Hz (>55 dB)
# - Bloco FIR 3: Passa-Baixas (fc = 2600 Hz, M = 100, Hamming) -> suprime ruído branco >2600 Hz preservando ~98% da voz
m_f1, m_f2, m_f3 = 100, 100, 100
h_fir1 = projetar_fir_janela("hp", 230.0, fs_audio, m_f1, janela_hamming)
h_fir2 = projetar_fir_janela("bs", (1800.0, 2200.0), fs_audio, m_f2, janela_hamming)
h_fir3 = projetar_fir_janela("lp", 2600.0, fs_audio, m_f3, janela_hamming)
h_fir_eq = np.convolve(np.convolve(h_fir1, h_fir2), h_fir3)
atraso_grupo_fir = (len(h_fir_eq) - 1) // 2  # 150 amostras = 18.31 ms

# Reprodução analítica exata dos 3 biquads IIR da Aula Prática 6 para comparação direta
def biquad_notch_ap6(fc, fs, r):
    th = 2.0 * np.pi * fc / fs
    g = (1.0 - 2.0 * r * np.cos(th) + r ** 2) / (2.0 - 2.0 * np.cos(th))
    return g * np.array([1.0, -2.0 * np.cos(th), 1.0]), np.array([1.0, -2.0 * r * np.cos(th), r ** 2])


def biquad_lp_ap6(fc, fs, r):
    th = 2.0 * np.pi * fc / fs
    g = (1.0 - 2.0 * r * np.cos(th) + r ** 2) / 4.0
    return g * np.array([1.0, 2.0, 1.0]), np.array([1.0, -2.0 * r * np.cos(th), r ** 2])


b_iir1, a_iir1 = biquad_notch_ap6(100.0, fs_audio, 0.985)
b_iir2, a_iir2 = biquad_notch_ap6(2000.0, fs_audio, 0.985)
b_iir3, a_iir3 = biquad_lp_ap6(3400.0, fs_audio, 0.75)
b_iir_tot = np.convolve(np.convolve(b_iir1, b_iir2), b_iir3)
a_iir_tot = np.convolve(np.convolve(a_iir1, a_iir2), a_iir3)

# Figura 3(a): Cada filtro FIR individual (h[n], Polos/Zeros, Magnitude) + Cascata FIR vs. Cascata IIR (AP6)
fig_3a = plt.figure(figsize=(16, 12))
gs_3a = fig_3a.add_gridspec(3, 4)

blocos_fir_info = [
    ("FIR 1: Passa-Altas (fc=230 Hz, M=100)", h_fir1, "#1f77b4"),
    ("FIR 2: Rejeita-Faixas (1800-2200 Hz, M=100)", h_fir2, "#2ca02c"),
    ("FIR 3: Passa-Baixas (fc=2600 Hz, M=100)", h_fir3, "#ff7f0e"),
]

for idx_b, (nome_b, h_b, cor_b) in enumerate(blocos_fir_info):
    ax_hb = fig_3a.add_subplot(gs_3a[idx_b, 0])
    ax_pzb = fig_3a.add_subplot(gs_3a[idx_b, 1])
    ax_fb = fig_3a.add_subplot(gs_3a[idx_b, 2])

    ax_hb.plot(np.arange(len(h_b)), h_b, color=cor_b)
    ax_hb.set_title(f"Impulso — {nome_b}")
    ax_hb.set_xlabel("Amostra n")
    ax_hb.set_ylabel("h[n]")
    ax_hb.grid(True)

    zb, pb = extrair_zeros_polos_fir(h_b)
    plotar_polos_zeros_fir(zb, pb, ax_pzb, titulo=f"Polos e Zeros — FIR {idx_b + 1}")

    f_eixo, hb_f = calcular_resposta_frequencia(h_b, n_pontos=2048, fs=fs_audio)
    ax_fb.plot(f_eixo, 20.0 * np.log10(np.maximum(np.abs(hb_f), 1e-5)), color=cor_b)
    ax_fb.axvline(100.0, color="red", linestyle=":", alpha=0.6)
    ax_fb.axvline(2000.0, color="red", linestyle=":", alpha=0.6)
    ax_fb.set_title(f"Magnitude — FIR {idx_b + 1}")
    ax_fb.set_xlabel("Frequência (Hz)")
    ax_fb.set_ylabel("Magnitude (dB)")
    ax_fb.set_ylim(-80.0, 5.0)
    ax_fb.grid(True)

# Coluna 3 da Figura 3(a): Comparação Direta Cascata FIR (FIR) vs. Cascata IIR (AP6)
f_aud, h_eq_f = calcular_resposta_frequencia(h_fir_eq, n_pontos=2048, fs=fs_audio)
_, h_iir_f = calcular_resposta_frequencia(b_iir_tot, a=a_iir_tot, n_pontos=2048, fs=fs_audio)

ax_cmp_mag = fig_3a.add_subplot(gs_3a[0, 3])
ax_cmp_mag.plot(f_aud, 20.0 * np.log10(np.maximum(np.abs(h_eq_f), 1e-5)), "k-", label="Cascata FIR (FIR)")
ax_cmp_mag.plot(f_aud, 20.0 * np.log10(np.maximum(np.abs(h_iir_f), 1e-5)), "r--", alpha=0.85, label="Cascata IIR (AP6)")
ax_cmp_mag.set_title("Magnitude: Cascata FIR vs. IIR (AP6)")
ax_cmp_mag.set_xlabel("Frequência (Hz)")
ax_cmp_mag.set_ylabel("Magnitude (dB)")
ax_cmp_mag.set_ylim(-80.0, 8.0)
ax_cmp_mag.grid(True)
ax_cmp_mag.legend(loc="lower left")

ax_cmp_ph = fig_3a.add_subplot(gs_3a[1, 3])
ax_cmp_ph.plot(f_aud, np.unwrap(np.angle(h_eq_f)), "k-", label="Fase Linear FIR (FIR)")
ax_cmp_ph.plot(f_aud, np.unwrap(np.angle(h_iir_f)), "r--", label="Fase Não-Linear IIR (AP6)")
ax_cmp_ph.set_title("Fase Desembrulhada: FIR vs. IIR")
ax_cmp_ph.set_xlabel("Frequência (Hz)")
ax_cmp_ph.set_ylabel("Fase (rad)")
ax_cmp_ph.grid(True)
ax_cmp_ph.legend()

ax_cmp_pz = fig_3a.add_subplot(gs_3a[2, 3])
z_tot_fir = np.concatenate([extrair_zeros_polos_fir(h_fir1)[0],
                            extrair_zeros_polos_fir(h_fir2)[0],
                            extrair_zeros_polos_fir(h_fir3)[0]])
plotar_polos_zeros_fir(z_tot_fir, len(h_fir_eq) - 1, ax_cmp_pz, titulo="PZ Cascata FIR Total (300 Polos em z=0)")

fig_3a.tight_layout()
fig_3a.savefig(os.path.join(pasta_res, "q3a_projeto_fir_vs_iir.png"), dpi=300)
plt.close(fig_3a)

# 3(b) e 3(c) Filtragem e Avaliação Quantitativa (FIR vs. IIR da AP6)
sinais_rec_fir = {}
sinais_rec_iir = {}
tabela_q3 = []

for sig2 in variancias_ruido:
    y_in = sinais_y[sig2]
    # Filtragem em cascata FIR (com compensação do atraso de grupo linear de 150 amostras)
    x_fir = filtrar_fir(h_fir_eq, y_in, compensar_atraso=True)
    # Filtragem em cascata IIR da AP6
    x_iir = filtrar_biquad_ap6(b_iir3, a_iir3,
                               filtrar_biquad_ap6(b_iir2, a_iir2,
                                                  filtrar_biquad_ap6(b_iir1, a_iir1, y_in)))
    sinais_rec_fir[sig2] = x_fir
    sinais_rec_iir[sig2] = x_iir

    mse_in = np.mean((y_in - x_audio) ** 2)
    mse_fir = np.mean((x_fir - x_audio) ** 2)
    mse_iir = np.mean((x_iir - x_audio) ** 2)

    snr_in = 10.0 * np.log10(pot_x / mse_in)
    snr_fir = 10.0 * np.log10(pot_x / mse_fir)
    snr_iir = 10.0 * np.log10(pot_x / mse_iir)

    tabela_q3.append({
        "sigma2": sig2,
        "snr_in": snr_in,
        "snr_iir": snr_iir,
        "snr_fir": snr_fir,
        "ganho_iir": snr_iir - snr_in,
        "ganho_fir": snr_fir - snr_in,
        "mse_in": mse_in,
        "mse_iir": mse_iir,
        "mse_fir": mse_fir,
    })

print("\nComparação Quantitativa: Entrada vs. IIR (AP6) vs. FIR (AP8)")
print(f"{'sigma^2':<8} | {'SNR In':<8} | {'SNR IIR':<8} | {'SNR FIR':<8} | {'Ganho IIR':<10} | {'Ganho FIR':<10} | {'MSE IIR':<11} | {'MSE FIR':<11}")
print("-" * 96)
for m in tabela_q3:
    print(f"{m['sigma2']:<8.2f} | {m['snr_in']:>7.2f} | {m['snr_iir']:>7.2f} | {m['snr_fir']:>7.2f} | "
          f"{m['ganho_iir']:>+9.2f} | {m['ganho_fir']:>+9.2f} | {m['mse_iir']:<11.4e} | {m['mse_fir']:<11.4e}")

# Figura 3(b): Comparação x(t), y(t), x_hat_FIR(t) e x_hat_IIR(t) no tempo (completo + zoom) e espectro
fig_3b, axs_3b = plt.subplots(3, 3, figsize=(17, 11))
freqs_fft = np.fft.rfftfreq(n_total, d=1.0 / fs_audio)
esp_x = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(x_audio)) / n_total, 1e-7))

for idx_s, sig2 in enumerate(variancias_ruido):
    y_in = sinais_y[sig2]
    x_fir = sinais_rec_fir[sig2]
    x_iir = sinais_rec_iir[sig2]

    esp_y = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(y_in)) / n_total, 1e-7))
    esp_fir = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(x_fir)) / n_total, 1e-7))
    esp_iir = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(x_iir)) / n_total, 1e-7))

    # Coluna 0: Sinal completo no domínio do tempo (sobrepondo y(t), x(t) e x_hat(t))
    axs_3b[idx_s, 0].plot(t_audio, y_in, color="#ff9896", alpha=0.55, label="Contaminado y(t)")
    axs_3b[idx_s, 0].plot(t_audio, x_audio, color="black", alpha=0.75, linewidth=0.9, label="Original x(t)")
    axs_3b[idx_s, 0].plot(t_audio, x_fir, color="#1f77b4", alpha=0.80, linewidth=0.8, label="Recuperado FIR")
    axs_3b[idx_s, 0].set_title(f"Sinal Completo no Tempo ($\\sigma^2 = {sig2}$)")
    axs_3b[idx_s, 0].set_xlabel("Tempo (s)")
    axs_3b[idx_s, 0].set_ylabel("Amplitude")
    axs_3b[idx_s, 0].grid(True)
    axs_3b[idx_s, 0].legend(loc="upper right", fontsize=7.5)

    # Coluna 1: Zoom temporal (30 ms) comparando x(t), y(t), x_hat_FIR(t) e x_hat_IIR(t)
    z_mask = (t_audio >= 1.00) & (t_audio <= 1.03)
    axs_3b[idx_s, 1].plot(t_audio[z_mask] * 1000.0, y_in[z_mask], color="#d62728", alpha=0.35, label="Contaminado y(t)")
    axs_3b[idx_s, 1].plot(t_audio[z_mask] * 1000.0, x_audio[z_mask], "k-", linewidth=1.6, label="Original x(t)")
    axs_3b[idx_s, 1].plot(t_audio[z_mask] * 1000.0, x_fir[z_mask], color="#1f77b4", linewidth=1.3, label="Recuperado FIR (FIR)")
    axs_3b[idx_s, 1].plot(t_audio[z_mask] * 1000.0, x_iir[z_mask], "g--", linewidth=1.0, alpha=0.85, label="Recuperado IIR (AP6)")
    axs_3b[idx_s, 1].set_title(f"Detalhe Temporal 30 ms ($\\sigma^2 = {sig2}$)")
    axs_3b[idx_s, 1].set_xlabel("Tempo (ms)")
    axs_3b[idx_s, 1].set_ylabel("Amplitude")
    axs_3b[idx_s, 1].grid(True)
    axs_3b[idx_s, 1].legend(loc="upper right", fontsize=7)

    # Coluna 2: Espectro de Magnitude comparando y(t), x(t), x_hat_FIR(t) e x_hat_IIR(t)
    axs_3b[idx_s, 2].plot(freqs_fft, esp_y, color="#ff9896", alpha=0.55, label="Contaminado y(t)")
    axs_3b[idx_s, 2].plot(freqs_fft, esp_x, color="black", alpha=0.65, label="Original x(t)")
    axs_3b[idx_s, 2].plot(freqs_fft, esp_iir, color="green", alpha=0.55, label="Recuperado IIR (AP6)")
    axs_3b[idx_s, 2].plot(freqs_fft, esp_fir, color="#1f77b4", alpha=0.85, label="Recuperado FIR (FIR)")
    axs_3b[idx_s, 2].axvline(100.0, color="red", linestyle=":", alpha=0.6)
    axs_3b[idx_s, 2].axvline(2000.0, color="red", linestyle=":", alpha=0.6)
    axs_3b[idx_s, 2].set_title(f"Espectro de Magnitude ($\\sigma^2 = {sig2}$)")
    axs_3b[idx_s, 2].set_xlabel("Frequência (Hz)")
    axs_3b[idx_s, 2].set_ylabel("Magnitude (dB)")
    axs_3b[idx_s, 2].set_ylim(-85.0, 5.0)
    axs_3b[idx_s, 2].grid(True)
    axs_3b[idx_s, 2].legend(loc="lower left", fontsize=7)

fig_3b.tight_layout()
fig_3b.savefig(os.path.join(pasta_res, "q3b_tempo_espectro_comparacao.png"), dpi=300)
plt.close(fig_3b)

# Figura 3(c): Painel Gráfico de Métricas Quantitativas (SNR e MSE/Potência Residual)
fig_3c, (ax_snr, ax_mse) = plt.subplots(1, 2, figsize=(13, 4.8))
pos_x = np.arange(len(variancias_ruido))
larg = 0.26

ax_snr.bar(pos_x - larg, [m["snr_in"] for m in tabela_q3], larg, color="#d62728", label="Sinal Contaminado y(t)")
ax_snr.bar(pos_x, [m["snr_iir"] for m in tabela_q3], larg, color="#2ca02c", label="Recuperado IIR (AP6)")
ax_snr.bar(pos_x + larg, [m["snr_fir"] for m in tabela_q3], larg, color="#1f77b4", label="Recuperado FIR (FIR)")
ax_snr.set_xticks(pos_x)
ax_snr.set_xticklabels([f"$\\sigma^2 = {v}$" for v in variancias_ruido])
ax_snr.set_ylabel("SNR (dB)")
ax_snr.set_title("Comparação de SNR: Contaminado vs. IIR (AP6) vs. FIR (FIR)")
ax_snr.grid(True)
ax_snr.legend()

ax_mse.bar(pos_x - larg, [m["mse_in"] for m in tabela_q3], larg, color="#d62728", label="Erro Entrada")
ax_mse.bar(pos_x, [m["mse_iir"] for m in tabela_q3], larg, color="#2ca02c", label="Ruído Residual IIR (AP6)")
ax_mse.bar(pos_x + larg, [m["mse_fir"] for m in tabela_q3], larg, color="#1f77b4", label="Ruído Residual FIR (FIR)")
ax_mse.set_yscale("log")
ax_mse.set_xticks(pos_x)
ax_mse.set_xticklabels([f"$\\sigma^2 = {v}$" for v in variancias_ruido])
ax_mse.set_ylabel("MSE / Potência do Ruído Residual (escala log)")
ax_mse.set_title("Potência do Ruído Residual (MSE)")
ax_mse.grid(True, which="both")
ax_mse.legend()

fig_3c.tight_layout()
fig_3c.savefig(os.path.join(pasta_res, "q3c_metricas_fir_vs_iir.png"), dpi=300)
plt.close(fig_3c)

# 3(e) Quantização dos coeficientes FIR em b in {2, 4, 8, 16} bits e comparação com AP6
bits_q3e = [16, 8, 4, 2]
cores_b = {16: "#1f77b4", 8: "#2ca02c", 4: "#ff7f0e", 2: "#d62728"}
y_ref_001 = sinais_y[0.01]

fig_3e = plt.figure(figsize=(17, 11))
gs_3e = fig_3e.add_gridspec(2, 4)
ax_q_casc = fig_3e.add_subplot(gs_3e[0, 0:2])
ax_q_dir = fig_3e.add_subplot(gs_3e[0, 2:4])

ax_q_casc.plot(f_aud, 20.0 * np.log10(np.maximum(np.abs(h_eq_f), 1e-5)), "k--", linewidth=1.6, label="Original (float64)")
ax_q_dir.plot(f_aud, 20.0 * np.log10(np.maximum(np.abs(h_eq_f), 1e-5)), "k--", linewidth=1.6, label="Original (float64)")

# Dados de referência da AP6 (sigma^2 = 0.01) para comparação direta
snr_ap6_sos = {16: 5.24, 8: 4.77, 4: -np.inf, 2: -np.inf}
snr_ap6_dir = {16: 5.24, 8: 5.01, 4: -np.inf, 2: -np.inf}

print("\nQuantização de Coeficientes no Sistema FIR (sigma^2 = 0.01) vs. IIR (AP6):")
print(f"{'Bits':<6} | {'FIR Cascata SNR':<16} | {'FIR Direta SNR':<16} | {'Polos FIR':<14} | {'IIR SOS (AP6)':<15} | {'IIR Direta (AP6)':<16}")
print("-" * 96)

for idx_b, b_val in enumerate(bits_q3e):
    # Quantização de cada filtro da cascata FIR
    h1_q = quantizar_coeficientes(h_fir1, b_val)
    h2_q = quantizar_coeficientes(h_fir2, b_val)
    h3_q = quantizar_coeficientes(h_fir3, b_val)
    h_casc_q = np.convolve(np.convolve(h1_q, h2_q), h3_q)

    # Quantização direta do filtro equivalente convoluído
    h_dir_q = quantizar_coeficientes(h_fir_eq, b_val)

    _, resp_casc_q = calcular_resposta_frequencia(h_casc_q, n_pontos=2048, fs=fs_audio)
    _, resp_dir_q = calcular_resposta_frequencia(h_dir_q, n_pontos=2048, fs=fs_audio)

    ax_q_casc.plot(f_aud, 20.0 * np.log10(np.maximum(np.abs(resp_casc_q), 1e-5)),
                   color=cores_b[b_val], label=f"{b_val} bits (Estável)")
    ax_q_dir.plot(f_aud, 20.0 * np.log10(np.maximum(np.abs(resp_dir_q), 1e-5)),
                  color=cores_b[b_val], label=f"{b_val} bits (Estável)")

    x_rec_cq = filtrar_fir(h_casc_q, y_ref_001, compensar_atraso=True)
    x_rec_dq = filtrar_fir(h_dir_q, y_ref_001, compensar_atraso=True)

    snr_cq = 10.0 * np.log10(pot_x / np.mean((x_rec_cq - x_audio) ** 2))
    snr_dq = 10.0 * np.log10(pot_x / np.mean((x_rec_dq - x_audio) ** 2))

    # Linha inferior da Figura 3(e): Diagramas de Polos e Zeros para TODOS os b in {16, 8, 4, 2} bits!
    ax_pz_b = fig_3e.add_subplot(gs_3e[1, idx_b])
    z1_q, p1_q = extrair_zeros_polos_fir(h1_q)
    z2_q, p2_q = extrair_zeros_polos_fir(h2_q)
    z3_q, p3_q = extrair_zeros_polos_fir(h3_q)
    z_all_q = np.concatenate([z1_q, z2_q, z3_q])
    p_all_q = p1_q + p2_q + p3_q
    plotar_polos_zeros_fir(z_all_q, p_all_q, ax_pz_b,
                           titulo=f"PZ Cascata FIR — {b_val} bits (SNR={snr_cq:.2f} dB)")

    str_iir_sos = f"{snr_ap6_sos[b_val]:.2f} dB" if np.isfinite(snr_ap6_sos[b_val]) else "INSTÁVEL"
    str_iir_dir = f"{snr_ap6_dir[b_val]:.2f} dB" if np.isfinite(snr_ap6_dir[b_val]) else "INSTÁVEL"
    print(f"{b_val:<6d} | {snr_cq:>12.2f} dB | {snr_dq:>12.2f} dB | {'z = 0 (Estável)':<14} | {str_iir_sos:<15} | {str_iir_dir:<16}")

ax_q_casc.set_title("Resposta em Frequência FIR Quantizada (Cascata de 3 Blocos)")
ax_q_casc.set_xlabel("Frequência (Hz)")
ax_q_casc.set_ylabel("Magnitude (dB)")
ax_q_casc.set_ylim(-85.0, 10.0)
ax_q_casc.grid(True)
ax_q_casc.legend(loc="lower left")

ax_q_dir.set_title("Resposta em Frequência FIR Quantizada (Filtro Equivalente Direto)")
ax_q_dir.set_xlabel("Frequência (Hz)")
ax_q_dir.set_ylabel("Magnitude (dB)")
ax_q_dir.set_ylim(-85.0, 10.0)
ax_q_dir.grid(True)
ax_q_dir.legend(loc="lower left")

fig_3e.tight_layout()
fig_3e.savefig(os.path.join(pasta_res, "q3e_quantizacao_fir_vs_iir.png"), dpi=300)
plt.close(fig_3e)

print("\nTodos os experimentos e figuras da Prática 8 (Filtros FIR) foram gerados com sucesso!")
