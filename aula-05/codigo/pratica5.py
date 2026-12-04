# GELE7317 - Processamento de Sinais I
# Aula Prática 5 (AP5) - Transformada de Cossenos Discreta (DCT)
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são investigadas a compactação espectral de energia e a compressão
# com perdas de sinais unidimensionais (áudio) e bidimensionais (imagens):
# 1. Compressão 1-D de handel.wav via DFT e DCT-II para r in {99.5%, 99.0%, 90.0%,
#    75.0%, 50.0%}, preservando simetria Hermitiana na DFT e comparando número de
#    coeficientes, taxa de compressão, MSE, SNR e qualidade perceptual.
# 2. Análise da concentração de energia 2-D da imagem sosias.jpg no domínio da DCT.
# 3. Compressão 2-D de sosias.jpg em blocos L x L (L in {8, 64}) para r in {95%, 50%}
#    e comparação com a compressão global na imagem inteira.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import soundfile as sf
from scipy.fft import dct, idct, dctn, idctn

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
    "lines.linewidth": 1.4
})


# ==============================================================================
# Funções Auxiliares de Compressão 1-D e 2-D
# ==============================================================================

def comprimir_dct_1d(x, fator_energia):
    """
    Comprime um sinal 1-D real x[n] retendo os menores K coeficientes da DCT-II
    ortonormal cuja energia acumulada atinge pelo menos `fator_energia` da energia total.
    """
    n_amostras = len(x)
    c_dct = dct(x, type=2, norm="ortho")
    energia = c_dct ** 2
    energia_total = np.sum(energia)

    ordem = np.argsort(energia)[::-1]
    energia_acum = np.cumsum(energia[ordem])
    k_retidos = int(np.searchsorted(energia_acum, fator_energia * energia_total, side="left")) + 1
    k_retidos = min(k_retidos, n_amostras)

    c_comp = np.zeros_like(c_dct)
    c_comp[ordem[:k_retidos]] = c_dct[ordem[:k_retidos]]
    x_rec = idct(c_comp, type=2, norm="ortho")
    return x_rec, k_retidos, c_dct, c_comp


def comprimir_dft_1d_hermitiano(x, fator_energia):
    """
    Comprime um sinal 1-D real x[n] via DFT ortonormal preservando estritamente
    os pares conjugados Hermitianos (k, N - k), garantindo reconstrução real exata
    e validade rigorosa do teorema de Parseval.
    Retorna o sinal reconstruído e o número total de coeficientes escalares/bins retidos.
    """
    n_amostras = len(x)
    c_dft = np.fft.fft(x, norm="ortho")
    energia_bins = np.abs(c_dft) ** 2
    energia_total = np.sum(energia_bins)

    # Agrupa em modos reais independentes: DC (custo 1), pares conjugados (custo 2) e Nyquist se N par
    modos_indices = [[0]]
    modos_energia = [energia_bins[0]]
    modos_custo = [1]

    meio = (n_amostras - 1) // 2
    for k in range(1, meio + 1):
        modos_indices.append([k, n_amostras - k])
        modos_energia.append(energia_bins[k] + energia_bins[n_amostras - k])
        modos_custo.append(2)

    if n_amostras % 2 == 0:
        idx_nyq = n_amostras // 2
        modos_indices.append([idx_nyq])
        modos_energia.append(energia_bins[idx_nyq])
        modos_custo.append(1)

    modos_energia = np.array(modos_energia)
    modos_custo = np.array(modos_custo)

    # Ordena modos por densidade de energia por grau de liberdade real
    densidade = modos_energia / modos_custo
    ordem_modos = np.argsort(densidade)[::-1]
    energia_acum = np.cumsum(modos_energia[ordem_modos])
    num_modos = int(np.searchsorted(energia_acum, fator_energia * energia_total, side="left")) + 1
    num_modos = min(num_modos, len(ordem_modos))

    c_comp = np.zeros_like(c_dft)
    bins_retidos = 0
    for idx_m in ordem_modos[:num_modos]:
        for b_idx in modos_indices[idx_m]:
            c_comp[b_idx] = c_dft[b_idx]
        bins_retidos += int(modos_custo[idx_m])

    x_rec = np.fft.ifft(c_comp, norm="ortho").real
    return x_rec, bins_retidos, c_dft, c_comp


def comprimir_orcamento_fixo_1d(x, k_escalares):
    """
    Compara DCT-II e DFT sob exatamente o mesmo orçamento de K escalares reais retidos,
    permitindo traçar curvas contínuas de taxa-distorção (MSE e SNR vs. Taxa de Compressão).
    """
    n_amostras = len(x)
    k_escalares = max(2, min(int(k_escalares), n_amostras))

    # DCT-II com K coeficientes
    c_dct = dct(x, type=2, norm="ortho")
    ordem_dct = np.argsort(c_dct ** 2)[::-1]
    c_dct_k = np.zeros_like(c_dct)
    c_dct_k[ordem_dct[:k_escalares]] = c_dct[ordem_dct[:k_escalares]]
    x_dct = idct(c_dct_k, type=2, norm="ortho")

    # DFT Hermitiana com até K escalares reais (K//2 pares conjugados)
    c_dft = np.fft.fft(x, norm="ortho")
    meio = (n_amostras - 1) // 2
    energias_pares = np.abs(c_dft[1:meio + 1]) ** 2
    ordem_pares = np.argsort(energias_pares)[::-1]
    n_pares = min(k_escalares // 2, len(ordem_pares))

    c_dft_k = np.zeros_like(c_dft)
    if k_escalares % 2 == 1:
        c_dft_k[0] = c_dft[0]
    bins_pos = ordem_pares[:n_pares] + 1
    c_dft_k[bins_pos] = c_dft[bins_pos]
    c_dft_k[n_amostras - bins_pos] = c_dft[n_amostras - bins_pos]
    x_dft = np.fft.ifft(c_dft_k, norm="ortho").real

    return np.mean((x - x_dct) ** 2), np.mean((x - x_dft) ** 2)


def comprimir_imagem_blocos_dct(img, tam_bloco, fator_energia):
    """
    Comprime uma imagem 2-D em escala de cinza dividindo-a em blocos L x L (com
    extensão simétrica nas bordas caso H ou W não sejam múltiplos exatos de L) e
    retendo em cada bloco os coeficientes que concentram `fator_energia` da energia local.
    """
    alt, larg = img.shape
    pad_h = (tam_bloco - (alt % tam_bloco)) % tam_bloco
    pad_w = (tam_bloco - (larg % tam_bloco)) % tam_bloco
    img_pad = np.pad(img, ((0, pad_h), (0, pad_w)), mode="edge")
    alt_p, larg_p = img_pad.shape

    img_rec_pad = np.zeros_like(img_pad)
    coefs_mantidos = 0
    total_coefs_grade = alt_p * larg_p

    for lin in range(0, alt_p, tam_bloco):
        for col in range(0, larg_p, tam_bloco):
            bloco = img_pad[lin:lin + tam_bloco, col:col + tam_bloco]
            b_dct = dctn(bloco, type=2, norm="ortho")
            b_ener = (b_dct ** 2).ravel()
            ener_tot = np.sum(b_ener)

            if ener_tot == 0.0:
                k_b = 1
                b_comp = np.zeros_like(b_ener)
            else:
                ordem = np.argsort(b_ener)[::-1]
                acum = np.cumsum(b_ener[ordem])
                k_b = int(np.searchsorted(acum, fator_energia * ener_tot, side="left")) + 1
                k_b = min(k_b, b_ener.size)
                b_comp = np.zeros_like(b_ener)
                b_comp[ordem[:k_b]] = b_dct.ravel()[ordem[:k_b]]

            img_rec_pad[lin:lin + tam_bloco, col:col + tam_bloco] = idctn(
                b_comp.reshape(tam_bloco, tam_bloco), type=2, norm="ortho"
            )
            coefs_mantidos += k_b

    img_rec = np.clip(img_rec_pad[:alt, :larg], 0.0, 1.0)
    mse = float(np.mean((img - img_rec) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-15)))
    perc = 100.0 * coefs_mantidos / total_coefs_grade
    cr = total_coefs_grade / max(coefs_mantidos, 1)
    return img_rec, coefs_mantidos, perc, cr, mse, psnr


def comprimir_imagem_global_dct(img, fator_energia):
    """Comprime a imagem inteira aplicando limiar de energia na DCT 2-D global."""
    total_px = img.size
    c_global = dctn(img, type=2, norm="ortho")
    ener = (c_global ** 2).ravel()
    ener_tot = np.sum(ener)

    ordem = np.argsort(ener)[::-1]
    acum = np.cumsum(ener[ordem])
    k_ret = int(np.searchsorted(acum, fator_energia * ener_tot, side="left")) + 1
    k_ret = min(k_ret, total_px)

    c_comp = np.zeros_like(ener)
    c_comp[ordem[:k_ret]] = c_global.ravel()[ordem[:k_ret]]
    img_rec = np.clip(idctn(c_comp.reshape(img.shape), type=2, norm="ortho"), 0.0, 1.0)

    mse = float(np.mean((img - img_rec) ** 2))
    psnr = float(10.0 * np.log10(1.0 / max(mse, 1e-15)))
    perc = 100.0 * k_ret / total_px
    cr = total_px / max(k_ret, 1)
    return img_rec, k_ret, perc, cr, mse, psnr


# ==============================================================================
# Questão 1: Compressão 1-D (Áudio handel.wav) — DFT vs. DCT
# ==============================================================================
print("=" * 72)
print("Questão 1: Compressão 1-D do Áudio handel.wav (DFT vs. DCT)")
print("=" * 72)

caminho_handel = os.path.join(pasta_dados, "handel.wav")
audio, fs_audio = sf.read(caminho_handel)
audio = audio.astype(np.float64)
n_audio = len(audio)
pot_audio = float(np.mean(audio ** 2))
energia_audio = float(np.sum(audio ** 2))

fatores_r_1d = [0.995, 0.990, 0.900, 0.750, 0.500]
resultados_q1 = []
sinais_q1 = {}

print(f"Sinal handel.wav: N = {n_audio} amostras, fs = {fs_audio} Hz, duração = {n_audio/fs_audio:.2f} s")
print(f"{'r (%)':<7} | {'K_DCT':<7} | {'%DCT':<6} | {'CR_DCT':<7} | {'MSE_DCT':<10} | {'K_DFT':<7} | {'%DFT':<6} | {'CR_DFT':<7} | {'MSE_DFT':<10}")
print("-" * 92)

for r_val in fatores_r_1d:
    x_dct, k_dct, c_dct_full, _ = comprimir_dct_1d(audio, r_val)
    x_dft, k_dft, c_dft_full, _ = comprimir_dft_1d_hermitiano(audio, r_val)

    mse_dct = float(np.mean((audio - x_dct) ** 2))
    mse_dft = float(np.mean((audio - x_dft) ** 2))
    snr_dct = float(10.0 * np.log10(pot_audio / mse_dct))
    snr_dft = float(10.0 * np.log10(pot_audio / mse_dft))

    perc_dct = 100.0 * k_dct / n_audio
    perc_dft = 100.0 * k_dft / n_audio
    cr_dct = n_audio / k_dct
    cr_dft = n_audio / k_dft

    sinais_q1[r_val] = {"dct": x_dct, "dft": x_dft}
    resultados_q1.append({
        "r": r_val,
        "k_dct": k_dct, "perc_dct": perc_dct, "cr_dct": cr_dct, "mse_dct": mse_dct, "snr_dct": snr_dct,
        "k_dft": k_dft, "perc_dft": perc_dft, "cr_dft": cr_dft, "mse_dft": mse_dft, "snr_dft": snr_dft,
    })

    print(f"{r_val*100:6.1f}% | {k_dct:<7d} | {perc_dct:5.2f}% | {cr_dct:6.2f}x | {mse_dct:<10.3e} | "
          f"{k_dft:<7d} | {perc_dft:5.2f}% | {cr_dft:6.2f}x | {mse_dft:<10.3e}")

# Varredura contínua de taxa de compressão CR = N / K para curva MSE vs. CR
crs_continuos = np.logspace(np.log10(1.5), np.log10(60.0), 28)
mse_curva_dct, mse_curva_dft = [], []
snr_curva_dct, snr_curva_dft = [], []
for cr_c in crs_continuos:
    k_orc = int(round(n_audio / cr_c))
    m_dct, m_dft = comprimir_orcamento_fixo_1d(audio, k_orc)
    mse_curva_dct.append(m_dct)
    mse_curva_dft.append(m_dft)
    snr_curva_dct.append(10.0 * np.log10(pot_audio / m_dct))
    snr_curva_dft.append(10.0 * np.log10(pot_audio / m_dft))

# Figura 1A: Métricas Quantitativas 1-D (Coeficientes, MSE vs CR, SNR vs CR, Compactação)
fig1a, axs1a = plt.subplots(2, 2, figsize=(14, 10))

r_pct = [d["r"] * 100.0 for d in resultados_q1]
axs1a[0, 0].plot(r_pct, [d["perc_dct"] for d in resultados_q1], "o-", color="#1f77b4", label="DCT-II")
axs1a[0, 0].plot(r_pct, [d["perc_dft"] for d in resultados_q1], "s--", color="#d62728", label="DFT (escalares reais)")
for d in resultados_q1:
    axs1a[0, 0].annotate(f"{d['perc_dct']:.1f}%", (d["r"]*100, d["perc_dct"]),
                         textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.5, color="#1f77b4")
    axs1a[0, 0].annotate(f"{d['perc_dft']:.1f}%", (d["r"]*100, d["perc_dft"]),
                         textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color="#d62728")
axs1a[0, 0].set_title("Quantidade de Coeficientes Necessários vs. Energia Retida (r)")
axs1a[0, 0].set_xlabel("Fator de Energia Retida r (%)")
axs1a[0, 0].set_ylabel("Coeficientes Escalares Necessários (% de N)")
axs1a[0, 0].set_ylim(0, 75)
axs1a[0, 0].grid(True)
axs1a[0, 0].legend()

# MSE vs. Taxa de Compressão (CR = N / K)
axs1a[0, 1].semilogy(crs_continuos, mse_curva_dct, "-", color="#1f77b4", alpha=0.65, label="Curva Taxa-Distorção DCT-II")
axs1a[0, 1].semilogy(crs_continuos, mse_curva_dft, "--", color="#d62728", alpha=0.65, label="Curva Taxa-Distorção DFT")
axs1a[0, 1].semilogy([d["cr_dct"] for d in resultados_q1], [d["mse_dct"] for d in resultados_q1],
                     "o", color="#1f77b4", markersize=7, label="Pontos r (DCT-II)")
axs1a[0, 1].semilogy([d["cr_dft"] for d in resultados_q1], [d["mse_dft"] for d in resultados_q1],
                     "s", color="#d62728", markersize=7, label="Pontos r (DFT)")
for d in resultados_q1:
    axs1a[0, 1].annotate(f"{d['r']*100:.1f}%", (d["cr_dct"], d["mse_dct"]),
                         textcoords="offset points", xytext=(5, -3), fontsize=7, color="#1f77b4")
axs1a[0, 1].set_title("Erro Quadrático Médio (MSE) vs. Taxa de Compressão (CR)")
axs1a[0, 1].set_xlabel("Taxa de Compressão (CR = N / K)")
axs1a[0, 1].set_ylabel("MSE (escala logarítmica)")
axs1a[0, 1].set_xlim(1, 58)
axs1a[0, 1].grid(True, which="both")
axs1a[0, 1].legend(loc="lower right")

# SNR vs. Taxa de Compressão
axs1a[1, 0].plot(crs_continuos, snr_curva_dct, "-", color="#1f77b4", alpha=0.7, label="DCT-II (mesmo CR)")
axs1a[1, 0].plot(crs_continuos, snr_curva_dft, "--", color="#d62728", alpha=0.7, label="DFT (mesmo CR)")
axs1a[1, 0].plot([d["cr_dct"] for d in resultados_q1], [d["snr_dct"] for d in resultados_q1], "o", color="#1f77b4", markersize=7)
axs1a[1, 0].plot([d["cr_dft"] for d in resultados_q1], [d["snr_dft"] for d in resultados_q1], "s", color="#d62728", markersize=7)
axs1a[1, 0].set_title("Qualidade de Reconstrução (SNR) vs. Taxa de Compressão")
axs1a[1, 0].set_xlabel("Taxa de Compressão (CR = N / K)")
axs1a[1, 0].set_ylabel("SNR (dB)")
axs1a[1, 0].set_xlim(1, 58)
axs1a[1, 0].grid(True)
axs1a[1, 0].legend()

# Curva de Compactação de Energia Acumulada
ener_dct_ord = np.sort(c_dct_full ** 2)[::-1]
ener_dft_ord = np.sort(np.abs(c_dft_full) ** 2)[::-1]
eixo_pct_1d = np.arange(1, n_audio + 1) * (100.0 / n_audio)
axs1a[1, 1].plot(eixo_pct_1d, np.cumsum(ener_dct_ord) / energia_audio * 100.0, color="#1f77b4", label="DCT-II")
axs1a[1, 1].plot(eixo_pct_1d, np.cumsum(ener_dft_ord) / energia_audio * 100.0, "--", color="#d62728", label="DFT")
for lim_r in [50, 75, 90, 99]:
    axs1a[1, 1].axhline(lim_r, color="gray", linestyle=":", alpha=0.5)
axs1a[1, 1].set_xlim(0, 50)
axs1a[1, 1].set_ylim(40, 101)
axs1a[1, 1].set_title("Compactação de Energia Espectral Acumulada (handel.wav)")
axs1a[1, 1].set_xlabel("Frações de Coeficientes Ordenados (% de N)")
axs1a[1, 1].set_ylabel("Energia Acumulada (%)")
axs1a[1, 1].grid(True)
axs1a[1, 1].legend(loc="lower right")

fig1a.tight_layout()
fig1a.savefig(os.path.join(pasta_res, "q1_metricas_compressao_1d.png"), dpi=300)
plt.close(fig1a)

# Figura 1B: Comparação Temporal dos Sinais Comprimidos e Resíduos para TODOS os 5 fatores r
fig1b, axs1b = plt.subplots(5, 2, figsize=(15, 13), sharex=True)
ini_z, fim_z = 8200, 8480  # trecho vocal rico em harmônicos (~34 ms em t ~ 1.0 s)
t_ms = np.arange(ini_z, fim_z) / fs_audio * 1000.0

for idx_r, d in enumerate(resultados_q1):
    r_v = d["r"]
    x_d = sinais_q1[r_v]["dct"]
    x_f = sinais_q1[r_v]["dft"]

    axs1b[idx_r, 0].plot(t_ms, audio[ini_z:fim_z], color="black", alpha=0.65, linewidth=1.5, label="Original")
    axs1b[idx_r, 0].plot(t_ms, x_d[ini_z:fim_z], "--", color="#1f77b4", linewidth=1.2,
                         label=f"DCT (CR={d['cr_dct']:.1f}x)")
    axs1b[idx_r, 0].plot(t_ms, x_f[ini_z:fim_z], ":", color="#d62728", linewidth=1.2,
                         label=f"DFT (CR={d['cr_dft']:.1f}x)")
    axs1b[idx_r, 0].set_title(f"Sinal Original vs. Comprimidos — r = {r_v*100:.1f}% (SNR={d['snr_dct']:.1f} dB)")
    axs1b[idx_r, 0].set_ylabel("Amplitude")
    axs1b[idx_r, 0].grid(True)
    axs1b[idx_r, 0].legend(loc="upper right", fontsize=7.5)

    axs1b[idx_r, 1].plot(t_ms, audio[ini_z:fim_z] - x_d[ini_z:fim_z], color="#1f77b4", alpha=0.85,
                         label=f"Erro DCT (MSE={d['mse_dct']:.2e})")
    axs1b[idx_r, 1].plot(t_ms, audio[ini_z:fim_z] - x_f[ini_z:fim_z], color="#d62728", alpha=0.75,
                         label=f"Erro DFT (MSE={d['mse_dft']:.2e})")
    axs1b[idx_r, 1].set_title(f"Erro Instantâneo x[n] - x_hat[n] — r = {r_v*100:.1f}%")
    axs1b[idx_r, 1].set_ylabel("Erro")
    axs1b[idx_r, 1].grid(True)
    axs1b[idx_r, 1].legend(loc="upper right", fontsize=7.5)

axs1b[4, 0].set_xlabel("Tempo (ms)")
axs1b[4, 1].set_xlabel("Tempo (ms)")
fig1b.tight_layout()
fig1b.savefig(os.path.join(pasta_res, "q1_comparacao_sinais_1d.png"), dpi=300)
plt.close(fig1b)


# ==============================================================================
# Questão 2: Análise de Energia 2-D da Imagem sosias.jpg via DCT
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 2: Análise de Energia 2-D da Imagem sosias.jpg no Domínio DCT")
print("=" * 72)

caminho_sosias = os.path.join(pasta_dados, "sosias.jpg")
img_raw = plt.imread(caminho_sosias).astype(np.float64)
if img_raw.max() > 1.0:
    img_raw /= 255.0

if img_raw.ndim == 3:
    img_gray = 0.299 * img_raw[:, :, 0] + 0.587 * img_raw[:, :, 1] + 0.114 * img_raw[:, :, 2]
else:
    img_gray = img_raw

alt_img, larg_img = img_gray.shape
total_pixels = img_gray.size

dct_2d = dctn(img_gray, type=2, norm="ortho")
energia_2d = dct_2d ** 2
energia_total_2d = float(np.sum(energia_2d))
frac_dc = float(energia_2d[0, 0] / energia_total_2d * 100.0)

ener_2d_ord = np.sort(energia_2d.ravel())[::-1]
raz_acum_2d = np.cumsum(ener_2d_ord) / energia_total_2d
pct_coefs_2d = np.arange(1, total_pixels + 1) * (100.0 / total_pixels)

print(f"Dimensões de sosias.jpg: {alt_img} x {larg_img} ({total_pixels} pixels)")
print(f"Energia do único coeficiente DC X[0,0]: {frac_dc:.2f}% da energia total da imagem!")
for alvo in [0.50, 0.75, 0.90, 0.95, 0.99, 0.995]:
    k_nec = int(np.searchsorted(raz_acum_2d, alvo, side="left")) + 1
    print(f"  {alvo*100:5.1f}% da energia total -> {k_nec:6d} coeficientes ({100.0*k_nec/total_pixels:6.3f}% dos pixels)")

fig2, axs2 = plt.subplots(2, 2, figsize=(14, 10))

axs2[0, 0].imshow(img_gray, cmap="gray", vmin=0.0, vmax=1.0)
axs2[0, 0].set_title(f"Imagem Original sosias.jpg ({alt_img}x{larg_img} pixels)")
axs2[0, 0].axis("off")

im_full = axs2[0, 1].imshow(np.log10(1.0 + np.abs(dct_2d)), cmap="magma", aspect="auto")
axs2[0, 1].set_title("Espectro Completo DCT 2-D: log10(1 + |X_DCT(u, v)|)")
axs2[0, 1].set_xlabel("Frequência Espacial Horizontal (v)")
axs2[0, 1].set_ylabel("Frequência Espacial Vertical (u)")
fig2.colorbar(im_full, ax=axs2[0, 1], fraction=0.046, pad=0.04)

im_zoom = axs2[1, 0].imshow(np.log10(1.0 + np.abs(dct_2d[:100, :100])), cmap="viridis")
axs2[1, 0].set_title(f"Zoom 100x100 Baixas Frequências (DC concentra {frac_dc:.1f}% da energia)")
axs2[1, 0].set_xlabel("Índice Horizontal v (0..99)")
axs2[1, 0].set_ylabel("Índice Vertical u (0..99)")
fig2.colorbar(im_zoom, ax=axs2[1, 0], fraction=0.046, pad=0.04)

limite_plot = int(min(total_pixels, round(0.02 * total_pixels)))
axs2[1, 1].plot(pct_coefs_2d[:limite_plot], raz_acum_2d[:limite_plot] * 100.0, color="#1f77b4", linewidth=2.0)
for nivel, cor_n in [(90.0, "#2ca02c"), (95.0, "#ff7f0e"), (99.0, "#d62728")]:
    k_n = int(np.searchsorted(raz_acum_2d, nivel / 100.0, side="left")) + 1
    pct_n = 100.0 * k_n / total_pixels
    axs2[1, 1].axhline(nivel, color=cor_n, linestyle="--", alpha=0.8,
                       label=f"{nivel:.0f}% energia ({k_n} coefs = {pct_n:.3f}%)")
axs2[1, 1].set_xlim(0, 1.2)
axs2[1, 1].set_ylim(75, 100.5)
axs2[1, 1].set_title("Curva de Concentração de Energia da DCT 2-D")
axs2[1, 1].set_xlabel("Porcentagem de Coeficientes Retidos (%)")
axs2[1, 1].set_ylabel("Energia Acumulada (%)")
axs2[1, 1].grid(True)
axs2[1, 1].legend(loc="lower right")

fig2.tight_layout()
fig2.savefig(os.path.join(pasta_res, "q2_energia_dct_2d.png"), dpi=300)
plt.close(fig2)


# ==============================================================================
# Questão 3: Compressão 2-D em Blocos L x L (L in {8, 64}, r in {95%, 50%})
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 3: Compressão 2-D em Blocos L x L vs. Imagem Inteira")
print("=" * 72)

blocos_lista = [8, 64]
fatores_r_2d = [0.95, 0.50]
rec_blocos = {}
metricas_q3 = {}

for tam_l in blocos_lista:
    for r_2d in fatores_r_2d:
        rec_i, k_m, perc_m, cr_m, mse_m, psnr_m = comprimir_imagem_blocos_dct(img_gray, tam_l, r_2d)
        rec_blocos[(tam_l, r_2d)] = rec_i
        metricas_q3[(tam_l, r_2d)] = {
            "k": k_m, "perc": perc_m, "cr": cr_m, "mse": mse_m, "psnr": psnr_m
        }
        print(f"Blocos {tam_l:2d}x{tam_l:<2d} | r = {r_2d*100:4.0f}% -> Coefs: {k_m:7d} ({perc_m:5.2f}%, CR={cr_m:5.1f}x) | "
              f"MSE = {mse_m:.4e} | PSNR = {psnr_m:5.2f} dB")

# Comparação com compressão global na imagem inteira (justificando o enunciado)
rec_glob_95, k_g95, p_g95, cr_g95, mse_g95, psnr_g95 = comprimir_imagem_global_dct(img_gray, 0.95)
rec_glob_50, k_g50, p_g50, cr_g50, mse_g50, psnr_g50 = comprimir_imagem_global_dct(img_gray, 0.50)
print(f"Global Inteira | r =  95% -> Coefs: {k_g95:7d} ({p_g95:5.3f}%, CR={cr_g95:6.1f}x) | MSE = {mse_g95:.4e} | PSNR = {psnr_g95:5.2f} dB")
print(f"Global Inteira | r =  50% -> Coefs: {k_g50:7d} ({p_g50:5.4f}%, CR={cr_g50:6.1f}x) | MSE = {mse_g50:.4e} | PSNR = {psnr_g50:5.2f} dB")

# Figura 3A: Painel Completo Original + Global + 4 Combinações de Blocos (2x3)
fig3a, axs3a = plt.subplots(2, 3, figsize=(16, 9.5))

axs3a[0, 0].imshow(img_gray, cmap="gray", vmin=0.0, vmax=1.0)
axs3a[0, 0].set_title(f"Original sosias.jpg ({alt_img}x{larg_img})\n100% dos coeficientes")
axs3a[0, 0].axis("off")

for idx_r, r_2d in enumerate(fatores_r_2d):
    m8 = metricas_q3[(8, r_2d)]
    axs3a[0, idx_r + 1].imshow(rec_blocos[(8, r_2d)], cmap="gray", vmin=0.0, vmax=1.0)
    axs3a[0, idx_r + 1].set_title(
        f"Blocos 8x8 — r = {r_2d*100:.0f}%\n"
        f"Coefs: {m8['perc']:.2f}% (CR={m8['cr']:.1f}x) | MSE={m8['mse']:.2e} | PSNR={m8['psnr']:.1f} dB"
    )
    axs3a[0, idx_r + 1].axis("off")

axs3a[1, 0].imshow(rec_glob_95, cmap="gray", vmin=0.0, vmax=1.0)
axs3a[1, 0].set_title(
    f"DCT Imagem Inteira — r = 95%\n"
    f"Coefs: {p_g95:.3f}% ({k_g95} coefs) | MSE={mse_g95:.2e} | PSNR={psnr_g95:.1f} dB"
)
axs3a[1, 0].axis("off")

for idx_r, r_2d in enumerate(fatores_r_2d):
    m64 = metricas_q3[(64, r_2d)]
    axs3a[1, idx_r + 1].imshow(rec_blocos[(64, r_2d)], cmap="gray", vmin=0.0, vmax=1.0)
    axs3a[1, idx_r + 1].set_title(
        f"Blocos 64x64 — r = {r_2d*100:.0f}%\n"
        f"Coefs: {m64['perc']:.2f}% (CR={m64['cr']:.1f}x) | MSE={m64['mse']:.2e} | PSNR={m64['psnr']:.1f} dB"
    )
    axs3a[1, idx_r + 1].axis("off")

fig3a.tight_layout()
fig3a.savefig(os.path.join(pasta_res, "q3_imagens_comprimidas_blocos.png"), dpi=300)
plt.close(fig3a)

# Figura 3B: Zoom de Artefatos Visuais (Blocking vs. Ringing/Blurring) e Mapas de Erro Absoluto
fig3b, axs3b = plt.subplots(2, 4, figsize=(16, 8))
r0, r1 = alt_img // 5, alt_img // 5 + 160
c0, c1 = larg_img // 3, larg_img // 3 + 160

zooms = [
    ("Detalhe Original", img_gray[r0:r1, c0:c1]),
    ("Detalhe 8x8 (r=95%)", rec_blocos[(8, 0.95)][r0:r1, c0:c1]),
    ("Detalhe 8x8 (r=50% — Blocagem)", rec_blocos[(8, 0.50)][r0:r1, c0:c1]),
    ("Detalhe 64x64 (r=50% — Borramento/Ringing)", rec_blocos[(64, 0.50)][r0:r1, c0:c1]),
]
for idx_z, (tit_z, sub_img) in enumerate(zooms):
    axs3b[0, idx_z].imshow(sub_img, cmap="gray", vmin=0.0, vmax=1.0)
    axs3b[0, idx_z].set_title(tit_z, fontsize=9.5)
    axs3b[0, idx_z].axis("off")

pares_erro = [(8, 0.95), (8, 0.50), (64, 0.95), (64, 0.50)]
for idx_e, (l_e, r_e) in enumerate(pares_erro):
    mapa_err = np.abs(img_gray - rec_blocos[(l_e, r_e)])
    im_e = axs3b[1, idx_e].imshow(mapa_err, cmap="inferno", vmin=0.0, vmax=0.22)
    axs3b[1, idx_e].set_title(f"Erro |I - I_hat| — {l_e}x{l_e} (r={r_e*100:.0f}%)\nMSE = {metricas_q3[(l_e, r_e)]['mse']:.2e}", fontsize=9.5)
    axs3b[1, idx_e].axis("off")
    fig3b.colorbar(im_e, ax=axs3b[1, idx_e], fraction=0.046, pad=0.03)

fig3b.tight_layout()
fig3b.savefig(os.path.join(pasta_res, "q3_zoom_artefatos_erros.png"), dpi=300)
plt.close(fig3b)

# Figura 3C: Quantidade de Coeficientes e MSE / PSNR pela Taxa de Compressão e Tamanho de Bloco
r_sweep_2d = [0.50, 0.70, 0.85, 0.90, 0.95, 0.98, 0.99]
curvas_2d = {8: {"cr": [], "mse": [], "psnr": [], "perc": []},
             64: {"cr": [], "mse": [], "psnr": [], "perc": []}}
for tam_l in [8, 64]:
    for rv in r_sweep_2d:
        _, _, pm, crm, msem, psnrm = comprimir_imagem_blocos_dct(img_gray, tam_l, rv)
        curvas_2d[tam_l]["perc"].append(pm)
        curvas_2d[tam_l]["cr"].append(crm)
        curvas_2d[tam_l]["mse"].append(msem)
        curvas_2d[tam_l]["psnr"].append(psnrm)

fig3c, axs3c = plt.subplots(1, 3, figsize=(16, 4.8))

# Barras comparativas das 4 combinações pedidas no enunciado
rotulos_b = ["8x8\n(r=95%)", "8x8\n(r=50%)", "64x64\n(r=95%)", "64x64\n(r=50%)"]
chaves_b = [(8, 0.95), (8, 0.50), (64, 0.95), (64, 0.50)]
cores_bar = ["#1f77b4", "#6baed6", "#d62728", "#fc9272"]
vals_perc = [metricas_q3[k]["perc"] for k in chaves_b]
barras = axs3c[0].bar(rotulos_b, vals_perc, color=cores_bar, edgecolor="black", linewidth=0.7)
for b_obj, k_ch in zip(barras, chaves_b):
    h_b = b_obj.get_height()
    axs3c[0].text(b_obj.get_x() + b_obj.get_width() / 2.0, h_b + 0.06,
                  f"{h_b:.2f}%\n({metricas_q3[k_ch]['k']} coefs)", ha="center", va="bottom", fontsize=7.5)
axs3c[0].set_ylim(0, max(vals_perc) * 1.30)
axs3c[0].set_title("Coeficientes Necessários por Bloco e Fator r")
axs3c[0].set_ylabel("Coeficientes Retidos (% do total)")
axs3c[0].grid(True, axis="y")

# MSE vs. Taxa de Compressão por tamanho de bloco
axs3c[1].semilogy(curvas_2d[8]["cr"], curvas_2d[8]["mse"], "o-", color="#1f77b4", label="Blocos 8x8 (Padrão JPEG)")
axs3c[1].semilogy(curvas_2d[64]["cr"], curvas_2d[64]["mse"], "s--", color="#d62728", label="Blocos 64x64")
for tam_l, cor_l in [(8, "#1f77b4"), (64, "#d62728")]:
    for rv in [0.95, 0.50]:
        mk = metricas_q3[(tam_l, rv)]
        axs3c[1].plot(mk["cr"], mk["mse"], "*", color=cor_l, markersize=11)
        axs3c[1].annotate(f"r={rv*100:.0f}%", (mk["cr"], mk["mse"]),
                          textcoords="offset points", xytext=(4, 4), fontsize=7.5, color=cor_l)
axs3c[1].set_title("MSE vs. Taxa de Compressão e Tamanho do Bloco")
axs3c[1].set_xlabel("Taxa de Compressão (CR)")
axs3c[1].set_ylabel("Erro Quadrático Médio — MSE (log)")
axs3c[1].grid(True, which="both")
axs3c[1].legend()

# PSNR vs. Taxa de Compressão
axs3c[2].plot(curvas_2d[8]["cr"], curvas_2d[8]["psnr"], "o-", color="#1f77b4", label="Blocos 8x8")
axs3c[2].plot(curvas_2d[64]["cr"], curvas_2d[64]["psnr"], "s--", color="#d62728", label="Blocos 64x64")
axs3c[2].set_title("Qualidade Objetiva (PSNR) vs. Taxa de Compressão")
axs3c[2].set_xlabel("Taxa de Compressão (CR)")
axs3c[2].set_ylabel("PSNR (dB)")
axs3c[2].grid(True)
axs3c[2].legend()

fig3c.tight_layout()
fig3c.savefig(os.path.join(pasta_res, "q3_metricas_blocos_mse_cr.png"), dpi=300)
plt.close(fig3c)

print("\nTodos os experimentos e figuras da Prática 5 (DCT) foram concluídos com sucesso!")
