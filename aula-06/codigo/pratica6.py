# GELE7317 - Processamento de Sinais I
# Aula Prática 6 (AP6) - Transformadas de Wavelets
# Autores: Clael Vítor, Arthur Machado, Leonardo Martins
#
# Nesta prática são desenvolvidos os experimentos completos sobre códigos ortogonais
# de Walsh-Hadamard em sistemas CDMA e análise multirresolução via Transformadas de Wavelets:
# 1. Multiplexação CDMA de 3 usuários com códigos de Hadamard de comprimento 8:
#    sinais no tempo e espectros antes/após espalhamento, recepção em canal AWGN,
#    recuperação vetorial, curvas de BER vs. sigma^2 e degradação sob distorção C_hat = C + W.
# 2. Síntese teórica sobre Transformadas de Wavelets, MRA de Mallat e bancos de filtros.
# 3. Análise de transientes em sinal não estacionário com wavelet biorretogonal 7-9 (bior4.4),
#    coeficientes e respostas dos filtros de análise/síntese e DWT de 5 estágios.
# 4. Remoção de ruído no sinal leleccum.mat com wavelet Daubechies-4 (db4): filtros de
#    análise/síntese, detalhes e aproximações (canais passa-baixas em cada escala 1..5),
#    comparação de subfaixas antes/após limiar, variação de limiares e comparação com DFT.

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.io
from scipy.linalg import hadamard
from scipy.special import erfc
import pywt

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


def calcular_espectro_denso(x, n_fft=512):
    """Calcula o espectro de magnitude normalizado por raiz da energia / comprimento via DTFT amostrada."""
    espec = np.fft.fftshift(np.fft.fft(x, n=n_fft))
    freq = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0))
    return freq, np.abs(espec) / np.sqrt(len(x))


def reconstruir_aproximacao_escala(coeffs, nome_wavelet, nivel_alvo, n_original):
    """
    Reconstrói o canal passa-baixas (aproximação A_j) na escala `nivel_alvo` (1 <= j <= J)
    ou retorna diretamente os coeficientes cA_j da decomposição piramidal de Mallat.
    Aqui retornamos ambos: o vetor de coeficientes cA_j obtido por wavedec de nível j.
    """
    c_j = pywt.wavedec(coeffs, nome_wavelet, level=nivel_alvo)
    return c_j[0]


# ==============================================================================
# Questão 1: Transformada de Hadamard em Sistemas CDMA
# ==============================================================================
print("=" * 72)
print("Questão 1: Transformada de Hadamard e Multiplexação CDMA")
print("=" * 72)

h8 = hadamard(8).astype(float)
# Seleção de 3 linhas mutuamente ortogonais (linhas 1, 2 e 4 de H_8)
c1, c2, c3 = h8[1, :], h8[2, :], h8[4, :]
codigos_usuarios = [c1, c2, c3]

print("Verificação de ortogonalidade C * C^T = 8 * I:")
c_sub = np.vstack(codigos_usuarios)
print(c_sub @ c_sub.T)

# Sequências originais m_1[n], m_2[n], m_3[n] in {-1, +1} de comprimento 8
rng_q1 = np.random.default_rng(42)
m1 = np.array([1, -1, 1, 1, -1, 1, -1, 1], dtype=float)
m2 = np.array([-1, 1, 1, -1, 1, -1, 1, -1], dtype=float)
m3 = np.array([1, 1, -1, -1, -1, 1, 1, -1], dtype=float)
mensagens = [m1, m2, m3]

# Codificação DSSS (produto de Kronecker: cada símbolo é espalhado por 8 chips -> 64 chips)
x1 = np.kron(m1, c1)
x2 = np.kron(m2, c2)
x3 = np.kron(m3, c3)
sinais_cod = [x1, x2, x3]

# 1(a) Figura completa (3x4): m_k[n], c_k[n], x_k[n] E espectros |M_k| vs. |X_k|
fig1a, axs1a = plt.subplots(3, 4, figsize=(17, 9.5))
cores_u = ["#1f77b4", "#2ca02c", "#d62728"]

for idx_u in range(3):
    m_u = mensagens[idx_u]
    c_u = codigos_usuarios[idx_u]
    x_u = sinais_cod[idx_u]
    cor_u = cores_u[idx_u]

    axs1a[idx_u, 0].step(np.arange(8), m_u, where="mid", color=cor_u, linewidth=1.6)
    axs1a[idx_u, 0].plot(np.arange(8), m_u, "o", color=cor_u, markersize=4.5)
    axs1a[idx_u, 0].set_ylim(-1.5, 1.5)
    axs1a[idx_u, 0].set_title(f"Usuário {idx_u+1}: Sinal Original m_{idx_u+1}[n]")
    axs1a[idx_u, 0].set_xlabel("Índice de Símbolo n (0..7)")
    axs1a[idx_u, 0].set_ylabel("Amplitude")
    axs1a[idx_u, 0].grid(True)

    axs1a[idx_u, 1].step(np.arange(8), c_u, where="mid", color="#9467bd", linewidth=1.6)
    axs1a[idx_u, 1].plot(np.arange(8), c_u, "s", color="#9467bd", markersize=4.5)
    axs1a[idx_u, 1].set_ylim(-1.5, 1.5)
    axs1a[idx_u, 1].set_title(f"Usuário {idx_u+1}: Código Hadamard c_{idx_u+1}[l]")
    axs1a[idx_u, 1].set_xlabel("Índice de Chip l (0..7)")
    axs1a[idx_u, 1].set_ylabel("Chip")
    axs1a[idx_u, 1].grid(True)

    axs1a[idx_u, 2].step(np.arange(64), x_u, where="mid", color=cor_u, linewidth=1.1)
    axs1a[idx_u, 2].set_ylim(-1.5, 1.5)
    axs1a[idx_u, 2].set_title(f"Usuário {idx_u+1}: Sinal Codificado x_{idx_u+1}[n] (64 chips)")
    axs1a[idx_u, 2].set_xlabel("Amostra em Taxa de Chip (0..63)")
    axs1a[idx_u, 2].set_ylabel("Amplitude")
    axs1a[idx_u, 2].grid(True)

    # Comparação espectral na mesma escala de taxa de chip (símbolo mantido por 8 amostras vs espalhado por c_u)
    m_ret = np.repeat(m_u, 8) / np.sqrt(8.0)  # mesma energia total que m_u, ocupando banda estreita 1/8
    f_eixo, esp_orig = calcular_espectro_denso(m_ret, n_fft=512)
    _, esp_esp = calcular_espectro_denso(x_u / np.sqrt(8.0), n_fft=512)
    axs1a[idx_u, 3].plot(f_eixo, esp_orig, "k--", alpha=0.75, label=f"Original banda base (m_{idx_u+1})")
    axs1a[idx_u, 3].plot(f_eixo, esp_esp, color=cor_u, linewidth=1.3, label=f"Codificado DSSS (x_{idx_u+1})")
    axs1a[idx_u, 3].set_title(f"Espectro: Original vs. Codificado (Usuário {idx_u+1})")
    axs1a[idx_u, 3].set_xlabel("Frequência Normalizada (ciclos/chip)")
    axs1a[idx_u, 3].set_ylabel("Densidade de Magnitude")
    axs1a[idx_u, 3].grid(True)
    axs1a[idx_u, 3].legend(loc="upper right", fontsize=7.5)

fig1a.tight_layout()
fig1a.savefig(os.path.join(pasta_res, "q1a_cdma_tempo_espectro.png"), dpi=300)
plt.close(fig1a)

# 1(b) Sinal recebido y[n] = x1[n] + x2[n] + x3[n] + w[n] no TEMPO E ESPECTRO para sigma^2 in {1e-3, 1e-2, 1e-1, 1}
variancias_q1b = [1e-3, 1e-2, 1e-1, 1.0]
sinal_soma_limpo = x1 + x2 + x3
f_y, esp_limpo = calcular_espectro_denso(sinal_soma_limpo, n_fft=512)

fig1b, axs1b = plt.subplots(4, 2, figsize=(15, 11.5), sharex="col")
sinais_y_q1b = {}

for idx_v, sig2 in enumerate(variancias_q1b):
    rng_v = np.random.default_rng(200 + idx_v)
    w_ruido = rng_v.normal(0.0, np.sqrt(sig2), size=len(sinal_soma_limpo))
    y_rec = sinal_soma_limpo + w_ruido
    sinais_y_q1b[sig2] = y_rec

    # Coluna 0: Domínio do Tempo y[n]
    axs1b[idx_v, 0].step(np.arange(64), sinal_soma_limpo, where="mid", color="black", alpha=0.45,
                         linewidth=1.1, label="Soma sem ruído")
    axs1b[idx_v, 0].plot(np.arange(64), y_rec, "-o", color="#1f77b4", markersize=3, linewidth=1.1,
                         label=f"y[n] ($\\sigma^2 = {sig2}$)")
    axs1b[idx_v, 0].set_title(f"Sinal Recebido no Tempo y[n] — $\\sigma^2 = {sig2}$")
    axs1b[idx_v, 0].set_ylabel("Amplitude")
    axs1b[idx_v, 0].grid(True)
    axs1b[idx_v, 0].legend(loc="upper right", fontsize=7.5)

    # Coluna 1: Espectro de Magnitude |Y(e^jw)|
    _, esp_y = calcular_espectro_denso(y_rec, n_fft=512)
    axs1b[idx_v, 1].plot(f_y, esp_limpo, "k--", alpha=0.5, label="Espectro sem ruído")
    axs1b[idx_v, 1].plot(f_y, esp_y, color="#d62728", linewidth=1.2, label=f"|Y(f)| ($\\sigma^2 = {sig2}$)")
    axs1b[idx_v, 1].set_title(f"Espectro de Magnitude de y[n] — $\\sigma^2 = {sig2}$")
    axs1b[idx_v, 1].set_ylabel("|Y(f)| / √N")
    axs1b[idx_v, 1].grid(True)
    axs1b[idx_v, 1].legend(loc="upper right", fontsize=7.5)

axs1b[3, 0].set_xlabel("Amostra (chip n)")
axs1b[3, 1].set_xlabel("Frequência Normalizada (ciclos/chip)")
fig1b.tight_layout()
fig1b.savefig(os.path.join(pasta_res, "q1b_sinal_recebido_tempo_espectro.png"), dpi=300)
plt.close(fig1b)

# 1(c) e 1(d) Recuperação vetorial m_hat_k[n] = (1/8) c_k^T y_n e curva BER vs. sigma^2 para os 3 usuários
print("\nTeste de recuperação dos 8 símbolos para os 3 usuários sob AWGN:")
for sig2 in variancias_q1b:
    y_blocos = sinais_y_q1b[sig2].reshape(8, 8)
    errs = [int(np.sum(np.sign((y_blocos @ codigos_usuarios[u]) / 8.0) != mensagens[u])) for u in range(3)]
    print(f"  sigma^2 = {sig2:<6} -> Erros nos 8 símbolos [U1, U2, U3] = {errs}")

n_sim_mc = 40000
vars_ber = np.logspace(-2, 1.2, 22)
ber_mc_awgn = np.zeros((3, len(vars_ber)))
ber_teo_awgn = 0.5 * erfc(np.sqrt(4.0 / vars_ber))  # Q(sqrt(8 / sigma^2))

rng_mc = np.random.default_rng(12345)
for idx_v, var_v in enumerate(vars_ber):
    m_mat = rng_mc.choice([-1.0, 1.0], size=(3, n_sim_mc))
    # Bloco de 8 chips por símbolo: Y = C_sub^T @ M + W_ch  (8 x N_sim)
    y_chips = c_sub.T @ m_mat + rng_mc.normal(0.0, np.sqrt(var_v), size=(8, n_sim_mc))
    m_est = np.sign((c_sub @ y_chips) / 8.0)
    ber_mc_awgn[:, idx_v] = np.mean(m_est != m_mat, axis=1)

fig1d, (ax_rec_d, ax_ber_d) = plt.subplots(1, 2, figsize=(14, 5.2))
y_ex_d = sinais_y_q1b[1.0].reshape(8, 8)
for u_idx, (m_orig, c_u, cor_u) in enumerate(zip(mensagens, codigos_usuarios, cores_u)):
    est_soft = (y_ex_d @ c_u) / 8.0
    desloc = (u_idx - 1) * 0.16
    ax_rec_d.plot(np.arange(8) + desloc, m_orig, "o", color=cor_u, markersize=7,
                  label=f"Original m_{u_idx+1}[n]" if u_idx == 0 else f"m_{u_idx+1}[n]")
    ax_rec_d.plot(np.arange(8) + desloc, est_soft, "x", color=cor_u, markersize=8, markeredgewidth=2.0,
                  label=f"Correlator m_hat_{u_idx+1}[n]" if u_idx == 0 else None)
ax_rec_d.axhline(0.0, color="black", linestyle="--", alpha=0.6, label="Limiar de Decisão (0)")
ax_rec_d.set_title("Recuperação Vetorial m_hat_k[n] vs. m_k[n] ($\\sigma^2 = 1.0$)")
ax_rec_d.set_xlabel("Índice do Símbolo n")
ax_rec_d.set_ylabel("Saída do Correlator (1/8) c_k^T y_n")
ax_rec_d.grid(True)
ax_rec_d.legend(loc="lower left", fontsize=7.5, ncol=2)

ax_ber_d.semilogy(vars_ber, ber_teo_awgn, "k-", linewidth=2.0, label="Analítico: $Q(\\sqrt{8/\\sigma^2})$")
marcadores_u = ["o", "s", "^"]
for u_idx in range(3):
    ax_ber_d.semilogy(vars_ber, ber_mc_awgn[u_idx], marcadores_u[u_idx], color=cores_u[u_idx],
                      markerfacecolor="none", markersize=6, label=f"Monte Carlo — Usuário {u_idx+1}")
ax_ber_d.set_ylim(1e-5, 0.6)
ax_ber_d.set_title("Probabilidade de Erro (BER) vs. $\\sigma^2$ no Canal AWGN")
ax_ber_d.set_xlabel("Variância do Ruído AWGN ($\\sigma^2$)")
ax_ber_d.set_ylabel("Probabilidade de Erro de Bit (BER)")
ax_ber_d.grid(True, which="both")
ax_ber_d.legend()

fig1d.tight_layout()
fig1d.savefig(os.path.join(pasta_res, "q1d_recuperacao_ber_awgn.png"), dpi=300)
plt.close(fig1d)

# 1(e) e 1(f) Distorção na matriz de códigos no receptor: C_hat = C + W, W ~ N(0_{8x8}, sigma^2 I_8), w[n] = 0
n_quadros_mc = 8000  # cada quadro transmite 8 símbolos usando uma realização de C_hat = C + W (64.000 bits/usuário)
ber_mc_dist = np.zeros((3, len(vars_ber)))
ber_teo_dist = 0.5 * erfc(np.sqrt(4.0 / (3.0 * vars_ber)))  # Q(sqrt(8 / (3*sigma^2)))

for idx_v, var_v in enumerate(vars_ber):
    sig_v = np.sqrt(var_v)
    m_quadros = rng_mc.choice([-1.0, 1.0], size=(n_quadros_mc, 3, 8))
    # Sinal recebido sem ruído de canal: Y_q = C_sub^T @ M_q -> dimensão (n_quadros, 8 chips, 8 símbolos)
    y_quadros = np.einsum("uk,qun->qkn", c_sub, m_quadros)
    # Matriz de códigos ruidosa no receptor para os 3 usuários ativos (submatriz 3x8 de C_hat = H8 + W)
    c_hat_sub = c_sub[None, :, :] + rng_mc.normal(0.0, sig_v, size=(n_quadros_mc, 3, 8))
    m_hat_quadros = np.sign(np.einsum("quk,qkn->qun", c_hat_sub, y_quadros) / 8.0)
    ber_mc_dist[:, idx_v] = np.mean(m_hat_quadros != m_quadros, axis=(0, 2))

fig1f, (ax_rec_f, ax_ber_f) = plt.subplots(1, 2, figsize=(14, 5.2))
w_mat_ex = np.random.default_rng(99).normal(0.0, np.sqrt(0.25), size=(8, 8))
c_hat_ex = h8 + w_mat_ex
y_limpo_blocos = sinal_soma_limpo.reshape(8, 8)
for u_idx, idx_linha in enumerate([1, 2, 4]):
    est_dist = (y_limpo_blocos @ c_hat_ex[idx_linha, :]) / 8.0
    desloc = (u_idx - 1) * 0.16
    ax_rec_f.plot(np.arange(8) + desloc, mensagens[u_idx], "o", color=cores_u[u_idx], markersize=7,
                  label=f"m_{u_idx+1}[n]")
    ax_rec_f.plot(np.arange(8) + desloc, est_dist, "x", color=cores_u[u_idx], markersize=8, markeredgewidth=2.0,
                  label=f"m_hat_{u_idx+1}[n] ($\\hat{{C}}$)" if u_idx == 0 else None)
ax_rec_f.axhline(0.0, color="black", linestyle="--", alpha=0.6)
ax_rec_f.set_title("Recuperação com Código Distorcido $\\hat{C} = C + W$ ($\\sigma^2 = 0.25$, $w[n]=0$)")
ax_rec_f.set_xlabel("Índice do Símbolo n")
ax_rec_f.set_ylabel("Saída do Correlator $(1/8)\\hat{c}_k^T y_n$")
ax_rec_f.grid(True)
ax_rec_f.legend(loc="lower left", fontsize=7.5, ncol=2)

ax_ber_f.semilogy(vars_ber, ber_teo_dist, "k-", linewidth=2.0, label="Analítico Distorção: $Q(\\sqrt{8/(3\\sigma^2)})$")
ax_ber_f.semilogy(vars_ber, ber_teo_awgn, "k--", alpha=0.55, label="Referência AWGN: $Q(\\sqrt{8/\\sigma^2})$")
for u_idx in range(3):
    ax_ber_f.semilogy(vars_ber, ber_mc_dist[u_idx], marcadores_u[u_idx], color=cores_u[u_idx],
                      markerfacecolor="none", markersize=6, label=f"Monte Carlo $\\hat{{C}}$ — Usuário {u_idx+1}")
ax_ber_f.set_ylim(1e-5, 0.6)
ax_ber_f.set_title("Probabilidade de Erro (BER) vs. $\\sigma^2$ sob Distorção de Código")
ax_ber_f.set_xlabel("Variância da Distorção no Código ($\\sigma^2$)")
ax_ber_f.set_ylabel("Probabilidade de Erro de Bit (BER)")
ax_ber_f.grid(True, which="both")
ax_ber_f.legend(fontsize=7.5)

fig1f.tight_layout()
fig1f.savefig(os.path.join(pasta_res, "q1f_recuperacao_ber_distorcao.png"), dpi=300)
plt.close(fig1f)


# ==============================================================================
# Questão 2: Resumo sobre Transformadas de Wavelets e Aplicações
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 2: Síntese Teórica sobre Transformadas de Wavelets")
print("=" * 72)
print("Síntese teórica completa documentada (MRA de Mallat, princípio de incerteza de")
print("Heisenberg-Gabor, bancos QMF/PR ortogonais vs. biorretogonais e aplicações).")


# ==============================================================================
# Questão 3: Transientes em Sinal Não Estacionário — Wavelet 7-9 (bior4.4)
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 3: Sinal Não Estacionário e Decomposição DWT com Wavelet 7-9 (bior4.4)")
print("=" * 72)

# Reprodução exata do script non_stationary_signal.ipynb do repositório da disciplina
n_pts_q3 = 2000
t_q3 = np.arange(n_pts_q3 + 1)
x_ns = np.zeros_like(t_q3, dtype=np.float64)

pos_sin = np.array([0, 600, 1080, 1380, 1680, 2000])
per_sin = np.array([100, 40, 20, 10, 5])
for idx_s in range(5):
    m_i, n_i = pos_sin[idx_s], pos_sin[idx_s + 1]
    t_seg = np.arange(1, (n_i - m_i) + 1)
    x_ns[m_i:n_i] = np.sin(2.0 * np.pi * t_seg / per_sin[idx_s])

amp_imp = np.array([3.0, -2.0, 2.0, 2.5, -2.5])
pos_imp = np.array([200, 372, 1324, 1343, 1802])
per_imp = np.array([5, 25, 5, 5, 5])
for idx_p in range(5):
    m_p = pos_imp[idx_p]
    n_p = m_p + int(per_imp[idx_p] / 2)
    t_seg_p = np.arange(1, (n_p - m_p + 1) + 1)
    x_ns[m_p:n_p + 1] += amp_imp[idx_p] * (np.sin(2.0 * np.pi * t_seg_p / per_imp[idx_p])) ** 2

# 3(a) Figura explicativa do sinal não estacionário (regimes senoidais + pulsos + espectro global)
fig3a, (ax_ns_t, ax_ns_f) = plt.subplots(2, 1, figsize=(14, 7.5))
cores_seg = ["#dbe9f6", "#e5f5e0", "#fff5eb", "#f2f0f7", "#fee0d2"]
for idx_s in range(5):
    m_i, n_i = pos_sin[idx_s], pos_sin[idx_s + 1]
    ax_ns_t.axvspan(m_i, n_i, color=cores_seg[idx_s], alpha=0.65,
                    label=f"Trecho {idx_s+1}: T={per_sin[idx_s]} (f={1/per_sin[idx_s]:.3f})")
ax_ns_t.plot(t_q3, x_ns, color="#1f77b4", linewidth=1.0)
for m_p, a_p in zip(pos_imp, amp_imp):
    ax_ns_t.axvline(m_p, color="#d62728", linestyle="--", alpha=0.7)
    ax_ns_t.annotate(f"n={m_p}\n({a_p:+.1f})", (m_p, x_ns[m_p]),
                     textcoords="offset points", xytext=(4, 6 if a_p > 0 else -18),
                     fontsize=7.5, color="#d62728", fontweight="bold")
ax_ns_t.set_xlim(0, n_pts_q3)
ax_ns_t.set_title("Sinal Não Estacionário (non_stationary_signal.ipynb): 5 Regimes Senoidais + 5 Transientes Impulsivos")
ax_ns_t.set_xlabel("Amostra n")
ax_ns_t.set_ylabel("Amplitude x[n]")
ax_ns_t.grid(True)
ax_ns_t.legend(loc="lower left", ncol=5, fontsize=7.5)

freqs_ns = np.fft.rfftfreq(len(x_ns), d=1.0)
mag_ns = np.abs(np.fft.rfft(x_ns)) / len(x_ns)
ax_ns_f.plot(freqs_ns, mag_ns, color="#2ca02c", linewidth=1.1)
for p_s in per_sin:
    ax_ns_f.axvline(1.0 / p_s, color="gray", linestyle=":", alpha=0.8)
ax_ns_f.set_xlim(0, 0.5)
ax_ns_f.set_title("Espectro Global da DFT (identifica as 5 frequências 0.01..0.20, mas perde a localização temporal dos transientes)")
ax_ns_f.set_xlabel("Frequência Normalizada (ciclos/amostra)")
ax_ns_f.set_ylabel("|X(f)| / N")
ax_ns_f.grid(True)

fig3a.tight_layout()
fig3a.savefig(os.path.join(pasta_res, "q3a_sinal_nao_estacionario.png"), dpi=300)
plt.close(fig3a)

# 3(b) Coeficientes e respostas dos filtros de análise e síntese da wavelet 7-9 (bior4.4)
wav_bior = pywt.Wavelet("bior4.4")
filtros_bior = [
    ("Análise Passa-Baixas h0[n] (dec_lo — 9 taps não-nulos)", np.array(wav_bior.dec_lo), "#1f77b4"),
    ("Análise Passa-Altas h1[n] (dec_hi — 7 taps não-nulos)", np.array(wav_bior.dec_hi), "#d62728"),
    ("Síntese Passa-Baixas g0[n] (rec_lo — 7 taps não-nulos)", np.array(wav_bior.rec_lo), "#2ca02c"),
    ("Síntese Passa-Altas g1[n] (rec_hi — 9 taps não-nulos)", np.array(wav_bior.rec_hi), "#ff7f0e"),
]

print("Coeficientes dos filtros da Wavelet CDF 9/7 (bior4.4):")
for nome_f, coef_f, _ in filtros_bior:
    nao_nulos = coef_f[np.abs(coef_f) > 1e-12]
    print(f"  {nome_f}: len={len(coef_f)} ({len(nao_nulos)} não-nulos) -> {np.round(nao_nulos, 6)}")

fig3b = plt.figure(figsize=(15, 8.5))
gs3b = fig3b.add_gridspec(2, 3)
for idx_f, (nome_f, coef_f, cor_f) in enumerate(filtros_bior):
    ax_f = fig3b.add_subplot(gs3b[idx_f // 2, idx_f % 2])
    markerline, stemlines, baseline = ax_f.stem(np.arange(len(coef_f)), coef_f, linefmt=cor_f, basefmt="k-")
    plt.setp(markerline, color=cor_f, markersize=5.5)
    ax_f.set_title(nome_f, fontsize=9.5)
    ax_f.set_xlabel("Índice n")
    ax_f.set_ylabel("Coeficiente")
    ax_f.grid(True)

ax_bior_freq = fig3b.add_subplot(gs3b[:, 2])
w_grid = np.linspace(0, np.pi, 1024)
for nome_curto, coef_f, est_f, cor_f in [
    ("|H0(e^jw)| Análise LP (9 taps)", wav_bior.dec_lo, "-", "#1f77b4"),
    ("|H1(e^jw)| Análise HP (7 taps)", wav_bior.dec_hi, "-", "#d62728"),
    ("|G0(e^jw)| Síntese LP (7 taps)", wav_bior.rec_lo, "--", "#2ca02c"),
    ("|G1(e^jw)| Síntese HP (9 taps)", wav_bior.rec_hi, "--", "#ff7f0e"),
]:
    resp_f = np.fft.rfft(coef_f, n=2048)
    f_norm_pi = np.linspace(0, 1.0, len(resp_f))
    ax_bior_freq.plot(f_norm_pi, np.abs(resp_f), est_f, color=cor_f, linewidth=1.5, label=nome_curto)
ax_bior_freq.set_title("Respostas em Frequência do Banco Biorretogonal 7-9")
ax_bior_freq.set_xlabel("Frequência Normalizada (× π rad/amostra)")
ax_bior_freq.set_ylabel("Magnitude")
ax_bior_freq.grid(True)
ax_bior_freq.legend(fontsize=8)

fig3b.tight_layout()
fig3b.savefig(os.path.join(pasta_res, "q3b_filtros_bior44.png"), dpi=300)
plt.close(fig3b)

# 3(c) DWT de 5 estágios com escala de amostras normalizada em [0, 2000]
coeffs_bior5 = pywt.wavedec(x_ns, "bior4.4", level=5)
ca5_ns, cd5_ns, cd4_ns, cd3_ns, cd2_ns, cd1_ns = coeffs_bior5
x_ns_rec = pywt.waverec(coeffs_bior5, "bior4.4")[:len(x_ns)]
print(f"Erro MSE de reconstrução perfeita bior4.4 (5 níveis): {np.mean((x_ns - x_ns_rec)**2):.3e}")

fig3c, axs3c = plt.subplots(7, 1, figsize=(14, 12.5), sharex=True)
axs3c[0].plot(t_q3, x_ns, color="#1f77b4", linewidth=1.0)
axs3c[0].set_title("Sinal Não Estacionário Original x[n]")
axs3c[0].set_ylabel("x[n]")
axs3c[0].grid(True)

detalhes_ns = [cd1_ns, cd2_ns, cd3_ns, cd4_ns, cd5_ns]
faixas_txt = ["[0.25, 0.50]", "[0.125, 0.25]", "[0.0625, 0.125]", "[0.0312, 0.0625]", "[0.0156, 0.0312]"]
cores_det = ["#d62728", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]

for niv_idx, (det_v, f_txt, cor_d) in enumerate(zip(detalhes_ns, faixas_txt, cores_det), start=1):
    eixo_norm = np.linspace(0, n_pts_q3, len(det_v))
    axs3c[niv_idx].plot(eixo_norm, det_v, color=cor_d, linewidth=1.0)
    axs3c[niv_idx].set_title(f"Detalhe D{niv_idx} (Escala j={niv_idx}, subfaixa ≈ {f_txt} ciclos/amostra, N={len(det_v)})")
    axs3c[niv_idx].set_ylabel(f"D{niv_idx}")
    axs3c[niv_idx].grid(True)

eixo_norm_a5 = np.linspace(0, n_pts_q3, len(ca5_ns))
axs3c[6].plot(eixo_norm_a5, ca5_ns, color="black", linewidth=1.2)
axs3c[6].set_title(f"Coeficientes de Aproximação A5 (Passa-Baixas Nível 5, [0, 0.0156] ciclos/amostra, N={len(ca5_ns)})")
axs3c[6].set_ylabel("A5")
axs3c[6].set_xlabel("Escala de Amostras Normalizada n (0..2000)")
axs3c[6].set_xlim(0, n_pts_q3)
axs3c[6].grid(True)

fig3c.tight_layout()
fig3c.savefig(os.path.join(pasta_res, "q3c_dwt_5niveis_bior44.png"), dpi=300)
plt.close(fig3c)


# ==============================================================================
# Questão 4: Denoising de leleccum.mat com Wavelet Daubechies-4 (db4) vs. DFT
# ==============================================================================
print("\n" + "=" * 72)
print("Questão 4: Análise Multiescala e Denoising de leleccum.mat (db4 vs. DFT)")
print("=" * 72)

dados_mat = scipy.io.loadmat(os.path.join(pasta_dados, "leleccum.mat"))
x_lel = dados_mat["leleccum"].ravel().astype(np.float64)
n_lel = len(x_lel)
t_lel = np.arange(n_lel)

# 4(a) Sinal no tempo e seu espectro
fig4a, (ax_lt, ax_lf) = plt.subplots(2, 1, figsize=(14, 7))
ax_lt.plot(t_lel, x_lel, color="#1f77b4", linewidth=0.9)
ax_lt.set_xlim(0, n_lel - 1)
ax_lt.set_title(f"Sinal leleccum.mat no Domínio do Tempo (N = {n_lel} amostras)")
ax_lt.set_xlabel("Amostra n")
ax_lt.set_ylabel("Consumo Elétrico")
ax_lt.grid(True)

f_lel = np.fft.fftshift(np.fft.fftfreq(n_lel, d=1.0))
esp_lel_db = 20.0 * np.log10(np.maximum(np.abs(np.fft.fftshift(np.fft.fft(x_lel))) / n_lel, 1e-6))
ax_lf.plot(f_lel, esp_lel_db, color="#d62728", linewidth=0.8)
ax_lf.set_xlim(-0.5, 0.5)
ax_lf.set_title("Espectro de Magnitude da DFT de leleccum.mat (em dB)")
ax_lf.set_xlabel("Frequência Normalizada (ciclos/amostra)")
ax_lf.set_ylabel("20 log10(|X(f)|/N) (dB)")
ax_lf.grid(True)

fig4a.tight_layout()
fig4a.savefig(os.path.join(pasta_res, "q4a_leleccum_tempo_espectro.png"), dpi=300)
plt.close(fig4a)

# 4(b) Coeficientes dos filtros de análise e síntese de Daubechies-4 (db4)
wav_db4 = pywt.Wavelet("db4")
filtros_db4 = [
    ("Análise Passa-Baixas h0[n] (dec_lo — 8 taps)", np.array(wav_db4.dec_lo), "#1f77b4"),
    ("Análise Passa-Altas h1[n] (dec_hi — 8 taps)", np.array(wav_db4.dec_hi), "#d62728"),
    ("Síntese Passa-Baixas g0[n] (rec_lo — 8 taps)", np.array(wav_db4.rec_lo), "#2ca02c"),
    ("Síntese Passa-Altas g1[n] (rec_hi — 8 taps)", np.array(wav_db4.rec_hi), "#ff7f0e"),
]
print("Coeficientes dos filtros ortogonais QMF Daubechies-4 (db4):")
for nome_f, coef_f, _ in filtros_db4:
    print(f"  {nome_f}: {np.round(coef_f, 6)}")

fig4b = plt.figure(figsize=(15, 8.5))
gs4b = fig4b.add_gridspec(2, 3)
for idx_f, (nome_f, coef_f, cor_f) in enumerate(filtros_db4):
    ax_f = fig4b.add_subplot(gs4b[idx_f // 2, idx_f % 2])
    markerline, _, _ = ax_f.stem(np.arange(len(coef_f)), coef_f, linefmt=cor_f, basefmt="k-")
    plt.setp(markerline, color=cor_f, markersize=5.5)
    ax_f.set_title(nome_f, fontsize=9.5)
    ax_f.set_xlabel("Índice n (0..7)")
    ax_f.set_ylabel("Coeficiente")
    ax_f.grid(True)

ax_db4_freq = fig4b.add_subplot(gs4b[:, 2])
resp_h0 = np.fft.rfft(wav_db4.dec_lo, n=2048)
resp_h1 = np.fft.rfft(wav_db4.dec_hi, n=2048)
f_pi_db4 = np.linspace(0, 1.0, len(resp_h0))
ax_db4_freq.plot(f_pi_db4, np.abs(resp_h0), "-", color="#1f77b4", linewidth=1.6, label="|H0| = |G0| (Passa-Baixas)")
ax_db4_freq.plot(f_pi_db4, np.abs(resp_h1), "-", color="#d62728", linewidth=1.6, label="|H1| = |G1| (Passa-Altas)")
ax_db4_freq.plot(f_pi_db4, np.abs(resp_h0)**2 + np.abs(resp_h1)**2, "k--", alpha=0.75,
                 label="|H0|^2 + |H1|^2 = 2 (QMF Ortogonal)")
ax_db4_freq.set_title("Respostas em Frequência e Identidade QMF de db4")
ax_db4_freq.set_xlabel("Frequência Normalizada (× π rad/amostra)")
ax_db4_freq.set_ylabel("Magnitude / Potência")
ax_db4_freq.grid(True)
ax_db4_freq.legend(fontsize=8)

fig4b.tight_layout()
fig4b.savefig(os.path.join(pasta_res, "q4b_filtros_db4.png"), dpi=300)
plt.close(fig4b)

# 4(c) DWT de 5 estágios mostrando DETALHES D1..D5 E APROXIMAÇÕES A1..A5 (canais passa-baixas para CADA escala!)
coeffs_db4_5 = pywt.wavedec(x_lel, "db4", level=5)
ca5_l, cd5_l, cd4_l, cd3_l, cd2_l, cd1_l = coeffs_db4_5
detalhes_lel = [cd1_l, cd2_l, cd3_l, cd4_l, cd5_l]
aprox_por_escala = [reconstruir_aproximacao_escala(x_lel, "db4", j, n_lel) for j in range(1, 6)]

fig4c, axs4c = plt.subplots(6, 2, figsize=(16, 13.5), sharex=True)
axs4c[0, 0].plot(t_lel, x_lel, color="#1f77b4", linewidth=0.9)
axs4c[0, 0].set_title("Sinal Original x[n] — Referência para Detalhes D1..D5")
axs4c[0, 0].set_ylabel("x[n]"); axs4c[0, 0].grid(True)

axs4c[0, 1].plot(t_lel, x_lel, color="#1f77b4", linewidth=0.9)
axs4c[0, 1].set_title("Sinal Original x[n] — Referência para Aproximações A1..A5")
axs4c[0, 1].set_ylabel("x[n]"); axs4c[0, 1].grid(True)

for idx_j in range(5):
    niv_j = idx_j + 1
    d_j = detalhes_lel[idx_j]
    a_j = aprox_por_escala[idx_j]

    t_d = np.linspace(0, n_lel - 1, len(d_j))
    t_a = np.linspace(0, n_lel - 1, len(a_j))

    axs4c[niv_j, 0].plot(t_d, d_j, color=cores_det[idx_j], linewidth=0.85)
    axs4c[niv_j, 0].set_title(f"Detalhe D{niv_j} (Canal Passa-Altas Escala {niv_j}, N={len(d_j)})")
    axs4c[niv_j, 0].set_ylabel(f"cD{niv_j}")
    axs4c[niv_j, 0].grid(True)

    axs4c[niv_j, 1].plot(t_a, a_j, color="#111111", linewidth=1.0)
    axs4c[niv_j, 1].set_title(f"Aproximação A{niv_j} (Canal Passa-Baixas Escala {niv_j}, N={len(a_j)})")
    axs4c[niv_j, 1].set_ylabel(f"cA{niv_j}")
    axs4c[niv_j, 1].grid(True)

axs4c[5, 0].set_xlabel("Escala de Amostras Normalizada n (0..4319)")
axs4c[5, 1].set_xlabel("Escala de Amostras Normalizada n (0..4319)")
axs4c[5, 0].set_xlim(0, n_lel - 1)
fig4c.tight_layout()
fig4c.savefig(os.path.join(pasta_res, "q4c_dwt_detalhes_aproximacoes_db4.png"), dpi=300)
plt.close(fig4c)

# 4(d) Remoção de ruído por limiarização nas subfaixas:
# Estimador robusto MAD do desvio padrão do ruído a partir de D1: sigma_hat = median(|cD1|) / 0.6745
sigma_mad = float(np.median(np.abs(cd1_l)) / 0.6745)
limiar_univ = float(sigma_mad * np.sqrt(2.0 * np.log(n_lel)))
print(f"Estimativa robusta MAD do ruído (via D1): sigma_hat = {sigma_mad:.4f}")
print(f"Limiar Universal de Donoho-Johnstone (lambda_U): {limiar_univ:.4f}")

# Aplicamos limiarização suave (soft) nos detalhes D1..D5 e limiarização rígida (hard) em A5
# (como |cA5| >> lambda_U em todo o sinal positivo, hard em A5 remove eventuais coeficientes espúrios
# abaixo do limiar sem introduzir viés de encolhimento no nível DC da tendência lenta!).
multiplicadores_th = [0.5, 1.0, 1.5, 2.5]
reconstrucoes_wav = {}
subfaixas_filtradas_ref = None

for mult in multiplicadores_th:
    lim_atual = mult * limiar_univ
    ca5_th = pywt.threshold(ca5_l, value=lim_atual, mode="hard")
    cds_th = [pywt.threshold(c_sub_d, value=lim_atual, mode="soft") for c_sub_d in coeffs_db4_5[1:]]
    lista_th = [ca5_th] + cds_th
    x_rec_w = pywt.waverec(lista_th, "db4")[:n_lel]
    reconstrucoes_wav[mult] = x_rec_w

    if mult == 1.0:
        subfaixas_filtradas_ref = lista_th

    dif_rms = float(np.sqrt(np.mean((x_lel - x_rec_w) ** 2)))
    zeros_pct = 100.0 * sum(np.sum(c == 0.0) for c in cds_th) / sum(len(c) for c in cds_th)
    print(f"  Limiar {mult:3.1f} * lambda_U = {lim_atual:6.2f} | Desvio removido RMS = {dif_rms:6.3f} | Detalhes zerados = {zeros_pct:5.2f}%")

# Figura 4D-1: Comparação Direta dos Detalhes D1..D5 e Aproximação A5 (Originais vs. Limiarizados em 1.0*lambda_U)
fig4d1, axs4d1 = plt.subplots(6, 1, figsize=(14, 12), sharex=True)
ca5_f, cd5_f, cd4_f, cd3_f, cd2_f, cd1_f = subfaixas_filtradas_ref
pares_comp = [
    ("Detalhe D1", cd1_l, cd1_f, "#d62728"),
    ("Detalhe D2", cd2_l, cd2_f, "#ff7f0e"),
    ("Detalhe D3", cd3_l, cd3_f, "#2ca02c"),
    ("Detalhe D4", cd4_l, cd4_f, "#9467bd"),
    ("Detalhe D5", cd5_l, cd5_f, "#8c564b"),
    ("Aproximação A5", ca5_l, ca5_f, "#1f77b4"),
]
for idx_p, (nome_p, orig_c, filt_c, cor_p) in enumerate(pares_comp):
    eixo_c = np.linspace(0, n_lel - 1, len(orig_c))
    axs4d1[idx_p].plot(eixo_c, orig_c, color="lightgray", linewidth=1.0, label="Original")
    axs4d1[idx_p].plot(eixo_c, filt_c, color=cor_p, linewidth=1.1, label="Após Limiar ($1.0\\lambda_U$)")
    axs4d1[idx_p].set_title(f"{nome_p}: Original vs. Após Limiarização ($\\lambda_U = {limiar_univ:.2f}$)")
    axs4d1[idx_p].set_ylabel("Amplitude")
    axs4d1[idx_p].grid(True)
    axs4d1[idx_p].legend(loc="upper right", fontsize=8)
axs4d1[5].set_xlabel("Escala de Amostras Normalizada n (0..4319)")
axs4d1[5].set_xlim(0, n_lel - 1)
fig4d1.tight_layout()
fig4d1.savefig(os.path.join(pasta_res, "q4d_subfaixas_originais_vs_limiar.png"), dpi=300)
plt.close(fig4d1)

# Figura 4D-2: Efeito da Variação do Limiar na Reconstrução do Sinal (Sinal Completo + Zoom em Picos/Degraus)
fig4d2, axs4d2 = plt.subplots(4, 2, figsize=(15, 11), sharex="col")
z_slice = slice(1950, 2650)  # região crítica contendo degrau abrupto e picos agudos em leleccum

for idx_m, mult in enumerate(multiplicadores_th):
    x_w = reconstrucoes_wav[mult]
    lim_v = mult * limiar_univ

    axs4d2[idx_m, 0].plot(t_lel, x_lel, color="lightgray", linewidth=0.8, label="Original ruidoso")
    axs4d2[idx_m, 0].plot(t_lel, x_w, color="#1f77b4", linewidth=1.0, label=f"Reconstruído ({mult}x $\\lambda_U$)")
    axs4d2[idx_m, 0].set_title(f"Sinal Completo — Limiar $\\lambda = {mult}\\lambda_U = {lim_v:.2f}$")
    axs4d2[idx_m, 0].set_ylabel("Consumo")
    axs4d2[idx_m, 0].grid(True)
    axs4d2[idx_m, 0].legend(loc="upper right", fontsize=7.5)

    axs4d2[idx_m, 1].plot(t_lel[z_slice], x_lel[z_slice], color="gray", alpha=0.55, linewidth=1.0, label="Original")
    axs4d2[idx_m, 1].plot(t_lel[z_slice], x_w[z_slice], color="#d62728", linewidth=1.4,
                          label=f"Denoised ({mult}x $\\lambda_U$)")
    axs4d2[idx_m, 1].set_title(f"Detalhe de Transientes (n=1950..2650) — $\\lambda = {mult}\\lambda_U$")
    axs4d2[idx_m, 1].set_ylabel("Consumo")
    axs4d2[idx_m, 1].grid(True)
    axs4d2[idx_m, 1].legend(loc="upper right", fontsize=7.5)

axs4d2[3, 0].set_xlabel("Amostra n"); axs4d2[3, 1].set_xlabel("Amostra n")
fig4d2.tight_layout()
fig4d2.savefig(os.path.join(pasta_res, "q4d_variacao_limiar_reconstrucao.png"), dpi=300)
plt.close(fig4d2)

# 4(e) Estratégia baseada em limiar na DFT e comparação direta com DWT (db4)
c_dft_lel = np.fft.fft(x_lel, norm="ortho")
# Na base ortonormal, um ruído branco N(0, sigma^2) permanece N(0, sigma^2/2) em Re e Im -> |X[k]| Rayleigh.
# Usamos limiar universal equivalente no domínio da DFT ortonormal: lambda_DFT = sigma_mad * sqrt(2*ln(N))
limiar_dft = limiar_univ
c_dft_hard = np.where(np.abs(c_dft_lel) >= limiar_dft, c_dft_lel, 0.0)
x_rec_dft = np.fft.ifft(c_dft_hard, norm="ortho").real

pct_zeros_dft = 100.0 * np.mean(c_dft_hard == 0.0)
print(f"Denoising DFT (limiar = {limiar_dft:.2f}): {pct_zeros_dft:.2f}% dos coeficientes zerados | "
      f"Desvio RMS removido = {np.sqrt(np.mean((x_lel - x_rec_dft)**2)):.3f}")

fig4e, axs4e = plt.subplots(3, 2, figsize=(15, 10))

# Linha 0: Sinal completo (Wavelet vs DFT)
axs4e[0, 0].plot(t_lel, x_lel, color="lightgray", linewidth=0.8, label="Original")
axs4e[0, 0].plot(t_lel, reconstrucoes_wav[1.0], color="#1f77b4", linewidth=1.1, label="Wavelet db4 ($1.0\\lambda_U$)")
axs4e[0, 0].set_title("Sinal Completo — Denoising via Wavelet db4")
axs4e[0, 0].set_ylabel("Consumo"); axs4e[0, 0].grid(True); axs4e[0, 0].legend(loc="upper right")

axs4e[0, 1].plot(t_lel, x_lel, color="lightgray", linewidth=0.8, label="Original")
axs4e[0, 1].plot(t_lel, x_rec_dft, color="#d62728", linewidth=1.1, label="Limiarização na DFT")
axs4e[0, 1].set_title("Sinal Completo — Denoising via Limiar na DFT")
axs4e[0, 1].set_ylabel("Consumo"); axs4e[0, 1].grid(True); axs4e[0, 1].legend(loc="upper right")

# Linha 1: Zoom nos transientes abruptos (n = 1950..2650)
axs4e[1, 0].plot(t_lel[z_slice], x_lel[z_slice], color="gray", alpha=0.5, label="Original")
axs4e[1, 0].plot(t_lel[z_slice], reconstrucoes_wav[1.0][z_slice], color="#1f77b4", linewidth=1.5,
                 label="Wavelet db4 (bordas preservadas)")
axs4e[1, 0].set_title("Zoom em Degraus e Picos (Wavelet db4)")
axs4e[1, 0].set_ylabel("Consumo"); axs4e[1, 0].grid(True); axs4e[1, 0].legend(loc="upper right")

axs4e[1, 1].plot(t_lel[z_slice], x_lel[z_slice], color="gray", alpha=0.5, label="Original")
axs4e[1, 1].plot(t_lel[z_slice], x_rec_dft[z_slice], color="#d62728", linewidth=1.5,
                 label="DFT (oscilações de Gibbs e suavização de picos)")
axs4e[1, 1].set_title("Zoom em Degraus e Picos (Limiar na DFT)")
axs4e[1, 1].set_ylabel("Consumo"); axs4e[1, 1].grid(True); axs4e[1, 1].legend(loc="upper right")

# Linha 2: Resíduo removido x[n] - x_hat[n] (idealmente ruído branco puro sem vazamento de sinal!)
axs4e[2, 0].plot(t_lel[z_slice], x_lel[z_slice] - reconstrucoes_wav[1.0][z_slice], color="#1f77b4", linewidth=0.9)
axs4e[2, 0].set_title("Resíduo Removido (Wavelet): estacionário, sem arrastar os picos")
axs4e[2, 0].set_xlabel("Amostra n"); axs4e[2, 0].set_ylabel("Resíduo"); axs4e[2, 0].grid(True)

axs4e[2, 1].plot(t_lel[z_slice], x_lel[z_slice] - x_rec_dft[z_slice], color="#d62728", linewidth=0.9)
axs4e[2, 1].set_title("Resíduo Removido (DFT): picos espúrios onde bordas reais foram mutiladas")
axs4e[2, 1].set_xlabel("Amostra n"); axs4e[2, 1].set_ylabel("Resíduo"); axs4e[2, 1].grid(True)

fig4e.tight_layout()
fig4e.savefig(os.path.join(pasta_res, "q4e_denoising_wavelet_vs_dft.png"), dpi=300)
plt.close(fig4e)

print("\nTodos os experimentos e figuras da Prática 6 (Wavelets) foram concluídos com sucesso!")
