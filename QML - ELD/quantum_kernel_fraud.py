"""
quantum_kernel_fraud.py
=======================
Quantum Kernel / QSVM para detecção de fraude — abordagem alternativa ao QDQN.

Em vez de treinar um circuito variacional, o computador quântico é usado apenas
para calcular um KERNEL DE FIDELIDADE entre amostras:

        K(x, x') = |<φ(x) | φ(x')>|²

onde φ(x) é um feature map quântico (aqui, IQP/ZZ — emaranhante e conjecturado
difícil de simular classicamente). Esse kernel (matriz de Gram) alimenta um SVM
clássico com kernel pré-computado.

Pipeline:
    30 features → PCA(n_qubits) → escala angular [0, π] → feature map quântico
    → matriz de kernel de fidelidade → SVC(kernel='precomputed')

Baseline justo: SVM clássico com kernel RBF, mesmo pré-processamento.

Avalia no MESMO conjunto de teste sintético dos modelos anteriores (mesmas seeds),
para comparação direta. Gera benchmark_kernels.json, um heatmap dos kernels e uma
comparação estatística (McNemar, fator de Bayes, DeLong) reaproveitando stats_toolkit.

Rodar:  python quantum_kernel_fraud.py
"""

import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pennylane as qml
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score

from fraud_env import generate_fraud_data
from qdqn_fraud import compute_metrics
import stats_toolkit as st


N_QUBITS = 6
Q_COLOR = "#6a4c93"
C_COLOR = "#1982c4"


# =============================================================================
# FEATURE MAP QUÂNTICO + KERNEL DE FIDELIDADE
# =============================================================================

def make_feature_map(kind="iqp", reps=2):
    """Retorna a função do feature map quântico."""
    if kind == "iqp":
        # IQP/ZZ: H + RZ por qubit e ZZ entre pares; emaranhante.
        def fmap(x):
            qml.IQPEmbedding(x, wires=range(N_QUBITS), n_repeats=reps)
    elif kind == "angle":
        # AngleEmbedding puro: estado-produto (kernel classicamente tratável) — p/ contraste.
        def fmap(x):
            for _ in range(reps):
                qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
    else:
        raise ValueError("kind deve ser 'iqp' ou 'angle'")
    return fmap


def build_kernel_fns(feature_map):
    """Cria as funções de embedding (statevector) e de overlap fiel a hardware."""
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev)
    def state_qnode(x):
        feature_map(x)
        return qml.state()

    @qml.qnode(dev)
    def overlap_qnode(x1, x2):
        # Versão FIEL A HARDWARE: aplica φ(x1) e φ(x2)†, mede prob. do estado |0...0>.
        feature_map(x1)
        qml.adjoint(feature_map)(x2)
        return qml.probs(wires=range(N_QUBITS))

    def embed_all(X):
        # Atalho de simulação: calcula os statevectors uma vez (O(N) circuitos).
        return np.array([np.asarray(state_qnode(x)) for x in X])

    def kernel_matrix(states_a, states_b):
        # K[i,j] = |<ψ_i|ψ_j>|² via um único produto de matrizes (O(N²) vetorial).
        overlaps = states_a.conj() @ states_b.T
        return np.abs(overlaps) ** 2

    return embed_all, kernel_matrix, overlap_qnode


# =============================================================================
# PRÉ-PROCESSAMENTO
# =============================================================================

def preprocess(X_train, X_test, n_components=N_QUBITS, seed=42, bandwidth=1.0):
    """
    PCA (ajustado no treino) → escala angular [0, π·bandwidth].

    `bandwidth` < 1 encolhe os ângulos: combate a CONCENTRAÇÃO EXPONENCIAL do
    kernel quântico (estados muito ortogonais → kernel ~identidade, inútil).
    É o principal hiperparâmetro de um quantum kernel.
    """
    pca = PCA(n_components=n_components, random_state=seed)
    Xtr = pca.fit_transform(X_train)
    Xte = pca.transform(X_test)

    hi = np.pi * bandwidth
    scaler = MinMaxScaler(feature_range=(0, hi))
    Xtr = scaler.fit_transform(Xtr)
    Xte = np.clip(scaler.transform(Xte), 0, hi)  # teste pode sair do range do treino
    return Xtr, Xte, pca


# =============================================================================
# PLOTS
# =============================================================================

def plot_kernels_and_roc(K_q, K_rbf, y_train, labels, q_scores, c_scores,
                         auc_q, auc_c, path):
    # Ordena por classe para revelar estrutura de blocos
    order = np.argsort(y_train)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    for ax, K, title, cmap in [
        (axes[0], K_q[np.ix_(order, order)], "Kernel QUÂNTICO (IQP)", "viridis"),
        (axes[1], K_rbf[np.ix_(order, order)], "Kernel CLÁSSICO (RBF)", "cividis"),
    ]:
        im = ax.imshow(K, cmap=cmap, vmin=0, vmax=1)
        ax.set_title(title + "\n(amostras ordenadas por classe)")
        ax.set_xlabel("amostra j"); ax.set_ylabel("amostra i")
        n_fraud = int(y_train.sum())
        # linha separando legítimas/fraudes
        sep = len(y_train) - n_fraud
        ax.axhline(sep - 0.5, color="red", lw=1, alpha=0.6)
        ax.axvline(sep - 0.5, color="red", lw=1, alpha=0.6)
        fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[2]
    for name, scores, color, auc in [
        ("QSVM quântico", q_scores, Q_COLOR, auc_q),
        ("SVM RBF clássico", c_scores, C_COLOR, auc_c),
    ]:
        fpr, tpr, _ = roc_curve(labels, scores)
        ax.plot(fpr, tpr, color=color, lw=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_title("ROC — QSVM vs SVM clássico")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend(fontsize=9)

    fig.suptitle("Quantum Kernel (QSVM) para fraude", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-samples", type=int, default=600)
    ap.add_argument("--test-samples", type=int, default=500)
    ap.add_argument("--feature-map", choices=["iqp", "angle"], default="iqp")
    ap.add_argument("--reps", type=int, default=2, help="repetições do feature map")
    ap.add_argument("--C", type=float, default=1.0, help="regularização do SVM")
    ap.add_argument("--bandwidth", type=float, default=1.0,
                    help="escala dos ângulos (<1 combate concentração do kernel)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--verify-hardware-kernel", action="store_true",
                    help="confere equivalência statevector vs circuito adjunto num subconjunto")
    args = ap.parse_args()

    FRAUD_RATIO, NF = 0.15, 30
    # Mesmas seeds dos modelos anteriores (treino=seed, teste=seed+2) → teste idêntico
    X_tr, y_tr = generate_fraud_data(args.train_samples, NF, FRAUD_RATIO, seed=args.seed)
    X_te, y_te = generate_fraud_data(args.test_samples, NF, FRAUD_RATIO, seed=args.seed + 2)

    print("=" * 68)
    print("Quantum Kernel (QSVM) — detecção de fraude")
    print("=" * 68)
    print(f"Treino: {len(X_tr)} | Teste: {len(X_te)} | Fraude: {FRAUD_RATIO:.0%}")
    print(f"Feature map: {args.feature_map} (reps={args.reps}) | Qubits: {N_QUBITS} | "
          f"C={args.C} | bandwidth={args.bandwidth}")

    # Pré-processamento
    Xtr, Xte, pca = preprocess(X_tr, X_te, N_QUBITS, args.seed, args.bandwidth)
    print(f"PCA: 30 → {N_QUBITS} dims (variância explicada: {pca.explained_variance_ratio_.sum():.1%})")

    # Feature map + funções de kernel
    fmap = make_feature_map(args.feature_map, args.reps)
    embed_all, kernel_matrix, overlap_qnode = build_kernel_fns(fmap)

    if args.verify_hardware_kernel:
        idx = np.random.default_rng(0).choice(len(Xtr), 5, replace=False)
        s = embed_all(Xtr[idx])
        ok = True
        for a in range(len(idx)):
            for b in range(len(idx)):
                k_sv = np.abs(np.vdot(s[a], s[b])) ** 2
                k_hw = float(overlap_qnode(Xtr[idx[a]], Xtr[idx[b]])[0])
                ok &= np.isclose(k_sv, k_hw, atol=1e-6)
        print(f"Verificação statevector vs hardware-faithful: {'OK' if ok else 'FALHOU'}")

    # ----- Kernel QUÂNTICO -----
    print("\nCalculando kernels quânticos...")
    states_tr = embed_all(Xtr)
    states_te = embed_all(Xte)
    K_train_q = kernel_matrix(states_tr, states_tr)          # (n_tr, n_tr)
    K_test_q = kernel_matrix(states_te, states_tr)           # (n_te, n_tr)

    svc_q = SVC(kernel="precomputed", C=args.C, class_weight="balanced")
    svc_q.fit(K_train_q, y_tr)
    q_pred = svc_q.predict(K_test_q)
    q_scores = svc_q.decision_function(K_test_q)

    # ----- Kernel CLÁSSICO (RBF) -----
    svc_c = SVC(kernel="rbf", C=args.C, gamma="scale", class_weight="balanced")
    svc_c.fit(Xtr, y_tr)
    c_pred = svc_c.predict(Xte)
    c_scores = svc_c.decision_function(Xte)
    # matriz RBF (para o heatmap) — usando gamma 'scale'
    gamma = 1.0 / (Xtr.shape[1] * Xtr.var())
    sq = np.sum(Xtr**2, axis=1)
    K_train_rbf = np.exp(-gamma * (sq[:, None] + sq[None, :] - 2 * Xtr @ Xtr.T))

    # ----- Métricas -----
    m_q = compute_metrics(y_te, q_pred)
    m_c = compute_metrics(y_te, c_pred)
    auc_q = float(roc_auc_score(y_te, q_scores))
    auc_c = float(roc_auc_score(y_te, c_scores))
    ap_q = float(average_precision_score(y_te, q_scores))
    ap_c = float(average_precision_score(y_te, c_scores))

    # ----- Comparação estatística (reaproveita stats_toolkit) -----
    mc = st.mcnemar(y_te, q_pred, c_pred)  # A=quântico, B=clássico
    bf = st.bayes_factor_mcnemar(mc["table"]["a_only"], mc["table"]["b_only"])
    dl = st.delong_test(y_te, q_scores, c_scores)
    # ICs de Jeffreys p/ recall de cada modelo
    tn_q, fp_q, fn_q, tp_q = (m_q["confusion_matrix"][k] for k in ["tn", "fp", "fn", "tp"])
    tn_c, fp_c, fn_c, tp_c = (m_c["confusion_matrix"][k] for k in ["tn", "fp", "fn", "tp"])
    rec_ci_q = st.proportion_cis(tp_q, tp_q + fn_q)["jeffreys"]
    rec_ci_c = st.proportion_cis(tp_c, tp_c + fn_c)["jeffreys"]

    # ----- Plot -----
    plot_kernels_and_roc(K_train_q, K_train_rbf, y_tr, y_te, q_scores, c_scores,
                         auc_q, auc_c, "fig_quantum_kernel.png")

    # ----- Benchmark JSON -----
    benchmark = {
        "method": "quantum_kernel_qsvm",
        "config": {
            "feature_map": args.feature_map, "reps": args.reps, "n_qubits": N_QUBITS,
            "pca_components": N_QUBITS, "bandwidth": args.bandwidth,
            "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
            "svm_C": args.C, "seed": args.seed,
            "kernel_formula": "K(x,x') = |<phi(x)|phi(x')>|^2 (fidelidade)",
        },
        "data_stats": {
            "train_samples": int(len(X_tr)), "test_samples": int(len(X_te)),
            "test_frauds": int(y_te.sum()), "fraud_ratio": FRAUD_RATIO,
        },
        "results": {
            "quantum_qsvm": {**m_q, "auc": auc_q, "avg_precision": ap_q,
                             "recall_jeffreys_ci": rec_ci_q},
            "classical_rbf_svm": {**m_c, "auc": auc_c, "avg_precision": ap_c,
                                  "recall_jeffreys_ci": rec_ci_c},
        },
        "comparison": {
            "mcnemar": mc, "bayes_factor": bf, "delong": dl,
            "auc_quantum": auc_q, "auc_classical": auc_c,
        },
    }
    with open("benchmark_kernels.json", "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    # ----- Resumo -----
    print("\n" + "=" * 68)
    print("RESULTADOS (conjunto de teste)")
    print("=" * 68)
    print(f"{'Modelo':<22}{'F1':>8}{'Recall':>9}{'Prec':>8}{'Acc':>8}{'AUC':>8}")
    print("-" * 63)
    print(f"{'QSVM quântico':<22}{m_q['f1']:>8.3f}{m_q['recall']:>9.3f}"
          f"{m_q['precision']:>8.3f}{m_q['accuracy']:>8.3f}{auc_q:>8.3f}")
    print(f"{'SVM RBF clássico':<22}{m_c['f1']:>8.3f}{m_c['recall']:>9.3f}"
          f"{m_c['precision']:>8.3f}{m_c['accuracy']:>8.3f}{auc_c:>8.3f}")
    print("-" * 63)
    print(f"McNemar: b(Q certo,C errado)={mc['table']['a_only']}, "
          f"c={mc['table']['b_only']}, p_exato={mc['frequentist']['p_exact_binomial']:.4f}")
    print(f"Fator de Bayes: BF10={bf['bf10']:.3f} ({bf['scale']})")
    print(f"DeLong (AUC): ΔAUC={dl['auc_diff']:+.3f}, p={dl['p_value']:.4f}")
    print("\n✓ Arquivos: benchmark_kernels.json, fig_quantum_kernel.png")


if __name__ == "__main__":
    main()
