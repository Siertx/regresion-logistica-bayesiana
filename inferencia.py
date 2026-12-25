"""Inferencia: diagnósticos MCMC, influencia de variables y predicción.

Lee muestras.csv y config.txt (generados por aprendizaje.py) y produce:
  - R-hat y tamaño efectivo de muestra por parámetro
  - resumen posterior (media, sd, IC creíble 95 %, P(beta>0), odds ratio)
  - métricas en validación con la distribución predictiva posterior
  - figuras: trazas, densidades posteriores, ROC, calibración

Uso:  python inferencia.py --entrada res_sin_time
Código original; solo NumPy, Pandas, Matplotlib.
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from datos import cargar_csv, preparar_datos


def sigmoide(z):
    """Sigmoide estable numéricamente."""
    return np.exp(-np.logaddexp(0.0, -z))


def autocorrelacion(x):
    """Autocorrelación de una serie 1D vía FFT."""
    n = len(x)
    x = x - x.mean()
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    return ac / ac[0]


def rhat(cadenas):
    """R-hat dividido (split) para un parámetro. cadenas: (m, n)."""
    m, n = cadenas.shape
    h = n // 2
    c = np.vstack([cadenas[:, :h], cadenas[:, h:2 * h]])
    m2, n2 = c.shape
    W = c.var(axis=1, ddof=1).mean()
    B = n2 * c.mean(axis=1).var(ddof=1)
    var_plus = (n2 - 1) / n2 * W + B / n2
    return np.sqrt(var_plus / W)


def ess(cadenas):
    """Tamaño efectivo de muestra (suma de autocorrelaciones pares positivas)."""
    m, n = cadenas.shape
    rho = np.mean([autocorrelacion(c) for c in cadenas], axis=0)
    suma = 0.0
    for k in range(1, n - 1, 2):
        par = rho[k] + rho[k + 1]
        if par < 0:
            break
        suma += par
    return m * n / (1 + 2 * suma)


def auc_roc(y, p):
    """AUC por la fórmula de Mann-Whitney (con rangos; empates con rango medio)."""
    orden = np.argsort(p)
    rangos = np.empty(len(p))
    rangos[orden] = np.arange(1, len(p) + 1)
    for v in np.unique(p):                       # rango medio en empates
        m = p == v
        rangos[m] = rangos[m].mean()
    n1, n0 = y.sum(), len(y) - y.sum()
    return (rangos[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def curva_roc(y, p):
    """Puntos (FPR, TPR) variando el umbral."""
    umbrales = np.r_[np.inf, np.sort(np.unique(p))[::-1]]
    tpr = [(p >= u)[y == 1].mean() for u in umbrales]
    fpr = [(p >= u)[y == 0].mean() for u in umbrales]
    return np.array(fpr), np.array(tpr)


def predictiva(muestras, X):
    """p(y=1|x',X,Y) ~ (1/M) sum_k p_k, con p_k = 1/(1+exp(-w_k^T x')) (T.3.5, pag. 9).

    Devuelve (media (n,), todas (M, n)): los p_k de cada muestra posterior w_k.
    """
    Xa = np.column_stack([np.ones(len(X)), X])
    P = sigmoide(muestras @ Xa.T)
    return P.mean(axis=0), P


def resumen_posterior(muestras, nombres):
    """Tabla de resumen por peso w_j. muestras: (M, d) cadenas concatenadas."""
    lo, hi = np.percentile(muestras, [2.5, 97.5], axis=0)
    return pd.DataFrame({
        "media": muestras.mean(0), "sd": muestras.std(0),
        "IC95_inf": lo, "IC95_sup": hi,
        "P(w>0)": (muestras > 0).mean(0),
        "OR_media": np.exp(np.median(muestras, 0)),
        "OR_inf": np.exp(lo), "OR_sup": np.exp(hi),
    }, index=nombres)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--entrada", default="resultados")
    a = ap.parse_args()
    import sys
    class Tee:
        def __init__(self, *fs): self.fs = fs
        def write(self, x): [f.write(x) for f in self.fs]
        def flush(self): [f.flush() for f in self.fs]
    informe = open(os.path.join(a.entrada, "informe.txt"), "w", encoding="utf-8")
    sys.stdout = Tee(sys.__stdout__, informe)
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)

    # --- Lectura de resultados de aprendizaje.py (ficheros de texto) ---
    cfg = dict(l.strip().split("=", 1) for l in open(os.path.join(a.entrada, "config.txt")))
    tabla = pd.read_csv(os.path.join(a.entrada, "muestras.csv"))
    nombres = list(tabla.columns[2:])
    cad = np.stack([g[nombres].to_numpy() for _, g in tabla.groupby("cadena")])
    tasas = np.array([float(t) for t in cfg["tasas_aceptacion"].split(",")])
    # La particion train/validacion y el preprocesado se recalculan con la misma
    # semilla, asi que son identicos a los del aprendizaje
    prep = preparar_datos(cargar_csv(cfg["csv"]), usar_tiempo=cfg["usar_tiempo"] == "True",
                          semilla=int(cfg["semilla"]))
    d = {"tasas": tasas, "X_val": prep["X_val"], "y_val": prep["y_val"]}
    m, n, dim = cad.shape
    plano = cad.reshape(-1, dim)

    # ---- Diagnósticos ----
    diag = pd.DataFrame({"R-hat": [rhat(cad[:, :, j]) for j in range(dim)],
                         "ESS": [ess(cad[:, :, j]) for j in range(dim)]}, index=nombres)
    print("\nAceptación por cadena:", np.round(d["tasas"], 3))
    print("\nDiagnósticos:\n", diag.round(3))

    # ---- Resumen posterior ----
    res = resumen_posterior(plano, nombres)
    print("\nResumen posterior (pesos w sobre variables estandarizadas):\n",
          res.round(3))

    # ---- Validación ----
    Xv, yv = d["X_val"], d["y_val"]
    p, P = predictiva(plano, Xv)
    pred = (p >= 0.5).astype(float)
    acc = (pred == yv).mean()
    tp = ((pred == 1) & (yv == 1)).sum(); fn = ((pred == 0) & (yv == 1)).sum()
    tn = ((pred == 0) & (yv == 0)).sum(); fp = ((pred == 1) & (yv == 0)).sum()
    eps = 1e-12
    logloss = -np.mean(yv * np.log(p + eps) + (1 - yv) * np.log(1 - p + eps))
    auc = auc_roc(yv, p)
    print(f"\nValidación (n={len(yv)}): accuracy={acc:.3f}  AUC={auc:.3f}  "
          f"log-loss={logloss:.3f}  Brier={np.mean((p - yv) ** 2):.3f}")
    print(f"Matriz de confusión: TP={tp} FN={fn} FP={fp} TN={tn}  "
          f"sensibilidad={tp/(tp+fn):.3f} especificidad={tn/(tn+fp):.3f}")
    print(f"Línea base (clase mayoritaria): {max(yv.mean(), 1 - yv.mean()):.3f}")

    # Incertidumbre predictiva de un paciente: ancho del IC95 de p
    ic = np.percentile(P, [2.5, 97.5], axis=0)
    print(f"Ancho medio del IC95 de los p_k de cada paciente: {(ic[1]-ic[0]).mean():.3f}")

    res.to_csv(os.path.join(a.entrada, "resumen_posterior.csv"))
    diag.to_csv(os.path.join(a.entrada, "diagnosticos.csv"))

    # ---- Figuras ----
    fig, ax = plt.subplots(dim, 1, figsize=(8, 1.2 * dim), sharex=True)
    for j in range(dim):
        for c in range(m):
            ax[j].plot(cad[c, ::50, j], lw=0.4)   # se dibuja 1 de cada 50
        ax[j].set_ylabel(nombres[j], rotation=0, ha="right", fontsize=7)
    ax[-1].set_xlabel("iteración tras burn-in (÷50)")
    fig.tight_layout(); fig.savefig(os.path.join(a.entrada, "trazas.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    k = np.arange(1, dim)
    ax.errorbar(res["media"].iloc[1:], k,
                xerr=[res["media"].iloc[1:] - res["IC95_inf"].iloc[1:],
                      res["IC95_sup"].iloc[1:] - res["media"].iloc[1:]], fmt="o", capsize=3)
    ax.axvline(0, color="k", lw=0.8, ls="--")
    ax.set_yticks(k); ax.set_yticklabels(nombres[1:])
    ax.set_xlabel("coeficiente (media e IC creíble 95 %)")
    fig.tight_layout(); fig.savefig(os.path.join(a.entrada, "coeficientes.png"), dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    fpr, tpr = curva_roc(yv, p)
    ax[0].plot(fpr, tpr); ax[0].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[0].set(title=f"ROC (AUC={auc:.2f})", xlabel="FPR", ylabel="TPR")
    bins = np.linspace(0, 1, 6); idx = np.digitize(p, bins[1:-1])
    xs = [p[idx == b].mean() for b in range(5) if (idx == b).any()]
    ys = [yv[idx == b].mean() for b in range(5) if (idx == b).any()]
    ax[1].plot(xs, ys, "o-"); ax[1].plot([0, 1], [0, 1], "k--", lw=0.7)
    ax[1].set(title="Calibración", xlabel="prob. predicha", ylabel="frecuencia observada")
    fig.tight_layout(); fig.savefig(os.path.join(a.entrada, "roc_calibracion.png"), dpi=110); plt.close(fig)

    # Histograma de los p_k (T.3.5, pag. 10): paciente mas seguro y mas incierto
    anch = ic[1] - ic[0]
    elegidos = [int(np.argmin(anch)), int(np.argmax(anch))]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for a_, i, tit in zip(ax, elegidos, ["Paciente con menor incertidumbre", "Paciente con mayor incertidumbre"]):
        a_.hist(P[:, i], bins=40, range=(0, 1), color="C0")
        a_.axvline(p[i], color="k", ls="--", lw=1)
        a_.set(title=f"{tit}\n(media p={p[i]:.2f}, y real={int(yv[i])})", xlabel="$p_k$")
    ax[0].set_ylabel("nº de muestras $w_k$")
    fig.tight_layout(); fig.savefig(os.path.join(a.entrada, "hist_pk.png"), dpi=110); plt.close(fig)
    print("\nFiguras y tablas guardadas en", a.entrada)


if __name__ == "__main__":
    main()
