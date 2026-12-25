"""Aprendizaje: regresion logistica bayesiana con Metropolis-Hastings (Tema 3).

Notacion de clase (T.3.5):  p(y=1|x) = 1/(1+exp(-w^T x)),  x = [1, x1..xD].
  A priori:       w ~ MVN(0, sigma_prior^2 I)                  (T.3.5, pag. 5)
  Verosimilitud:  Bernoulli, iid                               (T.3.5, pag. 6)
  A posteriori:   log p(w|X,Y) = log p(w) + log p(X,Y|w) - log Z  (Z desconocida)

Muestreo (T.3.4, caso continuo): Metropolis-Hastings con propuesta simetrica
  q(w'|w_t) = N(w_t, sigma_prop^2 I)  =>  alpha = min(1, p~(w') / p~(w_t)).
  Las primeras iteraciones se descartan (burn-in).

Uso:
    python aprendizaje.py --csv fallo_cardiaco.csv --salida res_sin_time
    python aprendizaje.py --csv fallo_cardiaco.csv --salida res_con_time --usar_tiempo
Solo NumPy y Pandas. Codigo propio basado en el pseudocodigo de las diapositivas.
"""
import argparse
import os
import numpy as np
import pandas as pd

from datos import cargar_csv, preparar_datos


class RegresionLogisticaBayesiana:
    """Posterior (sin normalizar) de una regresion logistica con prior normal."""

    def __init__(self, X, y, sigma_prior=5.0):
        """X (N,D) estandarizada, y (N,) en {0,1}. Se anade la columna de 1s (w0).

        sigma_prior: desviacion tipica del prior MVN(0, sigma^2 I) sobre w.
        """
        self.X = np.column_stack([np.ones(len(X)), X])
        self.y = y
        self.dim = self.X.shape[1]          # D + 1 parametros
        self.sigma_prior = sigma_prior

    def log_prior(self, w):
        """log p(w) para MVN(0, sigma^2 I), sin constantes."""
        return -0.5 * np.sum(w ** 2) / self.sigma_prior ** 2

    def log_verosimilitud(self, w):
        """log p(X,Y|w) = sum_i [ y_i w^T x_i - log(1 + exp(w^T x_i)) ]."""
        z = self.X @ w
        # logaddexp(0, z) = log(1+e^z) sin desbordamiento
        return np.sum(self.y * z - np.logaddexp(0.0, z))

    def log_posterior(self, w):
        """log p~(w|X,Y) = log p(w) + log p(X,Y|w)   (se ignora -log Z)."""
        return self.log_prior(w) + self.log_verosimilitud(w)


def metropolis_hastings(modelo, w0, n_iter, burn_in, sigma_prop, rng):
    """Una cadena de Metropolis-Hastings con propuesta gaussiana simetrica.

    Parametros
    ----------
    modelo : objeto con log_posterior(w).
    w0 : estado inicial (D+1,).
    n_iter : iteraciones totales (incluido el burn-in).
    burn_in : numero de primeras muestras que se descartan.
    sigma_prop : desviacion tipica de la propuesta q(w'|w_t)=N(w_t, sigma^2 I).
    rng : numpy.random.Generator.

    Devuelve (muestras (n_iter-burn_in, D+1), tasa de aceptacion tras burn-in).
    """
    w = w0.copy()
    lp = modelo.log_posterior(w)
    cadena = np.empty((n_iter, len(w)))
    aceptadas = 0
    for t in range(n_iter):
        w_prop = w + sigma_prop * rng.standard_normal(len(w))   # 2. propuesta
        lp_prop = modelo.log_posterior(w_prop)
        # 3-4. alpha = min(1, p~(w')/p~(w_t)); u <= alpha, en logaritmos
        if np.log(rng.random()) <= lp_prop - lp:
            w, lp = w_prop, lp_prop
            if t >= burn_in:
                aceptadas += 1
        cadena[t] = w                                           # si rechaza: x_{t+1}=x_t
    return cadena[burn_in:], aceptadas / (n_iter - burn_in)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", default="fallo_cardiaco.csv")
    ap.add_argument("--salida", default="resultados")
    ap.add_argument("--usar_tiempo", action="store_true",
                    help="incluye la variable 'time' (por defecto se excluye)")
    ap.add_argument("--cadenas", type=int, default=4)
    ap.add_argument("--n_iter", type=int, default=105000)
    ap.add_argument("--burn_in", type=int, default=5000)
    ap.add_argument("--sigma_prop", type=float, default=0.14)
    ap.add_argument("--sigma_prior", type=float, default=5.0)
    ap.add_argument("--semilla", type=int, default=2025)
    a = ap.parse_args()

    os.makedirs(a.salida, exist_ok=True)
    prep = preparar_datos(cargar_csv(a.csv), usar_tiempo=a.usar_tiempo, semilla=a.semilla)
    modelo = RegresionLogisticaBayesiana(prep["X_train"], prep["y_train"], a.sigma_prior)

    cadenas, tasas = [], []
    for k in range(a.cadenas):
        rng = np.random.default_rng([a.semilla, k])
        w0 = rng.normal(0.0, 0.5, modelo.dim)       # inicio distinto en cada cadena
        m, tasa = metropolis_hastings(modelo, w0, a.n_iter, a.burn_in, a.sigma_prop, rng)
        cadenas.append(m)
        tasas.append(tasa)
        print(f"cadena {k}: aceptacion = {tasa:.3f}")

    # Resultados en ficheros de texto legibles (sin formatos binarios)
    nombres = ["w0_intercepto"] + prep["nombres"]
    filas = []
    for k, m in enumerate(cadenas):
        tabla = pd.DataFrame(m, columns=nombres)
        tabla.insert(0, "iteracion", np.arange(len(m)))
        tabla.insert(0, "cadena", k)
        filas.append(tabla)
    pd.concat(filas).to_csv(os.path.join(a.salida, "muestras.csv"), index=False,
                            float_format="%.5f")
    with open(os.path.join(a.salida, "config.txt"), "w") as f:
        f.write(f"csv={a.csv}\nusar_tiempo={a.usar_tiempo}\nsemilla={a.semilla}\n"
                f"burn_in={a.burn_in}\nn_iter={a.n_iter}\nsigma_prop={a.sigma_prop}\n"
                f"sigma_prior={a.sigma_prior}\n"
                f"tasas_aceptacion={','.join(f'{t:.4f}' for t in tasas)}\n")
    print("Guardado en", a.salida, "(muestras.csv y config.txt)")


if __name__ == "__main__":
    main()
