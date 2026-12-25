"""Preprocesado de datos para la regresión logística bayesiana (fallo cardiaco).

Funciones auxiliares compartidas por aprendizaje.py e inferencia.py.
Código original; solo NumPy y Pandas.
"""
import numpy as np
import pandas as pd

# Variables continuas que se estandarizan (con log previo en las muy asimétricas)
COLS_LOG = ["creatinine_phosphokinase", "serum_creatinine"]
COLS_CONT = ["age", "creatinine_phosphokinase", "ejection_fraction",
             "platelets", "serum_creatinine", "serum_sodium", "time"]
COLS_BIN = ["anaemia", "diabetes", "high_blood_pressure", "sex", "smoking"]
ETIQUETA = "DEATH_EVENT"


def cargar_csv(ruta):
    """Lee el CSV y devuelve un DataFrame.

    Parámetros
    ----------
    ruta : str
        Ruta a fallo_cardiaco.csv.
    """
    return pd.read_csv(ruta)


def separar_estratificado(y, frac_val=0.25, semilla=0):
    """Devuelve índices (train, val) manteniendo la proporción de clases.

    Parámetros
    ----------
    y : ndarray (n,)  etiquetas 0/1.
    frac_val : float  fracción de ejemplos para validación.
    semilla : int     semilla del generador aleatorio.
    """
    rng = np.random.default_rng(semilla)
    idx_val = []
    for clase in (0, 1):
        idx = np.flatnonzero(y == clase)
        rng.shuffle(idx)
        idx_val.append(idx[: int(round(frac_val * len(idx)))])
    idx_val = np.sort(np.concatenate(idx_val))
    idx_train = np.setdiff1d(np.arange(len(y)), idx_val)
    return idx_train, idx_val


def preparar_datos(df, usar_tiempo=False, frac_val=0.25, semilla=0):
    """Preprocesa el DataFrame y lo divide en entrenamiento y validación.

    - Aplica log a CPK y creatinina sérica (muy asimétricas).
    - Estandariza las variables continuas con media/desviación del
      conjunto de ENTRENAMIENTO (evita fuga de información).
    - Las binarias se dejan en {0,1}.
    - Por defecto se excluye 'time' (ver memoria: fuga de información).

    Devuelve un diccionario con X_train, y_train, X_val, y_val, nombres y
    los parámetros de estandarización (para aplicar a pacientes nuevos).
    """
    df = df.copy()
    cont = [c for c in COLS_CONT if usar_tiempo or c != "time"]
    for c in COLS_LOG:
        df[c] = np.log(df[c])
    y = df[ETIQUETA].to_numpy(dtype=float)
    cols = cont + COLS_BIN
    X = df[cols].to_numpy(dtype=float)

    i_tr, i_va = separar_estratificado(y, frac_val, semilla)
    n_cont = len(cont)
    mu = X[i_tr, :n_cont].mean(axis=0)
    sd = X[i_tr, :n_cont].std(axis=0)
    X[:, :n_cont] = (X[:, :n_cont] - mu) / sd
    return dict(X_train=X[i_tr], y_train=y[i_tr], X_val=X[i_va], y_val=y[i_va],
                nombres=cols, mu=mu, sd=sd, n_cont=n_cont, cols_log=COLS_LOG)


def estandarizar_nuevo(df_nuevo, prep):
    """Aplica el mismo preprocesado a pacientes nuevos (DataFrame sin etiqueta)."""
    df = df_nuevo.copy()
    for c in prep["cols_log"]:
        df[c] = np.log(df[c])
    X = df[list(prep["nombres"])].to_numpy(dtype=float)
    X[:, :prep["n_cont"]] = (X[:, :prep["n_cont"]] - prep["mu"]) / prep["sd"]
    return X
