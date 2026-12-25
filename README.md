# Bayesian Logistic Regression with MCMC

A Bayesian classifier for mortality risk after heart failure, with a Metropolis-Hastings sampler written from scratch in NumPy. Built for the Machine Learning 3 course (AI degree, URJC).

It does not only predict: it also shows how much each clinical variable matters and how uncertain each estimate is.

## What's inside

| File | Contents |
|---|---|
| `datos.py` | Preprocessing and stratified train/validation split |
| `aprendizaje.py` | Model and Metropolis-Hastings sampler |
| `inferencia.py` | Convergence diagnostics (R-hat, ESS), posterior summary, metrics and plots |

## Usage

The data file (`fallo_cardiaco.csv`) is not included.

```bash
pip install -r requirements.txt
python aprendizaje.py --csv fallo_cardiaco.csv --salida res_sin_time
python inferencia.py --entrada res_sin_time
```

The full report (in Spanish) is in [`memoria_ML3_P2.pdf`](memoria_ML3_P2.pdf).
