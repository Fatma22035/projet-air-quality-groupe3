import pandas as pd

from src import config
from src.data import load_raw, clean
from src import imputation as imp


def _donnees():
    # log=False : les tests ne doivent pas écrire dans reports/prep_log.csv
    return clean(load_raw(log=False), log=False)


def test_impute_online_est_causale():
    """Imputer avec les données jusqu'à t donne la même valeur à t
    qu'avec toute la série : aucune information future n'est utilisée."""
    df = _donnees()
    y = df[config.TARGET]
    trous = df.index[y.isna() & (df.index > pd.Timestamp(config.TRAIN_END))]
    full = imp.impute_online(df, "kalman_exog_filter", [config.TARGET])
    for t in trous[::200][:3]:
        part = imp.impute_online(df.loc[:t], "kalman_exog_filter", [config.TARGET])
        assert abs(part.loc[t, config.TARGET] - full.loc[t, config.TARGET]) < 1e-6


def test_plus_aucun_manquant_sur_la_cible():
    df = _donnees()
    out = imp.impute_online(df, "ffill", [config.TARGET])
    premier = df[config.TARGET].first_valid_index()
    assert out.loc[premier:, config.TARGET].isna().sum() == 0