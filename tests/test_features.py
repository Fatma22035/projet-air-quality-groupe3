import pandas as pd

from src import config
from src.data import load_raw, clean, split_with_gap
from src import features as fe
from src import imputation as imp


def _entrees():
    # Entrées imputées par ffill (rapide) : on teste ici build_features, pas le Kalman
    df = clean(load_raw(log=False), log=False)
    inp = imp.impute_online(df, "ffill", indicator=False)
    inp[f"{config.TARGET}_manquant"] = df[config.TARGET].isna().astype(int)
    return df, inp


def test_features_causales():
    """Les variables calculées à t avec les données jusqu'à t seulement
    sont identiques à celles calculées avec toute la série."""
    df, inp = _entrees()
    X, _ = fe.build_features(inp)
    times = [df.index[2000], df.index[6000], df.index[8000]]
    check = fe.causality_check(inp, X, times)
    assert check["causal"].all(), check


def test_cible_dans_le_bloc_et_mesuree():
    """Aucune ligne d'un bloc n'a sa cible t + H hors du bloc, ni imputée."""
    df, inp = _entrees()
    X, _ = fe.build_features(inp)
    y = fe.make_target(df[config.TARGET])
    for bloc in split_with_gap(df):
        Xb, yb = fe.assemble(X, y, bloc)
        cible = Xb.index + pd.Timedelta(hours=config.HORIZON)
        assert cible.max() <= bloc.index.max()
        assert df.loc[cible, config.TARGET].notna().all()