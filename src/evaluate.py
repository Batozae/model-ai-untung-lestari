import pandas as pd
from sklearn.metrics import mean_absolute_error as mae, mean_squared_error
from .pipeline import SPECS, make_model, columns, eligible

def _fit_predict(name, tr, ev):
    m, cols = make_model(name), columns(name) or ["harga_beli_kg"]
    m.fit(tr[cols], tr["rendemen"])
    return m.predict(ev[cols])

def tabel_ablasi(tr, va, te):
    rows = []
    for n in SPECS:
        r = {"model": n, "eligible": eligible(n)}
        for tag, ev in (("val", va), ("test", te)):
            p = _fit_predict(n, tr, ev)
            r[f"MAE_{tag}"] = mae(ev.rendemen, p) * 100
            r[f"RMSE_{tag}"] = mean_squared_error(ev.rendemen, p) ** 0.5 * 100
            r[f"MAEbiaya_{tag}"] = mae(ev.harga_beli_kg / ev.rendemen, ev.harga_beli_kg / p)
        rows.append(r)
    R = pd.DataFrame(rows)
    b = R.loc[R.model == "baseline_rata2"].iloc[0]
    R["perbaikan_val_%"] = (1 - R.MAE_val / b.MAE_val) * 100
    R["perbaikan_test_%"] = (1 - R.MAE_test / b.MAE_test) * 100
    return R

def pick_model(R, tol=0.1):
    c = R[R.eligible]
    dekat = c[c.MAE_val - c.MAE_val.min() < tol]
    urut = {n: i for i, n in enumerate(SPECS)}
    return min(dekat.model, key=urut.get)