from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42

def _pre(cat, num):
    return ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cat),
                              ("n", StandardScaler(), num)])

# nama -> (cat, num, estimator). Urutan dari yang paling sederhana.
SPECS = {
    "baseline_rata2":       ([], [], DummyRegressor()),
    "ridge_harga":          ([], ["harga_beli_kg"], Ridge(1.0)),
    "ridge_pengepul":       (["pengepul"], [], Ridge(1.0)),
    "ridge_pengepul_harga": (["pengepul"], ["harga_beli_kg"], Ridge(1.0)),
    "ridge_semua":          (["pengepul", "oven"], ["harga_beli_kg", "berat_kg"], Ridge(1.0)),
    "rf": (["pengepul", "oven"], ["harga_beli_kg", "berat_kg"],
           RandomForestRegressor(300, min_samples_leaf=10, random_state=SEED)),
    "gb": (["pengepul", "oven"], ["harga_beli_kg", "berat_kg"],
           GradientBoostingRegressor(n_estimators=150, learning_rate=0.05,
                                     max_depth=2, random_state=SEED)),
}

def make_model(name):
    cat, num, est = SPECS[name]
    return est if not cat and not num else make_pipeline(_pre(cat, num), est)

def columns(name):
    cat, num, _ = SPECS[name]
    return cat + num

def eligible(name):
    return "pengepul" in SPECS[name][0]