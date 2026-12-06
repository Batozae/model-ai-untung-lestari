"""Pipeline preprocessing dan daftar model yang dibandingkan."""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import CAT, NUM

SEED = 42


def _onehot():
    # Kategori <5 data digabung otomatis; kategori baru ada saat serving diabaikan.
    return OneHotEncoder(min_frequency=5, handle_unknown="infrequent_if_exist")


def preprocessor(cat=CAT, num=NUM):
    parts = [("cat", _onehot(), cat)]
    if num:
        # Imputasi median dihitung dari data latih saja.
        parts.append(("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                       ("sc", StandardScaler())]), num))
    return ColumnTransformer(parts)


def make_models():
    return {
        "baseline_rata2": DummyRegressor(strategy="mean"),
        "ridge_harga": Pipeline([("p", preprocessor([], ["harga_beli_kg"])), ("m", Ridge(1.0))]),  # ditambah setelah ablasi
        "ridge_pengepul": Pipeline([("p", preprocessor(["pengepul"], [])), ("m", Ridge(1.0))]),
        "ridge": Pipeline([("p", preprocessor()), ("m", Ridge(1.0))]),
        "rf": Pipeline([("p", preprocessor()),
                        ("m", RandomForestRegressor(300, min_samples_leaf=5, random_state=SEED))]),
        "gb": Pipeline([("p", preprocessor()),
                        ("m", GradientBoostingRegressor(n_estimators=100, max_depth=2,
                                                        learning_rate=0.05, random_state=SEED))]),
    }