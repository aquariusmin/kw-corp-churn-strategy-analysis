"""
reproduce.py — 이력서·포트폴리오에 인용된 수치를 이 저장소 안에서 다시 계산합니다.

실행:
    pip install -r requirements.txt
    python reproduce.py

출력:
    stdout 지표표 + outputs/metrics.csv, outputs/eda_contract.csv, outputs/eda_tenure.csv

두 개의 표본이 나옵니다. 혼용하지 마세요.
    - EDA 7,043행  : 원자료 전체. 계약 유형별·가입기간별 이탈률은 이 표본 기준입니다.
    - 모델링 7,032행: TotalCharges가 공백인 11행을 제거한 뒤 학습에 사용한 표본입니다.

모델 비교는 Test_Result.py의 설정을 그대로 따릅니다
(70:30 분할, random_state=42, stratify 없음, StandardScaler 적용).
"""

from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA = Path(__file__).parent / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUT = Path(__file__).parent / "outputs"
RANDOM_STATE = 42
TENURE_BINS = [0, 12, 24, 48, 72]
TENURE_LABELS = ["0-12", "13-24", "25-48", "49-72"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df.columns = df.columns.str.strip()
    df["churn_flag"] = (df["Churn"] == "Yes").astype(int)
    return df


def run_eda(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """포트폴리오에 실린 이탈률 표. 원자료 7,043행 전체 기준."""
    contract = (
        raw.groupby("Contract")["churn_flag"]
        .agg(churn_rate_pct=lambda s: round(s.mean() * 100, 2), customers="size")
        .reindex(["Month-to-month", "One year", "Two year"])
        .reset_index()
    )

    binned = raw.assign(
        tenure_band=pd.cut(
            raw["tenure"], bins=TENURE_BINS, labels=TENURE_LABELS, include_lowest=True
        )
    )
    tenure = (
        binned.groupby("tenure_band", observed=True)["churn_flag"]
        .agg(churn_rate_pct=lambda s: round(s.mean() * 100, 2), customers="size")
        .reset_index()
    )
    return contract, tenure


def build_model_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Test_Result.py와 동일한 전처리."""
    df = raw.drop(columns=["churn_flag"]).replace(" ", np.nan)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna()
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    for col in ["Partner", "Dependents", "PhoneService", "PaperlessBilling"]:
        df[col] = df[col].map({"Yes": 1, "No": 0})
    df["gender"] = df["gender"].map({"Female": 1, "Male": 0})
    df = df.drop(columns=["customerID"])
    categorical = df.select_dtypes(include="object").columns
    return pd.get_dummies(df, columns=list(categorical))


def compare_models(frame: pd.DataFrame) -> pd.DataFrame:
    X = frame.drop(columns=["Churn"])
    y = frame["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=RANDOM_STATE
    )
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "SVM": SVC(probability=True, random_state=RANDOM_STATE),
        "ANN": MLPClassifier(random_state=RANDOM_STATE),
        "XGBoost": xgb.XGBClassifier(random_state=RANDOM_STATE),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]
        rows.append(
            {
                "model": name,
                "accuracy": accuracy_score(y_test, pred),
                "precision": precision_score(y_test, pred),
                "recall": recall_score(y_test, pred),
                "f1": f1_score(y_test, pred),
                "roc_auc": roc_auc_score(y_test, proba),
            }
        )
    return pd.DataFrame(rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    raw = load_raw()
    print(f"환경  : pandas {pd.__version__} · scikit-learn {sklearn.__version__} · xgboost {xgb.__version__}")
    print(f"원자료: {len(raw):,}행\n")

    contract, tenure = run_eda(raw)
    print("=== 계약 유형별 이탈률 (원자료 7,043행) ===")
    print(contract.to_string(index=False))
    print("\n=== 가입기간(개월)별 이탈률 (원자료 7,043행) ===")
    print(tenure.to_string(index=False))

    frame = build_model_frame(raw)
    print(f"\n모델링 표본: {len(frame):,}행 (TotalCharges 공백 {len(raw) - len(frame)}행 제거)")

    metrics = compare_models(frame)
    print("\n=== 7개 분류모형 비교 (테스트셋 30%) ===")
    print(metrics.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    best = metrics.iloc[0]
    print(f"\n최고 ROC-AUC: {best['model']} = {best['roc_auc']:.4f}")
    print(
        "\n주의: 이 값은 라이브러리 버전에 따라 소수 셋째 자리에서 달라질 수 있습니다.\n"
        "      2025년 최초 보고값은 0.842였고, 위 환경에서 다시 계산한 값은 표에 있는 값입니다.\n"
        "      이력서·포트폴리오에는 이 스크립트가 출력한 값을 씁니다."
    )

    contract.to_csv(OUT / "eda_contract.csv", index=False)
    tenure.to_csv(OUT / "eda_tenure.csv", index=False)
    metrics.to_csv(OUT / "metrics.csv", index=False)
    print(f"\n저장: {OUT/'metrics.csv'}, {OUT/'eda_contract.csv'}, {OUT/'eda_tenure.csv'}")


if __name__ == "__main__":
    main()
