#!/usr/bin/env python3
"""Train models on elections data

Usage
-----
    uv run python -m union_elections_modeling.modeling.train
    uv run python union_elections_modeling/modeling/train.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pickle
import xgboost as xgb

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegressionCV, LinearRegression, RidgeCV, LassoCV, ElasticNetCV
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from pydantic import BaseModel
from typing import Literal
from xgboost import Booster

from union_elections_modeling.modeling.data import (
    PROJECT_ROOT, CLF_TARGET, REG_TARGET,
    build_regression_dataset, build_classification_dataset,
)
from union_elections_modeling.modeling.features import (
    FEATURES, derive_features, preprocessor_pipeline,
)


class randomForestModelConfig(BaseModel):
    """Hyperparameters selected from experiments
    
    Random forest model does not require dropping a reference level 
    when one hot encoding.
    """
    max_depth: int = 20
    min_samples_leaf: int = 1
    n_estimators: int = 185
    drop_ref_level: bool = False
    random_state: int = 1


class logisticRegressionModelConfig(BaseModel):
    drop_ref_level: bool = True
    C: float = 1E-1  # Value from testing in training.ipynb but logisticRegressionCV can just select best value automatically
    solver: Literal['lbfgs', 'liblinear'] = 'liblinear'
    cv_folds: int = 5
    max_iter: int = 10000


class linearRegressionModelConfig(BaseModel):
    drop_ref_level: bool = True
    select_model: Literal['Linear', 'Ridge', 'Lasso', 'ElasticNet', None] = None
    solver: Literal['lbfgs', 'liblinear'] = 'liblinear'
    cv_folds: int = 5
    max_iter: int = 10000


class xgboostModelConfig(BaseModel):
    drop_ref_level: bool = False
    num_boost_round: int = 130
    eta: float = 0.045
    max_depth: int = 15
    min_child_weight: int = 1
    objective: str = 'binary:logistic'
    eval_metric: str = 'auc'


def train_random_forest(cfg: randomForestModelConfig) -> Pipeline:
    """Random forest: best model for this dataset"""
    print("\nTraining random forest classifier on election outcome...")

    data = derive_features(build_classification_dataset())
    df_train, df_test = train_test_split(data, test_size=0.2, random_state=1)

    y_train = df_train[CLF_TARGET]
    y_test = df_test[CLF_TARGET]
    X_train, X_test = df_train[FEATURES], df_test[FEATURES]

    print(f"Test: {len(X_test)} rows, Train: {len(X_train)} rows")

    pipeline = Pipeline([
        ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)),
        ("model", RandomForestClassifier(
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            min_samples_leaf=cfg.min_samples_leaf,
            random_state=cfg.random_state
        ))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)

    print(f"With max_depth: {cfg.max_depth}, min_samples_leaf: {cfg.min_samples_leaf}, and n_estimators: {cfg.n_estimators}")
    print(f"ROC AUC with full training data on test dataset is {auc:.4f}")

    return pipeline


def train_logistic_regression(cfg: logisticRegressionModelConfig) -> Pipeline:
    """Logistic regression based on parameter tuning from notebook"""
    print("\nTraining logistic classification of election outcome...")

    df = derive_features(build_classification_dataset())
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

    y_train =  df_train[CLF_TARGET].values
    y_test = df_test[CLF_TARGET].values
    X_train, X_test = df_train[FEATURES], df_test[FEATURES]

    Cs = np.logspace(-2, 2, 10)

    pipeline = Pipeline([
        ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)),
        ("model", LogisticRegressionCV(
            Cs=Cs,
            solver=cfg.solver,
            cv=cfg.cv_folds,
            max_iter=cfg.max_iter,
        ))
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_pred)
    print(f"ROC AUC with full training data on test data: {auc:.4f}")

    return pipeline


def train_linear_regression(cfg: linearRegressionModelConfig) -> Pipeline:
    """Linear models with different form of regularization"""
    print("\nTraining linear regression on vote margin...")

    df = derive_features(build_regression_dataset())
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

    y_train =  df_train[REG_TARGET].values
    y_test = df_test[REG_TARGET].values

    alphas = np.logspace(-3, 3, 50)
    l1_ratios = [.1, .5, .7, .9, .95, 1]

    models = {
        "Linear": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)),
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)),
            ("model", RidgeCV(alphas=alphas, cv=cfg.cv_folds)),
        ]),
        "Lasso": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)),
            ("model", LassoCV(alphas=alphas, cv=cfg.cv_folds, max_iter=cfg.max_iter)),
        ]),
        "ElasticNet": Pipeline([
            ("preprocess", preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)),
            ("model", ElasticNetCV(l1_ratio=l1_ratios, alphas=alphas, cv=cfg.cv_folds, max_iter=cfg.max_iter)),
        ]),
    }

    if cfg.select_model:
        print(f"Selecting specific linear mode: {cfg.select_model}")
        models = {cfg.select_model: models.get(cfg.select_model)}

    model_choice = {"pipeline": None, "r2": 0, "rmse": np.inf}
    for name, pipe in models.items():
        pipe.fit(df_train[FEATURES], y_train)
        pred = pipe.predict(df_test[FEATURES])
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)
        est = pipe.named_steps["model"]
        print(f"{name:10s} RMSE: {rmse:.4f}  R^2: {r2:.4f}"
            + (f"  alpha: {est.alpha_:.4f}  " if name != "Linear" else "")
            + (f"  l1_ratio: {est.l1_ratio_}" if name == "ElasticNet" else "")
        )
        if rmse < model_choice['rmse']:
            model_choice = {
                "name": name,
                "pipeline": pipe,
                "r2": r2,
                "rmse": rmse
            }
    print(f"Linear model selected is {model_choice['name']}")

    return model_choice["pipeline"]


def train_xgboost(cfg: xgboostModelConfig) -> tuple[Pipeline, Booster]:
    """"""
    print("\nTraining XGBoost classifier on election outcome...")
    df = derive_features(build_classification_dataset())
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

    pre_pipe = preprocessor_pipeline(df_train, drop_ref_level=cfg.drop_ref_level)
    X_train = pre_pipe.fit_transform(df_train[FEATURES])
    X_test = pre_pipe.transform(df_test[FEATURES])
    y_train, y_test = df_train[CLF_TARGET], df_test[CLF_TARGET]

    f_list = list(pre_pipe.get_feature_names_out())
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=f_list)
    dtest = xgb.DMatrix(X_test, label=y_test, feature_names=f_list)
    watchlist = [(dtrain, 'train')]

    xgb_params = {
        'eta': cfg.eta, 
        'max_depth': cfg.max_depth,
        'min_child_weight': cfg.min_child_weight,

        'objective': cfg.objective,
        'eval_metric': cfg.eval_metric,

        'nthread': 8, 'seed': 1, 'verbosity': 0,
    }
    # evals_result = {}
    model = xgb.train(
        xgb_params, dtrain, 
        num_boost_round=cfg.num_boost_round,
        evals=watchlist,
        # evals_result=evals_result
    )
    
    y_pred = model.predict(dtest)
    auc = roc_auc_score(y_test, y_pred)
    print(f"ROC AUC with full training data on test data: {auc:.4f}")

    return pre_pipe, model


def save_model(filename, pipeline: Pipeline) -> None:
    """"""
    with open(filename, 'wb') as f_out:
        pickle.dump(pipeline, f_out)

    print(f"Model saved to {Path(filename).resolve()}")


def main() -> int:
    train_xgboost(xgboostModelConfig())

    # train_linear_regression(
    #     linearRegressionModelConfig(drop_ref_level=True)
    # )

    # train_logistic_regression(
    #     logisticRegressionModelConfig(drop_ref_level=True)
    # )

    # pipeline = train_random_forest(
    #     randomForestModelConfig()
    # )
    # filename = PROJECT_ROOT / "data" / "random_forest_model.bin"
    # save_model(filename, pipeline)
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
