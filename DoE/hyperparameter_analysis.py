"""
hyperparameter_analysis.py
===========================================================
Análise estatística de hiperparâmetros para experimentos de
Deep Learning.

OBJETIVO
--------
Este script recebe um CSV contendo resultados de vários
treinamentos de uma rede neural e produz uma análise que
combina:

1. estatística descritiva;
2. efeitos principais;
3. interações entre hiperparâmetros;
4. regressão com OLS;
5. LassoCV e RidgeCV;
6. importância por permutação;
7. análise de sensibilidade;
8. ANOVA quando apropriado;
9. modelo não linear (Random Forest);
10. análise de importância por hiperparâmetro;
11. ranking conjunto de evidências;
12. identificação de regiões promissoras para refinamento.

IMPORTANTE
----------
Este arquivo ANALISA experimentos já executados. Ele NÃO
treina a rede neural.

A unidade de análise deve ser um experimento de treinamento.
Se a mesma configuração foi executada com várias seeds, cada
seed deve aparecer como uma linha.

Exemplo mínimo de CSV:

experiment_id,seed,learning_rate,batch_size,dropout,num_layers,hidden_size,weight_decay,validation_f1
1,1,0.0001,16,0.1,2,128,0.00001,0.79
2,2,0.0001,16,0.1,2,128,0.00001,0.81
3,1,0.0003,32,0.3,4,256,0.00010,0.86

DEPENDÊNCIAS
------------
pip install pandas numpy scikit-learn statsmodels scipy matplotlib

EXEMPLO
-------
python hyperparameter_analysis.py \
    --input avaliacao/data.csv \
    --output-dir avaliacao/analysis \
    --response validation_f1 \
    --factors learning_rate batch_size dropout num_layers hidden_size weight_decay \
    --categorical optimizer scheduler \
    --log-factors learning_rate weight_decay \
    --top-k-interactions 15 \
    --n-estimators 500

NOTA SOBRE CAUSALIDADE
----------------------
Os resultados mostram associações dentro do espaço experimental
observado. Eles não devem ser interpretados automaticamente como
efeitos causais universais.

NOTA SOBRE TESTE FINAL
----------------------
A análise deve usar exclusivamente dados de validação para orientar
a escolha de hiperparâmetros. O conjunto de teste final deve ficar
isolado até a avaliação final do modelo escolhido.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.inspection import permutation_importance
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import GroupKFold, KFold, cross_val_predict
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    STATSMODELS_AVAILABLE = True
except ImportError:
    STATSMODELS_AVAILABLE = False


# ============================================================
# UTILIDADES
# ============================================================

def safe_name(value: str) -> str:
    """Converte nomes em strings seguras para nomes de arquivos."""
    return (
        str(value)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
    )


def log_transform_series(series: pd.Series) -> pd.Series:
    """
    Aplica log10.

    Learning rate, weight decay e outros hiperparâmetros positivos
    costumam ser explorados em escala logarítmica. Por isso, analisar
    log10(valor) pode representar melhor a distância entre os níveis.

    Valores <= 0 não podem receber log10 e são preservados como NaN.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    return np.where(numeric > 0, np.log10(numeric), np.nan)


def rank01(values: pd.Series, higher_is_better: bool = True) -> pd.Series:
    """
    Converte valores em um ranking normalizado entre 0 e 1.

    1 = melhor posição.
    """
    ranks = values.rank(method="average", ascending=not higher_is_better)
    if len(ranks) <= 1:
        return pd.Series(np.ones(len(ranks)), index=values.index)
    return 1.0 - (ranks - 1) / (len(ranks) - 1)


def ensure_dir(path: str | Path) -> Path:
    """Cria diretório de saída caso não exista."""
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def require_sklearn() -> None:
    """Fail with an actionable message only when model analyses are requested."""
    if not SKLEARN_AVAILABLE:
        raise RuntimeError(
            "scikit-learn is required for regression and permutation analyses. "
            "Install dependencies with: python -m pip install -r DoE/requirements.txt"
        )


def response_sort_ascending(response_direction: str) -> bool:
    """Return the sort order that puts the best response first."""
    if response_direction == "maximize":
        return False
    if response_direction == "minimize":
        return True
    raise ValueError("response_direction must be 'minimize' or 'maximize'.")


# ============================================================
# LEITURA E VALIDAÇÃO
# ============================================================

def load_and_validate(
    input_path: str,
    factors: List[str],
    categorical: List[str],
    response: str,
    required_columns: List[str] | None = None,
) -> pd.DataFrame:
    """
    Lê o CSV e verifica se as colunas necessárias existem.

    Não exige mais que dois níveis por fator. Essa é uma diferença
    importante em relação ao script original: aqui podemos trabalhar
    com hiperparâmetros que possuem vários níveis.
    """
    df = pd.read_csv(input_path)

    required = list(
        dict.fromkeys(factors + categorical + (required_columns or []) + [response])
    )
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Colunas obrigatórias ausentes no CSV: {missing}\n"
            f"Colunas encontradas: {list(df.columns)}"
        )

    # A variável resposta precisa ser numérica.
    df[response] = pd.to_numeric(df[response], errors="coerce")

    before = len(df)
    df = df.dropna(subset=[response]).copy()
    removed = before - len(df)

    if removed:
        print(
            f"[AVISO] {removed} linhas foram removidas porque "
            f"'{response}' não era numérico."
        )

    if len(df) < 5:
        raise ValueError(
            "Poucos experimentos para uma análise estatística útil. "
            "São necessárias pelo menos algumas dezenas de observações "
            "para análises mais estáveis."
        )

    return df


# ============================================================
# PREPARAÇÃO DOS HIPERPARÂMETROS
# ============================================================

def prepare_features(
    df: pd.DataFrame,
    factors: List[str],
    categorical: List[str],
    log_factors: List[str],
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """
    Cria uma matriz de características para os modelos estatísticos.

    - Fatores numéricos permanecem numéricos.
    - Fatores categóricos são tratados posteriormente por OneHotEncoder.
    - Fatores em log são representados por colunas *_log10 nos modelos.

    Retorna:
        df_features: dataframe com as variáveis preparadas
        numeric_features
        categorical_features
    """
    data = df.copy()

    numeric_features = []
    categorical_features = []

    for factor in factors:
        if factor in categorical:
            data[factor] = data[factor].astype(str)
            categorical_features.append(factor)
        else:
            data[factor] = pd.to_numeric(data[factor], errors="coerce")
            numeric_features.append(factor)

    # Mantém o valor original para relatórios descritivos e usa log10 nos modelos.
    for factor in log_factors:
        if factor not in data.columns:
            continue
        if factor in categorical:
            print(
                f"[AVISO] '{factor}' é categórico e foi ignorado em --log-factors."
            )
            continue

        log_col = f"{factor}_log10"
        data[log_col] = log_transform_series(data[factor])
        numeric_features.remove(factor)
        numeric_features.append(log_col)

    # Remove linhas que não possuem os fatores necessários.
    required_for_model = numeric_features + categorical_features
    data = data.dropna(subset=required_for_model).copy()

    return data, numeric_features, categorical_features


# ============================================================
# ESTATÍSTICA DESCRITIVA
# ============================================================

def descriptive_analysis(
    df: pd.DataFrame,
    factors: List[str],
    response: str,
    out_dir: Path,
) -> pd.DataFrame:
    """
    Para cada hiperparâmetro, calcula média, desvio padrão,
    quantidade e mediana da resposta em cada nível observado.

    Isso responde perguntas simples como:
        "Qual foi o F1 médio quando dropout = 0.1?"
    """
    rows = []

    for factor in factors:
        grouped = (
            df.groupby(factor, dropna=False)[response]
            .agg(["mean", "std", "median", "min", "max", "count"])
            .reset_index()
        )

        for _, row in grouped.iterrows():
            rows.append(
                {
                    "factor": factor,
                    "level": row[factor],
                    "mean_response": row["mean"],
                    "std_response": row["std"],
                    "median_response": row["median"],
                    "min_response": row["min"],
                    "max_response": row["max"],
                    "count": row["count"],
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(out_dir / "01_descriptive_by_level.csv", index=False)
    return result


# ============================================================
# MELHORES CONFIGURAÇÕES OBSERVADAS
# ============================================================

def best_observed_configurations(
    df: pd.DataFrame,
    factors: List[str],
    response: str,
    out_dir: Path,
    top_n: int = 20,
    response_direction: str = "maximize",
) -> pd.DataFrame:
    """
    Mostra as melhores configurações OBSERVADAS.

    Isso é diferente de prever uma configuração nova.
    Estamos apenas perguntando:
        "Entre os experimentos realmente executados, quais foram os melhores?"
    """
    identifiers = [
        column
        for column in ("configuration_id", "run_id", "seed")
        if column in df.columns
    ]
    columns = list(dict.fromkeys([*identifiers, *factors, response]))
    result = df[columns].sort_values(
        response,
        ascending=response_sort_ascending(response_direction),
    ).head(top_n)
    result.to_csv(out_dir / "02_best_observed_configurations.csv", index=False)
    return result


# ============================================================
# INTERAÇÕES
# ============================================================

def build_pairwise_interactions(
    df: pd.DataFrame,
    factors: List[str],
    response: str,
    out_dir: Path,
    top_k: int = 15,
) -> pd.DataFrame:
    """
    Analisa interações de dois fatores.

    Para variáveis numéricas, cria um termo X1 * X2.
    Para categóricas, usa codificação simples apenas para medir
    associação em uma regressão auxiliar.

    A função não afirma causalidade. O objetivo é descobrir quais
    pares merecem investigação mais profunda.

    Para muitos hiperparâmetros, analisar apenas interações de segunda
    ordem é deliberadamente mais seguro do que criar todas as
    interações de ordem 3, 4, 5...
    """
    numeric = [
        c for c in factors
        if pd.api.types.is_numeric_dtype(df[c])
    ]

    rows = []

    if len(numeric) < 2:
        result = pd.DataFrame(
            columns=["factor_a", "factor_b", "correlation_abs", "interaction_strength"]
        )
        result.to_csv(out_dir / "03_pairwise_interactions.csv", index=False)
        return result

    for a, b in itertools.combinations(numeric, 2):
        temp = df[[a, b, response]].dropna()

        if len(temp) < 5:
            continue

        interaction = temp[a] * temp[b]

        # Correlação da interação com a resposta.
        corr = interaction.corr(temp[response])

        rows.append(
            {
                "factor_a": a,
                "factor_b": b,
                "correlation_abs": abs(float(corr)) if pd.notna(corr) else np.nan,
                "interaction_strength": float(corr) if pd.notna(corr) else np.nan,
                "n": len(temp),
            }
        )

    result = (
        pd.DataFrame(rows)
        .sort_values("correlation_abs", ascending=False)
        .head(top_k)
    )

    result.to_csv(out_dir / "03_pairwise_interactions.csv", index=False)
    return result


# ============================================================
# MODELOS DE REGRESSÃO
# ============================================================

def make_preprocessor(
    numeric_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    require_sklearn()
    """
    Monta o pré-processamento usado pelo Lasso/Ridge/OLS.

    Numéricos:
        imputação pela mediana + padronização.

    Categóricos:
        imputação + OneHotEncoder.

    A padronização é importante para comparar coeficientes de
    variáveis numéricas em escalas diferentes.
    """
    transformers = []

    if numeric_features:
        numeric_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        transformers.append(
            ("numeric", numeric_pipe, numeric_features)
        )

    if categorical_features:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )

        transformers.append(
            ("categorical", categorical_pipe, categorical_features)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def regression_models(
    df: pd.DataFrame,
    factors: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
    response: str,
    out_dir: Path,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Treina OLS, LassoCV e RidgeCV.

    ATENÇÃO:
    Os modelos são usados como modelos de associação/predição da
    superfície experimental. Eles não substituem uma análise causal.

    Também usamos validação cruzada para obter uma estimativa
    mais honesta do desempenho preditivo.
    """
    require_sklearn()
    X = df[numeric_features + categorical_features]
    y = df[response].to_numpy()

    n_splits = min(5, len(df))
    cv = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    preprocessor = make_preprocessor(
        numeric_features,
        categorical_features,
    )

    models = {
        "OLS": LinearRegression(),
        "LassoCV": LassoCV(
            alphas=np.logspace(-5, 1, 100),
            cv=cv,
            max_iter=200000,
            random_state=random_state,
        ),
        "RidgeCV": RidgeCV(
            alphas=np.logspace(-5, 5, 100),
            cv=cv,
        ),
    }

    fit_rows = []
    importance_rows = []

    for name, estimator in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )

        pipeline.fit(X, y)

        pred = pipeline.predict(X)

        fit_rows.append(
            {
                "model": name,
                "r2_train": r2_score(y, pred),
                "rmse_train": np.sqrt(mean_squared_error(y, pred)),
                "alpha": getattr(estimator, "alpha_", np.nan),
            }
        )

        # Coeficientes após a transformação das variáveis.
        feature_names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        coef = pipeline.named_steps["model"].coef_

        for feature_name, value in zip(feature_names, coef):
            importance_rows.append(
                {
                    "model": name,
                    "feature": feature_name,
                    "coefficient": float(value),
                    "abs_coefficient": float(abs(value)),
                }
            )

    fit_df = pd.DataFrame(fit_rows)
    importance_df = (
        pd.DataFrame(importance_rows)
        .sort_values(
            ["model", "abs_coefficient"],
            ascending=[True, False],
        )
    )

    fit_df.to_csv(out_dir / "04_regression_fit.csv", index=False)
    importance_df.to_csv(out_dir / "05_regression_coefficients.csv", index=False)

    return fit_df, importance_df


# ============================================================
# RESPONSE SURFACE
# ============================================================

def make_response_surface_preprocessor(
    continuous_features: List[str],
    categorical_features: List[str],
) -> ColumnTransformer:
    """Build the second-order response-surface transformation."""
    require_sklearn()
    transformers = []

    if continuous_features:
        continuous_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
            ]
        )
        transformers.append(("continuous", continuous_pipe, continuous_features))

    if categorical_features:
        categorical_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "onehot",
                    OneHotEncoder(
                        drop="first",
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipe, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def _response_surface_term_type(feature_name: str) -> str:
    """Classify terms so the report contains only supported nonlinear terms."""
    if feature_name.startswith("categorical__seed_"):
        return "seed_block"
    if feature_name.startswith("categorical__"):
        return "categorical"

    continuous_name = feature_name.removeprefix("continuous__")
    if "^2" in continuous_name:
        return "quadratic"
    if " " in continuous_name:
        return "interaction"
    return "linear"


def response_surface_analysis(
    df: pd.DataFrame,
    response: str,
    continuous_features: List[str],
    categorical_features: List[str],
    block_columns: List[str],
    out_dir: Path,
    random_state: int = 42,
    significance_level: float = 0.05,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare linear and quadratic response surfaces on run-level results.

    Continuous factors receive linear, quadratic, and pairwise-interaction terms.
    Categorical architecture factors and seed blocks are encoded separately. Cross
    validation leaves complete configurations out when ``configuration_id`` exists.
    """
    require_sklearn()
    if not continuous_features:
        raise ValueError("At least one continuous response-surface factor is required.")

    categorical_with_blocks = list(dict.fromkeys(categorical_features + block_columns))
    features = [*continuous_features, *categorical_with_blocks]
    missing = [column for column in features if column not in df.columns]
    if missing:
        raise ValueError(f"Response-surface columns are missing: {missing}")

    X = df[features].copy()
    y = pd.to_numeric(df[response], errors="coerce").to_numpy()

    if "configuration_id" in df.columns and df["configuration_id"].nunique() >= 2:
        groups = df["configuration_id"].astype(str).to_numpy()
        cv = GroupKFold(n_splits=min(5, len(np.unique(groups))))
        cv_groups = groups
        cv_name = "GroupKFold_by_configuration"
    else:
        cv = KFold(n_splits=min(5, len(df)), shuffle=True, random_state=random_state)
        cv_groups = None
        cv_name = "KFold"

    linear_preprocessor = make_preprocessor(
        continuous_features,
        categorical_with_blocks,
    )
    quadratic_preprocessor = make_response_surface_preprocessor(
        continuous_features,
        categorical_with_blocks,
    )
    models = {
        "linear_main_effects": Pipeline(
            steps=[("preprocessor", linear_preprocessor), ("model", LinearRegression())]
        ),
        "quadratic_response_surface": Pipeline(
            steps=[("preprocessor", quadratic_preprocessor), ("model", LinearRegression())]
        ),
    }

    fit_rows = []
    for name, model in models.items():
        model.fit(X, y)
        train_predictions = model.predict(X)
        cv_predictions = cross_val_predict(
            model,
            X,
            y,
            cv=cv,
            groups=cv_groups,
        )
        fit_rows.append(
            {
                "model": name,
                "r2_train": r2_score(y, train_predictions),
                "rmse_train": np.sqrt(mean_squared_error(y, train_predictions)),
                "r2_cv": r2_score(y, cv_predictions),
                "rmse_cv": np.sqrt(mean_squared_error(y, cv_predictions)),
                "cv_strategy": cv_name,
                "n_observations": len(df),
            }
        )

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(out_dir / "11_response_surface_fit.csv", index=False)

    coefficients = pd.DataFrame(
        columns=["feature", "term_type", "coefficient", "p_value", "supported"]
    )
    if STATSMODELS_AVAILABLE:
        transformed = quadratic_preprocessor.fit_transform(X)
        feature_names = quadratic_preprocessor.get_feature_names_out()
        ols_result = sm.OLS(y, sm.add_constant(transformed, has_constant="add")).fit()
        coefficients = pd.DataFrame(
            {
                "feature": feature_names,
                "term_type": [_response_surface_term_type(name) for name in feature_names],
                "coefficient": ols_result.params[1:],
                "p_value": ols_result.pvalues[1:],
            }
        )
        coefficients["supported"] = coefficients["p_value"] < significance_level
    else:
        print("[AVISO] statsmodels nao instalado. P-valores da superficie foram ignorados.")

    coefficients.to_csv(out_dir / "12_response_surface_coefficients.csv", index=False)
    supported = coefficients.loc[
        coefficients["term_type"].isin(["quadratic", "interaction"])
        & coefficients["supported"].fillna(False)
    ].sort_values("p_value")
    supported.to_csv(out_dir / "13_response_surface_supported_terms.csv", index=False)
    return fit_df, coefficients, supported


# ============================================================
# IMPORTÂNCIA POR PERMUTAÇÃO
# ============================================================

def permutation_analysis(
    df: pd.DataFrame,
    numeric_features: List[str],
    categorical_features: List[str],
    response: str,
    out_dir: Path,
    random_state: int = 42,
    n_estimators: int = 500,
) -> pd.DataFrame:
    """
    Usa Random Forest + permutation importance.

    A importância por permutação pergunta:

        "Se eu embaralhar os valores de uma variável, quanto
         o desempenho preditivo do modelo piora?"

    É uma medida diferente do coeficiente de uma regressão e pode
    capturar relações não lineares.

    Cuidado:
    variáveis muito correlacionadas podem "dividir" importância.
    Portanto, a interpretação deve considerar o conjunto das evidências.
    """
    require_sklearn()
    features = numeric_features + categorical_features

    X = df[features].copy()
    y = df[response].to_numpy()

    preprocessor = make_preprocessor(
        numeric_features,
        categorical_features,
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=n_estimators,
                    random_state=random_state,
                    n_jobs=-1,
                    min_samples_leaf=2,
                ),
            ),
        ]
    )

    model.fit(X, y)

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=20,
        random_state=random_state,
        scoring="r2",
        n_jobs=-1,
    )

    importance_df = pd.DataFrame(
        {
            "factor": features,
            "permutation_importance_mean": result.importances_mean,
            "permutation_importance_std": result.importances_std,
        }
    ).sort_values(
        "permutation_importance_mean",
        ascending=False,
    )

    importance_df.to_csv(
        out_dir / "06_permutation_importance.csv",
        index=False,
    )

    return importance_df


# ============================================================
# ANOVA
# ============================================================

def anova_analysis(
    df: pd.DataFrame,
    factors: List[str],
    response: str,
    out_dir: Path,
) -> pd.DataFrame:
    """
    Executa ANOVA de uma variável por vez quando statsmodels está
    disponível.

    Para fatores numéricos com muitos níveis, tratamos os níveis
    como categorias para responder:

        "As médias observadas diferem entre os níveis?"

    Isso é uma análise exploratória. Não deve ser usada sem verificar
    as suposições do teste e o desenho experimental.

    Para uma ANOVA fatorial formal com muitas interações, recomenda-se
    construir um desenho experimental adequado antes dos treinamentos.
    """
    if not STATSMODELS_AVAILABLE:
        print(
            "[AVISO] statsmodels não instalado. ANOVA foi ignorada.\n"
            "Instale com: pip install statsmodels"
        )
        return pd.DataFrame()

    rows = []

    for factor in factors:
        temp = df[[factor, response]].dropna().copy()
        temp["_factor_category"] = temp[factor].astype(str)

        # O C() força tratamento categórico.
        formula = f"Q('{response}') ~ C(_factor_category)"

        try:
            model = smf.ols(formula, data=temp).fit()
            table = model.summary2().tables[1]

            # Para o fator como um todo, usamos a ANOVA de um fator.
            import statsmodels.api as sm
            anova_table = sm.stats.anova_lm(model, typ=2)

            p_value = float(anova_table.iloc[0]["PR(>F)"])
            sum_sq = float(anova_table.iloc[0]["sum_sq"])

            rows.append(
                {
                    "factor": factor,
                    "p_value": p_value,
                    "sum_sq": sum_sq,
                    "df": float(anova_table.iloc[0]["df"]),
                    "significant_p_lt_0_05": p_value < 0.05,
                }
            )

        except Exception as exc:
            print(f"[AVISO] Não foi possível calcular ANOVA para {factor}: {exc}")

    result = pd.DataFrame(rows).sort_values("p_value")
    result.to_csv(out_dir / "07_anova_by_factor.csv", index=False)
    return result


# ============================================================
# IMPORTÂNCIA CONSOLIDADA
# ============================================================

def consolidated_ranking(
    regression_importance: pd.DataFrame,
    permutation_df: pd.DataFrame,
    anova_df: pd.DataFrame,
    factors: List[str],
    out_dir: Path,
) -> pd.DataFrame:
    """
    Junta evidências diferentes em um ranking exploratório.

    NÃO é um "teste estatístico único".

    A ideia é evitar depender de apenas:
        - OLS;
        - Lasso;
        - Ridge;
        - Random Forest;
        - ANOVA.

    O ranking deve ser interpretado como uma ferramenta de priorização.
    """
    rows = []

    # Importância média dos coeficientes padronizados por fator.
    if not regression_importance.empty:
        reg = regression_importance.copy()
        reg["factor"] = (
            reg["feature"]
            .str.replace(r"^(numeric|categorical)__", "", regex=True)
            .str.replace(r"^(numeric|categorical)__", "", regex=True)
        )

        # Para OneHotEncoder, o nome começa com o fator original.
        for factor in factors:
            mask = reg["feature"].str.contains(
                rf"(?:__)?{factor}",
                regex=True,
            )

            values = reg.loc[mask, "abs_coefficient"]

            if len(values):
                rows.append(
                    {
                        "factor": factor,
                        "regression_importance": float(values.sum()),
                    }
                )

    result = pd.DataFrame({"factor": factors})

    if rows:
        reg_df = pd.DataFrame(rows).drop_duplicates("factor")
        result = result.merge(reg_df, on="factor", how="left")
    else:
        result["regression_importance"] = np.nan

    if not permutation_df.empty:
        permutation_df = permutation_df.copy()
        permutation_df["factor"] = permutation_df["factor"].str.replace(
            r"_log10$",
            "",
            regex=True,
        )
        result = result.merge(
            permutation_df[
                ["factor", "permutation_importance_mean"]
            ],
            on="factor",
            how="left",
        )
    else:
        result["permutation_importance_mean"] = np.nan

    if not anova_df.empty:
        result = result.merge(
            anova_df[["factor", "p_value"]],
            on="factor",
            how="left",
        )
    else:
        result["p_value"] = np.nan

    # Ranking de cada evidência.
    for col in [
        "regression_importance",
        "permutation_importance_mean",
    ]:
        if result[col].notna().any():
            result[f"{col}_rank01"] = rank01(
                result[col].fillna(result[col].min()),
                higher_is_better=True,
            )
        else:
            result[f"{col}_rank01"] = np.nan

    if result["p_value"].notna().any():
        # Menor p-value = maior evidência contra H0.
        p = result["p_value"].clip(lower=1e-300)
        result["anova_rank01"] = rank01(
            -np.log10(p),
            higher_is_better=True,
        )
    else:
        result["anova_rank01"] = np.nan

    rank_columns = [
        "regression_importance_rank01",
        "permutation_importance_mean_rank01",
        "anova_rank01",
    ]

    # Média apenas das evidências disponíveis.
    result["evidence_score"] = result[rank_columns].mean(
        axis=1,
        skipna=True,
    )

    result = result.sort_values(
        "evidence_score",
        ascending=False,
    )

    result.to_csv(
        out_dir / "08_consolidated_importance.csv",
        index=False,
    )

    return result


# ============================================================
# RECOMENDAÇÕES PARA REFINAMENTO
# ============================================================

def refinement_report(
    df: pd.DataFrame,
    factors: List[str],
    response: str,
    consolidated: pd.DataFrame,
    out_dir: Path,
    top_factors: int = 5,
    response_direction: str = "maximize",
) -> Dict:
    """
    Produz uma recomendação baseada nos melhores experimentos observados.

    A recomendação não inventa valores novos automaticamente.
    Ela mostra:
        1. quais fatores merecem mais atenção;
        2. quais níveis apareceram nos melhores experimentos;
        3. qual foi a melhor configuração observada.

    Depois disso, o pesquisador pode criar uma segunda rodada de
    experimentos ao redor dessas regiões.
    """
    top = consolidated.head(top_factors)["factor"].tolist()

    ascending = response_sort_ascending(response_direction)
    best = df.sort_values(response, ascending=ascending).iloc[0]

    best_config = {
        factor: best[factor]
        for factor in factors
    }

    top_levels = {}

    # Considera os 20% melhores experimentos.
    n_top = max(5, int(np.ceil(len(df) * 0.20)))
    elite = df.sort_values(response, ascending=ascending).head(n_top)

    for factor in top:
        distribution = (
            elite[factor]
            .value_counts(normalize=True)
            .head(10)
        )

        top_levels[factor] = {
            str(k): float(v)
            for k, v in distribution.items()
        }

    report = {
        "top_factors_for_refinement": top,
        "best_observed_configuration": best_config,
        "best_observed_response": float(best[response]),
        "response_direction": response_direction,
        "elite_fraction": 0.20,
        "elite_levels": top_levels,
        "warning": (
            "Essas recomendações são baseadas nos experimentos "
            "observados e devem orientar uma nova rodada experimental; "
            "não são garantia de desempenho futuro."
        ),
    }

    with open(
        out_dir / "09_refinement_recommendation.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    return report


# ============================================================
# RESUMO HUMANO
# ============================================================

def write_summary(
    df: pd.DataFrame,
    response: str,
    factors: List[str],
    consolidated: pd.DataFrame,
    refinement: Dict,
    out_dir: Path,
    response_direction: str = "maximize",
) -> None:
    """
    Cria um TXT fácil de ler para consulta rápida.
    """
    lines = []

    lines.append("ANÁLISE ESTATÍSTICA DE HIPERPARÂMETROS - DEEP LEARNING")
    lines.append("=" * 70)
    lines.append("")
    lines.append(f"Número de experimentos analisados: {len(df)}")
    lines.append(f"Variável resposta: {response}")
    lines.append(f"Fatores: {', '.join(factors)}")
    lines.append(f"Direcao da resposta: {response_direction}")
    lines.append("")

    lines.append("TOP FATORES PARA REFINAMENTO")
    lines.append("-" * 70)

    for i, factor in enumerate(
        refinement["top_factors_for_refinement"],
        start=1,
    ):
        score = consolidated.loc[
            consolidated["factor"] == factor,
            "evidence_score",
        ]

        score_text = (
            f"{float(score.iloc[0]):.4f}"
            if len(score)
            else "NA"
        )

        lines.append(
            f"{i}. {factor} | evidence_score={score_text}"
        )

    lines.append("")
    lines.append("MELHOR CONFIGURAÇÃO OBSERVADA")
    lines.append("-" * 70)

    for factor, value in refinement[
        "best_observed_configuration"
    ].items():
        lines.append(f"{factor}: {value}")

    lines.append(
        f"{response}: "
        f"{refinement['best_observed_response']:.6f}"
    )

    lines.append("")
    lines.append("INTERPRETAÇÃO")
    lines.append("-" * 70)
    lines.append(
        "O ranking combina diferentes evidências estatísticas e "
        "preditivas para priorizar hiperparâmetros."
    )
    lines.append(
        "Ele não representa causalidade nem substitui uma análise "
        "formal do desenho experimental."
    )
    lines.append(
        "A próxima rodada deve concentrar experimentos nos fatores "
        "mais relevantes e, principalmente, nas interações relevantes."
    )

    with open(
        out_dir / "10_analysis_summary.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write("\n".join(lines))


# ============================================================
# ARGUMENTOS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Análise estatística de hiperparâmetros para "
            "experimentos de Deep Learning."
        )
    )

    parser.add_argument(
        "--input",
        required=True,
        help="CSV contendo os resultados dos treinamentos.",
    )

    parser.add_argument(
        "--output-dir",
        default="avaliacao/analysis",
        help="Diretório para salvar os resultados.",
    )

    parser.add_argument(
        "--response",
        default="validation_f1",
        help="Coluna da métrica usada como resposta.",
    )

    parser.add_argument(
        "--response-direction",
        choices=["minimize", "maximize"],
        default="maximize",
        help="Use minimize para erros e losses; maximize para F1, acuracia e afins.",
    )

    parser.add_argument(
        "--factors",
        nargs="+",
        required=True,
        help="Hiperparâmetros numéricos/discretos a analisar.",
    )

    parser.add_argument(
        "--categorical",
        nargs="*",
        default=[],
        help="Hiperparâmetros categóricos, ex.: optimizer scheduler.",
    )

    parser.add_argument(
        "--log-factors",
        nargs="*",
        default=[],
        help=(
            "Fatores positivos que devem receber transformação "
            "log10, ex.: learning_rate weight_decay."
        ),
    )

    parser.add_argument(
        "--response-surface-factors",
        nargs="*",
        default=[],
        help=(
            "Fatores contínuos para a superfície de resposta quadrática. "
            "Use os nomes originais, mesmo para fatores em --log-factors."
        ),
    )

    parser.add_argument(
        "--response-surface-categorical",
        nargs="*",
        default=[],
        help="Fatores categóricos adicionais da superfície de resposta.",
    )

    parser.add_argument(
        "--block-columns",
        nargs="*",
        default=[],
        help="Colunas categóricas de bloqueio, como seed; ficam fora do ranking.",
    )

    parser.add_argument(
        "--top-k-interactions",
        type=int,
        default=15,
        help="Número de interações de segunda ordem a salvar.",
    )

    parser.add_argument(
        "--top-factors",
        type=int,
        default=5,
        help="Quantidade de fatores prioritários para refinamento.",
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=500,
        help="Quantidade de arvores usada no Random Forest.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed usada nos modelos estatísticos.",
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    out_dir = ensure_dir(args.output_dir)

    print("=" * 70)
    print("ANÁLISE DE HIPERPARÂMETROS PARA DEEP LEARNING")
    print("=" * 70)

    step_count = 10 if args.response_surface_factors else 9
    print(f"\n[1/{step_count}] Lendo e validando os experimentos...")
    df = load_and_validate(
        args.input,
        args.factors,
        args.categorical,
        args.response,
        args.block_columns,
    )

    print(f"Experimentos válidos: {len(df)}")

    print(f"\n[2/{step_count}] Preparando os hiperparâmetros...")
    prepared_df, numeric_features, categorical_features = prepare_features(
        df,
        args.factors,
        args.categorical,
        args.log_factors,
    )

    print(f"Fatores numéricos: {numeric_features}")
    print(f"Fatores categóricos: {categorical_features}")

    print(f"\n[3/{step_count}] Estatística descritiva...")
    descriptive_analysis(
        prepared_df,
        args.factors,
        args.response,
        out_dir,
    )

    print(f"\n[4/{step_count}] Melhores configurações observadas...")
    best_observed_configurations(
        prepared_df,
        args.factors,
        args.response,
        out_dir,
        response_direction=args.response_direction,
    )

    print(f"\n[5/{step_count}] Procurando interações de segunda ordem...")
    interactions = build_pairwise_interactions(
        prepared_df,
        args.factors,
        args.response,
        out_dir,
        args.top_k_interactions,
    )

    print(
        f"Interações candidatas encontradas: {len(interactions)}"
    )

    print(f"\n[6/{step_count}] OLS + LassoCV + RidgeCV...")
    fit_df, regression_df = regression_models(
        prepared_df,
        args.factors,
        numeric_features,
        categorical_features,
        args.response,
        out_dir,
        args.seed,
    )

    print(fit_df.to_string(index=False))

    print(f"\n[7/{step_count}] Random Forest + permutation importance...")
    permutation_df = permutation_analysis(
        prepared_df,
        numeric_features,
        categorical_features,
        args.response,
        out_dir,
        args.seed,
        args.n_estimators,
    )

    print(permutation_df.head(10).to_string(index=False))

    print(f"\n[8/{step_count}] ANOVA exploratória...")
    anova_df = anova_analysis(
        prepared_df,
        args.factors,
        args.response,
        out_dir,
    )

    if not anova_df.empty:
        print(anova_df.to_string(index=False))

    print(f"\n[9/{step_count}] Consolidando evidências e gerando refinamento...")
    consolidated = consolidated_ranking(
        regression_df,
        permutation_df,
        anova_df,
        args.factors,
        out_dir,
    )

    refinement = refinement_report(
        prepared_df,
        args.factors,
        args.response,
        consolidated,
        out_dir,
        args.top_factors,
        args.response_direction,
    )

    write_summary(
        prepared_df,
        args.response,
        args.factors,
        consolidated,
        refinement,
        out_dir,
        args.response_direction,
    )

    if args.response_surface_factors:
        invalid_continuous = [
            factor
            for factor in args.response_surface_factors
            if factor in args.response_surface_categorical
        ]
        if invalid_continuous:
            raise ValueError(
                "Response-surface factors cannot also be categorical: "
                f"{invalid_continuous}"
            )
        prepared_surface_factors = [
            f"{factor}_log10" if factor in args.log_factors else factor
            for factor in args.response_surface_factors
        ]
        print(f"\n[10/{step_count}] Comparando superfície linear e quadrática...")
        surface_fit, _, supported_terms = response_surface_analysis(
            prepared_df,
            args.response,
            prepared_surface_factors,
            args.response_surface_categorical,
            args.block_columns,
            out_dir,
            args.seed,
        )
        print(surface_fit.to_string(index=False))
        print(f"Termos não lineares sustentados: {len(supported_terms)}")

    print("\n" + "=" * 70)
    print("ANÁLISE FINALIZADA")
    print("=" * 70)
    print(f"Resultados salvos em: {out_dir.resolve()}")

    print("\nPrincipais fatores:")
    print(
        consolidated[
            ["factor", "evidence_score"]
        ].head(args.top_factors).to_string(index=False)
    )

    print("\nMelhor configuração observada:")
    for factor, value in refinement[
        "best_observed_configuration"
    ].items():
        print(f"  {factor}: {value}")

    print(
        f"  {args.response}: "
        f"{refinement['best_observed_response']:.6f}"
    )


if __name__ == "__main__":
    main()
