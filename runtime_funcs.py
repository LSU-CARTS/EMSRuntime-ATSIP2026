import pandas as pd
import numpy as np
from itertools import product
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.miscmodels.ordinal_model import OrderedModel
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.colors as colors


def foi_func(df,foi,vals_to_remove):
    """
    Get unique values of the field of interest in the dataframe.
    :param df: matched ems dataframe with crash and person data.
    :param foi: field of interest
    :param vals_to_remove: values to remove from the unique values of the field of interest
    :return: df with null values of foi removed and a ndarray of foi unique values.
    """

    df = df[df[foi].notna()]
    foi_values = df[foi].unique()

    # Remove values
    for i in range(0, len(vals_to_remove)):
        index = np.where(foi_values == vals_to_remove[i])
        if len(index[0]) > 0:
            foi_values = np.delete(foi_values, index[0][0])

    return df, foi_values


def basic_stats(df,col):
    print("="*100)
    print(col.upper())
    print('min: ',df[col].min())
    print('max: ', df[col].max())
    print('sd: ', df[col].std())
    print('var: ', df[col].var())
    print('mean: ', df[col].mean())


def glm_effects_table(result, alpha=0.05, exponentiate=True):
    """
    Tidy coefficient table for a fitted statsmodels GLM.
    For log-link models, exponentiate=True gives multiplicative effects (rate ratios).
    """
    params = result.params
    bse = result.bse
    pvals = result.pvalues
    zvals = params / bse

    ci = result.conf_int(alpha=alpha)
    ci.columns = ["ci_low", "ci_high"]

    out = pd.DataFrame({
        "term": params.index,
        "coef": params.values,
        "se": bse.values,
        "z": zvals.values,
        "p": pvals.values,
        "ci_low": ci["ci_low"].values,
        "ci_high": ci["ci_high"].values,
    })

    if exponentiate:
        out["effect"] = np.exp(out["coef"])
        out["effect_ci_low"] = np.exp(out["ci_low"])
        out["effect_ci_high"] = np.exp(out["ci_high"])
    else:
        out["effect"] = out["coef"]
        out["effect_ci_low"] = out["ci_low"]
        out["effect_ci_high"] = out["ci_high"]

    # Nice-to-have: percent change for log-link models
    if exponentiate:
        out["pct_change"] = (out["effect"] - 1.0) * 100.0

    return out.sort_values("p").reset_index(drop=True)


def prediction_grid_from_levels(df, cat_cols, n_levels_cap=100):
    """
    Create all combinations of factor levels for the columns in cat_cols.
    """
    levels = []
    for c in cat_cols:
        uniq = list(pd.Series(df[c].dropna().unique()))
        if len(uniq) > n_levels_cap:
            raise ValueError(f"{c} has {len(uniq)} levels; cap={n_levels_cap}.")
        levels.append(uniq)

    grid = pd.DataFrame(list(product(*levels)), columns=cat_cols)
    return grid


def predicted_means_table(result, new_df, alpha=0.05):
    """
    Predicted mean and CI for each row in new_df.
    Works for GLM results; returns mean on the response scale.
    """
    pred = result.get_prediction(new_df)
    sf = pred.summary_frame(alpha=alpha)

    out = new_df.copy()
    out["pred_mean"] = sf["mean"].values
    out["pred_ci_low"] = sf["mean_ci_lower"].values
    out["pred_ci_high"] = sf["mean_ci_upper"].values
    out["pred_se"] = sf.get("mean_se", pd.Series([np.nan]*len(out))).values
    return out


def time_models(df, td_col, preds: dict, vals_to_remove=None):
    """
    Do a GLM using a gamma distribution and log-link function.
    The coefficients are useful for determining how variables affect EMS runtimes.
    :param df: dataframe of EMS and crash data.
    :param td_col: list of time delta columns.
    :param preds: Dictionary of predictors and their desired reference values.
    :param vals_to_remove: list of values to remove from predictors.
    :return: Model output.
    """

    # remove values from predictor fields
    if vals_to_remove is None:
        vals_to_remove = ['']

    for p in preds:
        data = df[~df[p].isin(vals_to_remove)]

    var =  " + ".join(f"C({k}, Treatment(reference = '{v}'))" for k, v in preds.items())
    model = smf.glm(f"{td_col} ~ {var}",
                    data=data,
                    family=sm.families.Gamma(link=sm.families.links.Log()))

    result = model.fit()

    effects = glm_effects_table(result)
    grid = prediction_grid_from_levels(df, preds.keys())
    pm = predicted_means_table(result, grid)
    pm.sort_values(list(preds.keys()))

    print("Baseline:", ", ".join(f"{k} = {v}" for k, v in preds.items()))
    print("\n Effects")
    print(effects.to_string())
    print("\n Predicted means")
    print(pm.to_string())

    return result, pm


def sev_models(df, td_col, exog_vars: dict, group_sev: bool=False):

    if group_sev:
        inj_col = "inj_or_no"
    else:
        inj_col = "severity_ord"

    # set inj status order
    inj_reorder = [
        '(O) No Apparent Injury',
        '(C) Possible Injury',
        '(B) Suspected Minor Injury',
        '(A) Suspected Serious Injury',
        '(K) Fatal Injury',
    ]

    df["severity_ord"] = pd.Categorical(
        df["InjuryStatus"],
        categories=inj_reorder,
        ordered=True
    )

    inj_level_map = {
        '(O) No Apparent Injury':'no_inj',
        '(C) Possible Injury':'no_inj',
        '(B) Suspected Minor Injury':'inj',
        '(A) Suspected Serious Injury':'inj',
        '(K) Fatal Injury':'inj'
    }

    df["inj_or_no"] = pd.Categorical(
        df["InjuryStatus"].map(inj_level_map),
        categories=['no_inj','inj'],
        ordered=True
    )

    # Drop records where current td col is null
    df = df.dropna(subset=td_col)

    # Get dummy vars for each exogenous predictor. They're all categorical.
    # If we somehow end up with a numerical predictor (besides runtime), this will have to change.
    for k in exog_vars.keys():
        dummy_df = pd.get_dummies(df[k],dtype=int)
        df = df.join(dummy_df)

    exog_df = df[[td_col, *list(exog_vars.values())]]

    model = OrderedModel(
        df[inj_col],
        exog_df,
        distr="logit"
    )

    result = model.fit(method="bfgs")
    print(result.summary())

    return result, model.endog, exog_df


def format_ordered_model_results(res, td_col, conf_level=0.95, drop_thresholds=True):
    """
    Parse statsmodels OrderedModel results and return a formatted table
    with odds ratios.

    Parameters
    ----------
    res : statsmodels.miscmodels.ordinal_model.OrderedResults
        Fitted results object.
    td_col : str
        current time delta column.
    conf_level : float
        Confidence level for intervals.
    drop_thresholds : bool
        If True, removes cutpoint/threshold parameters.

    Returns
    -------
    DataFrame
        Formatted table with coefficients, odds ratios, and CI.
    """

    params = res.params
    bse = res.bse
    pvals = res.pvalues
    conf = res.conf_int(alpha=1-conf_level)

    df = pd.DataFrame({
        "coef": params,
        "std_err": bse,
        "p_value": pvals,
        "ci_lower": conf[0],
        "ci_upper": conf[1]
    })

    # Remove threshold parameters if desired
    if drop_thresholds:
        df = df[~df.index.str.contains("/")]

    df = df.reset_index(names='vars')

    # Compute odds ratios
    df["odds_ratio"] = np.exp(df["coef"])
    df["or_ci_lower"] = np.exp(df["ci_lower"])
    df["or_ci_upper"] = np.exp(df["ci_upper"])

    df["pct_change_odds"] = df['odds_ratio'] - 1

    # Reorder columns
    df = df[[
        "vars",
        "pct_change_odds",
        "coef",
        "std_err",
        "p_value",
        "ci_lower",
        "ci_upper",
        "odds_ratio",
        "or_ci_lower",
        "or_ci_upper"
    ]]

    return df


def ordered_marginal_effects_table(
    res,
    exog,
    variables=None,
    binary_vars=None,
    h=1e-5,
    transform=True
):
    """
    Build a long table of average marginal effects / discrete changes
    for all requested variables.
    """
    if variables is None:
        variables = list(exog.columns)

    binary_vars = set(binary_vars or [])

    results = []

    # get outcome names
    p = np.asarray(res.predict(exog, transform=transform, which="prob"))
    if hasattr(res.model, "labels"):
        outcome_names = list(res.model.labels)
    else:
        outcome_names = [f"category_{i}" for i in range(p.shape[1])]

    for var in variables:
        x0 = exog.copy()
        x1 = exog.copy()

        if var in binary_vars:
            x0[var] = 0
            x1[var] = 1
            effect = np.asarray(res.predict(x1, transform=transform, which="prob")) \
                   - np.asarray(res.predict(x0, transform=transform, which="prob"))
            effect_name = "discrete_change"
        else:
            x1[var] = x1[var] + h
            effect = (
                np.asarray(res.predict(x1, transform=transform, which="prob")) -
                np.asarray(res.predict(x0, transform=transform, which="prob"))
            ) / h
            effect_name = "avg_marginal_effect"

        avg_effect = effect.mean(axis=0)

        for outcome, val in zip(outcome_names, avg_effect):
            results.append({
                "variable": var,
                "outcome": outcome,
                effect_name: val
            })

    return pd.DataFrame(results)


def result_write(result, td_col, sev_models = False, time_models = False):
    if sev_models:
        with open(f"runtime_model_outputs/sev_models/{td_col}_ungrouped_sev_sv_nm_rural.txt", "w") as f:
            f.write(f"Model predicting injury severity using {td_col}\n")
            for r in result:
                f.write(str(r))
                f.write("\n"*3)

    if time_models:
        result[1].to_csv(f"runtime_model_outputs/time_models/{td_col}_time_pred_means.csv", index=False)
        result[1] = result[1].to_string()
        with open(f"runtime_model_outputs/time_models/{td_col}_time_model.txt", "w") as f:
            f.write(f"Model predicting EMS runtimes. Specifically: {td_col}\n")
            for r in result:
                f.write(str(r))
                f.write("\n"*3)
