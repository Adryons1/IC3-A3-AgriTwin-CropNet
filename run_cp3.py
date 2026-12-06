#!/usr/bin/env python3
"""IC3 / A3 / CP3. Rolling-origin validation of an Iowa USDA corn-yield pilot.

The RF specification and historical features are held fixed from CP2.
All test-year features use yields strictly from preceding years. The 95%
percentile intervals use paired resampling of 30 counties, with all held-out
Years for a county kept together in the pooled analysis.

This script does NOT use Sentinel-2 or WRF-HRRR inputs.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from run_cp2 import FEATURES, build_features

YEARS = (2020, 2021, 2022)
MODEL_SEED = 42
BOOTSTRAP_SEED = 202603
BOOT_REPS = 5000
BASELINE = 'Media istorica locala'
PERSISTENCE = 'Persistenta'
MODEL = 'Random Forest'
METHODS = [BASELINE, PERSISTENCE, MODEL]


def validate(df: pd.DataFrame):
    assert df.shape[0] == 180, 'Expected 30 counties x 6 years'
    assert df.FIPS.nunique() == 30
    assert set(df.year) == set(range(2017, 2023))
    assert not df[['FIPS', 'year']].duplicated().any()
    assert df.groupby('FIPS').year.nunique().eq(6).all()
    assert df.yield_bu_ac.notna().all() and df.yield_bu_ac.gt(0).all()


def score(y, pred):
    err = np.asarray(pred, dtype=float) - np.asarray(y, dtype=float)
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def ci(vals):
    return tuple(np.quantile(vals, [0.025, 0.975]).tolist())


def model_frame(df):
    features = build_features(df)
    results = []
    specs = []
    for yr in YEARS:
        train = features[(features.year >= 2019) & (features.year < yr)].copy()
        test = features[features.year == yr].copy()
        assert len(test) == 30 and len(train) == 30 * (yr - 2019)
        assert int(train.year.max()) < int(test.year.min())
        rf = RandomForestRegressor(
            n_estimators=300, max_depth=5, min_samples_leaf=3,
            random_state=MODEL_SEED, n_jobs=1,
        )
        rf.fit(train[FEATURES], train.yield_bu_ac)
        pred = test[['FIPS', 'county_name', 'year', 'yield_bu_ac']].copy()
        pred[BASELINE] = test.history_mean.to_numpy(dtype=float)
        pred[PERSISTENCE] = test.lag1.to_numpy(dtype=float)
        pred[MODEL] = rf.predict(test[FEATURES])
        results.append(pred)
        specs.append({'test_year': yr,
                      'training_target_years': f'2019-{yr-1}',
                      'n_train': len(train), 'n_test': len(test),
                      'model_seed': MODEL_SEED})
    prediction = pd.concat(results, ignore_index=True).sort_values(
        ['year', 'FIPS']).reset_index(drop=True)
    assert len(prediction) == 90
    return prediction, specs


def make_results(pred: pd.DataFrame, reps: int, seed: int):
    counties = sorted(pred.FIPS.unique())
    assert len(counties) == 30
    annual = []
    for yr in YEARS:
        tmp = pred[pred.year == yr].set_index('FIPS').loc[counties]
        assert tmp.index.tolist() == counties
        annual.append(tmp)
    truth = np.column_stack([f.yield_bu_ac.to_numpy(float) for f in annual])
    predicted = {
        method: np.column_stack([f[method].to_numpy(float) for f in annual])
        for method in METHODS
    }
    rng = np.random.default_rng(seed)
    # Every sampled county contributes its entire sequence of years.
    county_indices = rng.integers(0, len(counties), size=(reps, len(counties)))
    metric_rows = []
    delta_rows = []
    year_groups = [(str(yr), [i]) for i, yr in enumerate(YEARS)] + [('2020-2022', list(range(len(YEARS))))]
    for name, year_idx in year_groups:
        subset_y = truth[:, year_idx]
        bootstrap_metrics = {}
        n = subset_y.size
        for method in METHODS:
            subset_pred = predicted[method][:, year_idx]
            err = subset_pred - subset_y
            mae, rmse = score(subset_y, subset_pred)
            boot_err = err[county_indices]
            boot_mae = np.mean(np.abs(boot_err), axis=(1, 2))
            boot_rmse = np.sqrt(np.mean(boot_err ** 2, axis=(1, 2)))
            bootstrap_metrics[method] = boot_mae
            low, high = ci(boot_mae)
            low_rmse, high_rmse = ci(boot_rmse)
            metric_rows.append({
                'test_years': name, 'method': method,
                'n_counties': len(counties), 'n_test_county_years': n,
                'MAE_BU_AC': round(mae, 3),
                'MAE_CI95_low': round(low, 3), 'MAE_CI95_high': round(high, 3),
                'RMSE_BU_AC': round(rmse, 3),
                'RMSE_CI95_low': round(low_rmse, 3), 'RMSE_CI95_high': round(high_rmse, 3),
                'split': 'rolling temporal', 'model_seed': MODEL_SEED,
                'bootstrap_seed': seed, 'bootstrap_reps': reps,
            })
        delta_boot = bootstrap_metrics[MODEL] - bootstrap_metrics[BASELINE]
        rf_mae = score(subset_y, predicted[MODEL][:, year_idx])[0]
        base_mae = score(subset_y, predicted[BASELINE][:, year_idx])[0]
        dl, dh = ci(delta_boot)
        delta_rows.append({
            'test_years': name, 'comparison': 'RF minus historical mean',
            'delta_MAE_BU_AC': round(rf_mae - base_mae, 3),
            'delta_MAE_CI95_low': round(dl, 3),
            'delta_MAE_CI95_high': round(dh, 3),
            'CI_excludes_zero': bool(dl > 0 or dh < 0),
            'n_counties': len(counties), 'bootstrap_reps': reps,
        })
    return pd.DataFrame(metric_rows), pd.DataFrame(delta_rows)


def save_figure(metrics: pd.DataFrame, delta: pd.DataFrame, output_dir: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    years = [str(v) for v in YEARS]
    fig, ax = plt.subplots(figsize=(10.7, 5.3))
    positions = np.arange(len(years))
    col = {BASELINE: '#253F5A', MODEL: '#BD7546'}
    for i, method in enumerate((BASELINE, MODEL)):
        sub = metrics[(metrics.test_years.isin(years)) & (metrics.method == method)]
        sub = sub.set_index('test_years').loc[years]
        means = sub.MAE_BU_AC.to_numpy(float)
        lowers = means - sub.MAE_CI95_low.to_numpy(float)
        uppers = sub.MAE_CI95_high.to_numpy(float) - means
        ax.errorbar(positions + (-0.075 if i == 0 else 0.075), means,
                    yerr=[lowers, uppers], fmt='o', capsize=5, lw=2.2,
                    markersize=8, color=col[method], label=method)
    ax.set_xticks(positions, years)
    ax.set_ylabel('MAE (BU/AC)', fontsize=12)
    ax.set_xlabel('Anul de test (30 comitate/an)', fontsize=11)
    ax.grid(axis='y', alpha=.18)
    ax.set_axisbelow(True)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper left', frameon=False)
    fig.tight_layout()
    fig.savefig(output_dir/'comparison_cp3_A3.png', dpi=200, bbox_inches='tight')
    plt.close(fig)


def execute(input_path: Path, out_dir: Path, root: Path,
            reps=BOOT_REPS, seed=BOOTSTRAP_SEED):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(input_path, dtype={'FIPS': str, 'state_ansi': str, 'county_ansi': str})
    validate(df)
    prediction, specs = model_frame(df)
    metrics, deltas = make_results(prediction, reps, seed)
    metrics.to_csv(root/'results_v1_A3.csv', index=False)
    deltas.to_csv(out_dir/'delta_vs_baseline_A3.csv', index=False)
    prediction.to_csv(out_dir/'predictions_cp3_A3.csv', index=False)
    (out_dir/'protocol_cp3_A3.json').write_text(json.dumps({
        'project':'IC3-A3-CP3', 'dataset':'CropNet / USDA Corn, Iowa, pilot 30 counties, 2017-2022',
        'test_years': list(YEARS), 'folds': specs, 'model':'RandomForestRegressor',
        'features': FEATURES, 'random_forest_parameters':{
            'n_estimators':300,'max_depth':5,'min_samples_leaf':3,'random_state':MODEL_SEED},
        'comparison_baseline':'Historical mean of preceding years for each county',
        'confidence_intervals':'95% percentile paired county-cluster bootstrap; entire county trajectory resampled together for pooled 2020-2022',
        'bootstrap_reps':reps,'bootstrap_seed':seed,
        'training_protocol':'For each test year y, train only on target years 2019..y-1; features computed from targets strictly before example year.',
        'not_used':'Sentinel-2 / WRF-HRRR; no current-season remote sensing or meteorological predictors',
        'limitations':'Pilot of 30 not-randomly sampled counties; bootstrap CIs describe sampling variability within pilot, not a guarantee for all Iowa counties',
    }, indent=2, ensure_ascii=False), encoding='utf-8')
    save_figure(metrics, deltas, out_dir)
    print('\nMAE and 95% percentile CIs (BU/AC)')
    print(metrics[['test_years','method','MAE_BU_AC','MAE_CI95_low','MAE_CI95_high','RMSE_BU_AC']].to_string(index=False))
    print('\nRF - historical mean (negative means RF better):')
    print(deltas[['test_years','delta_MAE_BU_AC','delta_MAE_CI95_low','delta_MAE_CI95_high']].to_string(index=False))
    return metrics, deltas


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=root/'data/usda_corn_iowa_pilot30_2017_2022.csv')
    parser.add_argument('--output', type=Path, default=root/'outputs')
    parser.add_argument('--bootstrap-reps', type=int, default=BOOT_REPS)
    args = parser.parse_args()
    execute(args.input, args.output, root, reps=args.bootstrap_reps)
