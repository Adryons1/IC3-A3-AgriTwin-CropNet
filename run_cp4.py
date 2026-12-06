#!/usr/bin/env python3
"""IC3 A3 CP4: held-out counties and yield-history feature-group ablations.

Uses the exact CropNet/USDA Iowa pilot from CP2/CP3 (30 counties, 2017-22).
The RF is fitted on other counties and prior target years, not the held-out
county's labeled examples. A county's *prior* yield history is assumed
observable for making its own prediction. No current-season weather or
Sentinel-2 observations are used; ablation is by USDA feature group only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from run_cp2 import FEATURES, build_features

ROOT = Path(__file__).resolve().parent
YEAR_TEST = (2020, 2021, 2022)
SPLIT_SEED = 42
MODEL_SEED = 42
BOOTSTRAP_SEED = 202604
BOOTSTRAP_REPS = 5000
N_FOLDS = 5

GROUPS = {
    'RF_all_USDA': ['lag1', 'lag2', 'history_mean', 'history_std', 'last3_mean', 'yearly_change'],
    'RF_USDA_fara_lag': ['history_mean', 'history_std', 'last3_mean'],
    'RF_USDA_fara_istoric_agregat': ['lag1', 'lag2', 'yearly_change'],
    'RF_USDA_lag1': ['lag1'],
}
METHODS = ['Media_istorica', 'Persistenta'] + list(GROUPS)


def score(y, p):
    err = np.asarray(p, float) - np.asarray(y, float)
    return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2)))


def validate(df):
    if len(df) != 180 or df.FIPS.nunique() != 30 or set(df.year) != set(range(2017, 2023)):
        raise ValueError('Dataset should have 30 complete counties, 2017-2022 (180 rows).')
    if df[['FIPS', 'year']].duplicated().any():
        raise ValueError('Duplicate county-year rows.')
    if df.groupby('FIPS').year.nunique().ne(6).any() or df.yield_bu_ac.isna().any():
        raise ValueError('Missing county-year observations or yield.')
    if (df.yield_bu_ac <= 0).any():
        raise ValueError('Nonpositive yield.')


def make_county_folds(counties):
    county_list = list(sorted(counties))
    order = np.random.default_rng(SPLIT_SEED).permutation(county_list)
    blocks = np.array_split(order, N_FOLDS)
    return {str(fips): int(k+1) for k, block in enumerate(blocks) for fips in block}


def train_predict(features, foldmap):
    rows = []
    foldstats = []
    for yr in YEAR_TEST:
        for k in range(1, N_FOLDS + 1):
            held = {fips for fips, fold in foldmap.items() if fold == k}
            # Both axes blocked: no test year in train, no held-out county in train.
            train = features[(features.year >= 2019) & (features.year < yr)
                             & ~features.FIPS.isin(held)].copy()
            test = features[(features.year == yr) & features.FIPS.isin(held)].copy()
            if len(test) != 6 or len(train) != (yr - 2019) * 24:
                raise AssertionError(f'Bad split: year {yr}, fold {k}, sizes {len(train)}, {len(test)}')
            if set(train.FIPS) & set(test.FIPS):
                raise AssertionError('County leakage from held-out fold.')
            if train.year.max() >= yr:
                raise AssertionError('Temporal leakage into training.')
            p = test[['year', 'FIPS', 'county_name', 'yield_bu_ac']].copy()
            p['county_fold'] = k
            p['Media_istorica'] = test.history_mean.astype(float).to_numpy()
            p['Persistenta'] = test.lag1.astype(float).to_numpy()
            for method, predictors in GROUPS.items():
                rf = RandomForestRegressor(n_estimators=300, max_depth=5,
                                           min_samples_leaf=3, random_state=MODEL_SEED,
                                           n_jobs=1)
                rf.fit(train[predictors], train.yield_bu_ac)
                p[method] = rf.predict(test[predictors])
            rows.append(p)
            foldstats.append(dict(test_year=yr, fold=k, n_train=len(train), n_test=len(test),
                                  train_counties=24, test_counties=6,
                                  train_target_years=f'2019-{yr-1}'))
    result = pd.concat(rows, ignore_index=True).sort_values(['year','FIPS']).reset_index(drop=True)
    if len(result) != 90 or result[['year','FIPS']].duplicated().any():
        raise AssertionError('Expected exactly 90 unique held-out predictions.')
    for yr in YEAR_TEST:
        if set(result.loc[result.year == yr,'FIPS']) != set(foldmap):
            raise AssertionError(f'County was not predicted exactly once for year {yr}')
    return result, foldstats


def summary_and_intervals(pred, reps=BOOTSTRAP_REPS, seed=BOOTSTRAP_SEED):
    counties = sorted(pred.FIPS.unique())
    # Pivot by county to preserve 3-year dependence when resampling county clusters.
    errs = {}
    for method in METHODS:
        mat = (pred.assign(error=pred[method] - pred.yield_bu_ac)
               .pivot(index='FIPS', columns='year', values='error')
               .loc[counties, list(YEAR_TEST)])
        if mat.isna().any().any():
            raise AssertionError('Incomplete prediction matrix.')
        errs[method] = mat.to_numpy(float)
    inds = np.random.default_rng(seed).integers(0, len(counties), size=(reps,len(counties)))
    results = []
    for yr_label, idx in [(str(y),[i]) for i,y in enumerate(YEAR_TEST)] + [('2020-2022',[0,1,2])]:
        base = errs['Media_istorica'][:,idx]
        baseline_mae = float(np.mean(np.abs(base)))
        base_boot = np.mean(np.abs(base[inds]),axis=(1,2))
        for method in METHODS:
            err = errs[method][:,idx]
            mae = float(np.mean(np.abs(err)))
            rmse = float(np.sqrt(np.mean(err ** 2)))
            boot_mae = np.mean(np.abs(err[inds]), axis=(1,2))
            delta = boot_mae-base_boot
            d_lo,d_hi=np.quantile(delta,[.025,.975])
            lo,hi=np.quantile(boot_mae,[.025,.975])
            results.append({
                'test_years':yr_label,'method':method,
                'features':','.join(GROUPS.get(method, ['history_mean' if method == 'Media_istorica' else 'lag1'])),
                'source_used':'USDA historical yield only',
                'n_counties':len(counties),'n_county_years':err.size,
                'MAE_BU_AC':round(mae,3),'MAE_CI95_low':round(lo,3),'MAE_CI95_high':round(hi,3),
                'RMSE_BU_AC':round(rmse,3),
                'delta_MAE_vs_mean_BU_AC':round(mae-baseline_mae,3),
                'delta_CI95_low':round(float(d_lo),3),
                'delta_CI95_high':round(float(d_hi),3),
                'bootstrap_reps':reps,'bootstrap_seed':seed,
                'split':'rolling temporal + held-out county groups (5 folds)',
            })
    return pd.DataFrame(results)


def sources_table():
    return pd.DataFrame([
        dict(source='USDA annual corn yield', included_in_CP4='YES',
             status='Measured: all RF variants use USDA-derived prior-yield features',
             unit='BU/AC', ablation_status='Feature-group ablation completed'),
        dict(source='WRF-HRRR meteorology', included_in_CP4='NO',
             status='Not downloaded/aligned by county-year and Aug 31 cutoff',
             unit='not applicable', ablation_status='NOT EVALUATED'),
        dict(source='Sentinel-2 observations', included_in_CP4='NO',
             status='Not downloaded/aligned by county-year and Aug 31 cutoff',
             unit='not applicable', ablation_status='NOT EVALUATED'),
    ])


def save_graph(metrics, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df = metrics[metrics.test_years.eq('2022')].copy().set_index('method')
    ids = ['Media_istorica','RF_all_USDA','RF_USDA_fara_lag','RF_USDA_fara_istoric_agregat','RF_USDA_lag1']
    labels = ['Media istorică','RF toate','RF fără lag','RF fără agregări','RF doar lag1']
    y = df.loc[ids,'MAE_BU_AC'].to_numpy(float)
    lo = df.loc[ids,'MAE_CI95_low'].to_numpy(float)
    hi = df.loc[ids,'MAE_CI95_high'].to_numpy(float)
    fig,ax=plt.subplots(figsize=(11.6,5.2))
    cols=['#24445C','#BB8059','#70899A','#9DA8A9','#7F8476']
    bars=ax.barh(labels, y, color=cols, height=.59)
    ax.errorbar(y,np.arange(len(y)),xerr=[y-lo,hi-y],fmt='none',ecolor='#242E35',capsize=3)
    ax.invert_yaxis();ax.set_xlabel('MAE (BU/AC); mai mic = mai bine')
    ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    ax.spines[['top','right','left']].set_visible(False)
    for b,v in zip(bars,y):ax.text(v+1.6,b.get_y()+b.get_height()/2,f'{v:.1f}',va='center',fontsize=10)
    ax.set_xlim(0,max(hi)*1.21)
    fig.tight_layout();fig.savefig(output,dpi=180,bbox_inches='tight');plt.close(fig)


def execute(input_path=ROOT/'data/usda_corn_iowa_pilot30_2017_2022.csv',
            out_dir=ROOT/'outputs', reps=BOOTSTRAP_REPS):
    out_dir.mkdir(exist_ok=True,parents=True)
    source=pd.read_csv(input_path,dtype={'FIPS':str,'state_ansi':str,'county_ansi':str})
    validate(source)
    feats=build_features(source)
    assert FEATURES==GROUPS['RF_all_USDA']
    fmap=make_county_folds(source.FIPS.unique())
    pred, foldstats=train_predict(feats, fmap)
    summary=summary_and_intervals(pred,reps=reps)
    pred.to_csv(out_dir/'predictions_cp4_A3.csv',index=False,float_format='%.6f')
    summary.to_csv(ROOT/'ablation_cp4_A3.csv',index=False)
    sources_table().to_csv(out_dir/'source_availability_cp4_A3.csv',index=False)
    save_graph(summary,out_dir/'ablation_cp4_A3.png')
    info={
        'project':'IC3 A3 AgriTwin CP4','data':'CropNet USDA annual corn yield, 30 Iowa counties, 2017-2022',
        'unit_of_analysis':'county-year','test_years':list(YEAR_TEST),
        'new_case_definition':'Counties unseen by fitted RF; target year later than all training target years',
        'train_test_rule':'5 disjoint random groups of six counties; for each test year train only on other 24 counties with target years 2019 to test year minus 1. Target county past yields used as prediction features but never for fitting its fold model.',
        'county_folds':{k:v for k,v in sorted(fmap.items())},
        'fold_sizes':foldstats,
        'source_scope':'USDA yield only. No WRF-HRRR/Sentinel-2; cannot claim between-source ablation.',
        'feature_group_ablation':GROUPS,
        'rf_params':{'n_estimators':300,'max_depth':5,'min_samples_leaf':3,'random_state':MODEL_SEED,'n_jobs':1},
        'bootstrap':{'sampling_unit':'county with all 3 years kept together','repetitions':reps,
                     'seed':BOOTSTRAP_SEED,'retraining_during_bootstrap':False},
        'limitations':['Five county groups are random, not contiguous geographic blocks.',
                       'Pilot is 30 nonrandomly selected counties.',
                       'Historical county yields required at inference; no in-season data.',
                       'Intervals conditional on trained models and pilot; not a statewide generalization guarantee.'],
    }
    (out_dir/'protocol_cp4_A3.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary[summary.test_years.eq('2022')][['method','MAE_BU_AC','MAE_CI95_low','MAE_CI95_high','delta_MAE_vs_mean_BU_AC','delta_CI95_low','delta_CI95_high']].to_string(index=False))
    print('\nPooled 2020-2022:')
    print(summary[summary.test_years.eq('2020-2022')][['method','MAE_BU_AC','delta_MAE_vs_mean_BU_AC']].to_string(index=False))
    return summary,pred

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',type=Path,default=ROOT/'data/usda_corn_iowa_pilot30_2017_2022.csv')
    ap.add_argument('--output',type=Path,default=ROOT/'outputs')
    ap.add_argument('--bootstrap-reps',type=int,default=BOOTSTRAP_REPS)
    args=ap.parse_args()
    execute(args.input,args.output,args.bootstrap_reps)
