'''
Reviewer analysis shared by the three figure2ef_starfish_polaris_*_final999 notebooks.

Compares, on the same data the paper uses:
    BFT default (misid=0.05)          - the paper's BFT threshold
    BFT Guidestar optimised (misid=X) - BFT threshold with the best F1 against the Guidestar labels
                                        on all training FOVs (guide genes, no blanks)
    BFT precision-matched (misid=X)   - BFT threshold whose precision on the test FOVs equals the
                                        Trained Classifier's (mean per-FOV precision by default)
    Trained Classifier                - the notebook's trained classifier (RF.predict, pred_score > 0.5)

X is the misidentification rate at that threshold over all FOVs, with BFT's own definition
(mean spots per blank barcode / mean spots per barcode, every codebook barcode counted).

Two figures per sample:
    test FOVs : precision / recall / F1 per FOV (guide genes), as in the paper test-set box plots
    all FOVs  : correlation to bulk sequencing / detected RNA per FOV (whole panel), as in the
                paper FPKM-and-counts box plots (show_misid_panel=True adds a per-FOV
                misidentification panel; the values are always saved in the per-FOV table)
Each with a paired t-test (ttest_rel over FOVs) of the Trained Classifier against each BFT threshold.
'''
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import ttest_rel

CLF = 'Trained Classifier'
BFT_DEFAULT = 'BFT default'
BFT_OPT = 'BFT Guidestar optimised'
BFT_MATCH = 'BFT precision-matched'
BOX_ORDER = [CLF, BFT_OPT, BFT_MATCH, BFT_DEFAULT]     # left to right; drop BFT_MATCH for 3 boxes

# same as the figure2ef notebooks: model '#1f77b4' (tab:blue), bft '#ff7f0e' (tab:orange).
# BFT Guidestar optimised is brown (tab:brown); BFT precision-matched is pink (tab:pink), which no
# other method in the pipeline uses (polaris green/brown, merlin red/green, starfish purple, misid crosses black).
METHOD_COLORS = {CLF: '#1f77b4', BFT_DEFAULT: '#ff7f0e', BFT_OPT: '#8c564b', BFT_MATCH: '#e377c2'}
BFT_THRESHOLDS = np.round(np.arange(0.0, 1.0 + 1e-9, 0.001), 3)


# ---------------------------------------------------------------------------------------------
# threshold sweeps
# ---------------------------------------------------------------------------------------------
def sweep(values, y, thresholds, keep='le'):
    '''Precision, recall and F1 at every threshold, pooled over the spots given.
    keep='le': keep value <= threshold (BFT); keep='gt': keep value > threshold (classifier).
    Spots with a missing value are never kept.'''
    v = np.asarray(values, dtype=float)
    y = np.asarray(y).astype(int)
    v = np.where(np.isnan(v), np.inf if keep == 'le' else -np.inf, v)
    pos, neg = np.sort(v[y == 1]), np.sort(v[y == 0])
    t = np.asarray(thresholds, dtype=float)
    if keep == 'le':
        tp = np.searchsorted(pos, t, side='right')
        fp = np.searchsorted(neg, t, side='right')
    else:
        tp = len(pos) - np.searchsorted(pos, t, side='right')
        fp = len(neg) - np.searchsorted(neg, t, side='right')
    fn = len(pos) - tp
    with np.errstate(divide='ignore', invalid='ignore'):
        precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        recall = tp / max(len(pos), 1)
        f1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
    return pd.DataFrame({'threshold': t, 'tp': tp, 'fp': fp, 'fn': fn,
                         'precision': precision, 'recall': recall, 'f1': f1})


def sweep_per_fov(values, y, fovs, thresholds, keep='le'):
    '''Mean over FOVs of the per-FOV precision, recall and F1 at every threshold
    (a FOV with nothing kept counts as precision 0, like the sklearn default used in the paper).'''
    v = np.asarray(values, dtype=float)
    yy = np.asarray(y).astype(int)
    f = np.asarray(fovs)
    per = []
    for fov in pd.unique(f):
        m = f == fov
        per.append(sweep(v[m], yy[m], thresholds, keep)[['precision', 'recall', 'f1']].fillna(0).to_numpy())
    mean = np.stack(per).mean(axis=0)
    return pd.DataFrame({'threshold': np.asarray(thresholds, dtype=float),
                         'precision': mean[:, 0], 'recall': mean[:, 1], 'f1': mean[:, 2]})


def closest_precision(sweep_df, target):
    '''Row of a threshold sweep whose precision is closest to target (ties: higher recall).'''
    valid = sweep_df.dropna(subset=['precision']).copy()
    valid['gap'] = (valid['precision'] - target).abs()
    best = valid[valid['gap'] <= valid['gap'].min() + 1e-12]
    return best.loc[best['recall'].idxmax()]


def counts(y, keep):
    y = np.asarray(y).astype(int)
    keep = np.asarray(keep).astype(bool)
    tp = int(np.sum(keep & (y == 1)))
    fp = int(np.sum(keep & (y == 0)))
    fn = int(np.sum(~keep & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return tp, fp, fn, precision, recall, f1


# ---------------------------------------------------------------------------------------------
# classifier scores and misidentification rate
# ---------------------------------------------------------------------------------------------
def classifier_scores(cm, rf, df, features):
    '''pred_score per spot, FOV by FOV with the paper's NaN fill (FOV maximum bin).
    pred_score > 0.5 is exactly RF.predict as used in the paper.'''
    out = pd.Series(np.nan, index=df.index)
    for fov in df['fov'].unique():
        idx = df.index[df['fov'] == fov]
        X = cm.transform(df.loc[idx, features])
        for col in X.columns:
            X[col] = X[col].fillna(X[col].max())
        out.loc[idx] = rf.predict_proba(X[features])[:, 1]
    return out


def misid_rate_bft(kept_genes, barcodes, blank_barcodes):
    '''BFT's own definition (BFT_decoding/spotClasses.py, misidentification_rate), unrounded:
    mean spots per blank barcode / mean spots per barcode, over every codebook barcode.'''
    c = pd.Series(np.asarray(kept_genes).astype(str)).value_counts().reindex(barcodes, fill_value=0)
    return c[blank_barcodes].mean() / c.mean() if c.mean() > 0 else np.nan


# ---------------------------------------------------------------------------------------------
# statistics and plotting
# ---------------------------------------------------------------------------------------------
def p_to_stars(p):
    if np.isnan(p):
        return 'ns'
    if p < 0.001:
        return '***'
    if p < 0.01:
        return '**'
    if p < 0.05:
        return '*'
    return 'ns'


def paired_tests(long_df, metrics, reference=CLF):
    '''Paired t-test over FOVs of the reference against every other method, for each metric.'''
    rows = []
    for m in metrics:
        wide = long_df.pivot(index='fov', columns='method', values=m)
        for other in wide.columns:
            if other == reference:
                continue
            stat, p = ttest_rel(wide[reference], wide[other], nan_policy='omit')
            rows.append({'metric': m, 'reference': reference, 'other': other,
                         'mean_reference': wide[reference].mean(), 'mean_other': wide[other].mean(),
                         'mean_diff (reference - other)': (wide[reference] - wide[other]).mean(),
                         't_stat': stat, 'p_value': p, 'stars': p_to_stars(p)})
    return pd.DataFrame(rows)


def plot_box(long_df, stats, panels, box_labels, title, order=BOX_ORDER, reference=CLF):
    '''One box per method and panel, one dot per FOV, brackets = reference vs each other method.
    panels: list of (column, panel title, ylim mode) with ylim mode
        'fixed' : 0 to 1, brackets above 1
        'data'  : fitted to the data (paper annotate_axis), bottom free
        'zero'  : fitted to the data (paper annotate_axis), bottom at 0'''
    ref_x = order.index(reference)
    others = sorted([o for o in order if o != reference], key=lambda o: abs(order.index(o) - ref_x))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(order) * len(panels) / 3 + 1.5, 6.5),
                             squeeze=False)
    for ax, (col, ptitle, mode) in zip(axes.ravel(), panels):
        sns.boxplot(data=long_df, x='method', y=col, order=order, color='white', showfliers=False, ax=ax)
        sns.swarmplot(data=long_df, x='method', y=col, order=order,
                      hue='method', hue_order=order, palette=METHOD_COLORS, ax=ax)
        if ax.get_legend() is not None:
            ax.get_legend().remove()

        if mode == 'fixed':
            y, h, step, top_pad = 1.03, 0.015, 0.07, 0.02
        else:
            vals = long_df.loc[long_df['method'].isin(order), col]
            lo, hi = np.nanmin(vals), np.nanmax(vals)
            rng = (hi - lo) or abs(hi) or 1.0
            y, h, step, top_pad = hi + 0.04 * rng, 0.015 * rng, 0.07 * rng, 0.02 * rng

        for other in others:
            hit = stats[(stats['metric'] == col) & (stats['other'] == other)]
            if hit.empty:
                continue
            x1, x2 = sorted([ref_x, order.index(other)])
            ax.plot([x1, x1, x2, x2], [y, y + h, y + h, y], lw=0.8, c='black')
            ax.text((x1 + x2) / 2, y + h, hit['stars'].iloc[0], ha='center', va='bottom', fontsize=11)
            y += step

        if mode == 'fixed':
            ax.set_ylim(0, y + top_pad)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
        elif mode == 'zero':
            ax.set_ylim(min(0, lo), y + top_pad)
        else:
            ax.set_ylim(None, y + top_pad)
        ax.set_title(ptitle, fontsize=13, fontweight='bold', pad=10)
        ax.set_ylabel(ptitle.replace('\n', ' '), fontsize=12)
        ax.set_xlabel('')
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([box_labels[o] for o in order], fontsize=9)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------------------------
# operating points for the precision-recall figure (Supplementary Figure S4)
# ---------------------------------------------------------------------------------------------
def add_reviewer_pr_points(ax, gs_data, gs_genes, train_fovs, test_fovs, cm, rf, features,
                           merfish_data, df_fpkm, bft_default, match_on='per_fov_mean',
                           classifier_cutoff=0.5, markersize=8, draw_classifier=False):
    '''Mark on an S4 precision-recall axis one point per test FOV for: BFT default (black X),
    BFT Guidestar optimised (brown square), BFT precision-matched (pink diamond) and the Trained
    Classifier at its cut-off (blue circle). The notebook's own black 'x' for BFT default is
    replaced by this (it is commented out in PRcurves.ipynb).
    Same thresholds as compare_bft_thresholds. Legend entries carry the misid values.
    Returns thresholds, misid, per-FOV points and mean points (mean points are not drawn).'''
    gs = gs_data.reset_index(drop=True)                 # index labels may repeat after a concat
    test_all = gs[gs['fov'].isin(test_fovs)].copy()
    test_all['pred_score'] = classifier_scores(cm, rf, test_all, features)
    test_gs = test_all[test_all['gene'].isin(gs_genes)]
    train_gs = gs[gs['fov'].isin(train_fovs) & gs['gene'].isin(gs_genes)]
    y = test_gs['Label'].astype(int)
    clf_keep = test_gs['pred_score'] > classifier_cutoff
    groups = list(test_gs.groupby('fov').groups.values())

    # step 1: best F1 on all training FOVs
    train_curve = sweep(train_gs['bfs'], train_gs['Label'], BFT_THRESHOLDS, keep='le')
    t_opt = train_curve.loc[train_curve['f1'].idxmax(), 'threshold']

    # step 2: precision matched to the Trained Classifier on the test FOVs
    if match_on == 'per_fov_mean':
        curve = sweep_per_fov(test_gs['bfs'], y, test_gs['fov'], BFT_THRESHOLDS, keep='le')
        target = np.mean([counts(test_gs.loc[i, 'Label'], clf_keep.loc[i])[3] for i in groups])
    else:
        curve = sweep(test_gs['bfs'], y, BFT_THRESHOLDS, keep='le')
        target = counts(y, clf_keep)[3]
    t_match = closest_precision(curve, target)['threshold']
    thresholds = {BFT_DEFAULT: bft_default, BFT_OPT: t_opt, BFT_MATCH: t_match}

    # misidentification rate at each BFT threshold (BFT definition, all FOVs);
    # first token of the gene column, so a tab-separated FPKM file read with sep=',' still works
    barcodes = df_fpkm['genes'].astype(str).str.split().str[0].tolist()
    blank_barcodes = [b for b in barcodes if 'Blank' in b]
    misid = {k: misid_rate_bft(merfish_data.loc[merfish_data['bfs'] <= t, 'gene'], barcodes, blank_barcodes)
             for k, t in thresholds.items()}

    keeps = {BFT_DEFAULT: test_gs['bfs'] <= bft_default, BFT_OPT: test_gs['bfs'] <= t_opt,
             BFT_MATCH: test_gs['bfs'] <= t_match, CLF: clf_keep}
    labels = {BFT_DEFAULT: 'BFT default (misid=0.05)',
              BFT_OPT: 'BFT Guidestar optimised (misid=%.3f)' % misid[BFT_OPT],
              BFT_MATCH: 'BFT precision-matched (misid=%.3f)' % misid[BFT_MATCH],
              CLF: 'Trained Classifier (cut-off %.1f)' % classifier_cutoff}
    markers = {BFT_DEFAULT: 'X', BFT_OPT: 's', BFT_MATCH: 'D', CLF: 'o'}
    marker_colors = {BFT_DEFAULT: 'black', BFT_OPT: METHOD_COLORS[BFT_OPT],
                     BFT_MATCH: METHOD_COLORS[BFT_MATCH], CLF: METHOD_COLORS[CLF]}

    per_fov, points = {}, {}
    for k in [CLF, BFT_OPT, BFT_MATCH, BFT_DEFAULT]:
        pr = np.array([counts(test_gs.loc[i, 'Label'], keeps[k].loc[i])[3:5] for i in groups])
        per_fov[k] = pr[:, ::-1]                         # (recall, precision) per test FOV
        points[k] = (pr[:, 1].mean(), pr[:, 0].mean())   # mean (recall, precision)
        # one marker per test FOV; same marker in the legend
        if k == CLF and not draw_classifier:   # the blue curve already is the Trained Classifier
            continue
        if k == BFT_DEFAULT:   # thin black cross, as in the original S4
            ax.plot(per_fov[k][:, 0], per_fov[k][:, 1], linestyle='none', marker='x',
                    markersize=markersize, color='black', markeredgewidth=0.12 * markersize,
                    zorder=5, label=labels[k])
            continue
        ax.plot(per_fov[k][:, 0], per_fov[k][:, 1], linestyle='none', marker=markers[k],
                markersize=markersize, markerfacecolor=marker_colors[k], markeredgecolor='black',
                markeredgewidth=0.1 * markersize, zorder=5, label=labels[k])
    return dict(thresholds=thresholds, misid=misid, per_fov=per_fov, points=points)


# ---------------------------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------------------------
def compare_bft_thresholds(gs_data, gs_genes, train_fovs, test_fovs, cm, rf, features,
                           merfish_data, df_fpkm, bft_default, title,
                           fpkm_corr_fn, log_corr_fn, misid_fn,
                           match_on='per_fov_mean', classifier_cutoff=0.5,
                           test_ylim='fixed', order=BOX_ORDER, show_misid_panel=False,
                           output_dir=None, file_tag=''):
    '''Run the reviewer comparison for one sample, using the notebook's own objects:
    gs_data      : GS_genes_data after the training cell (guide genes + blanks, Label, bfs, features)
    cm, rf       : the trained ChiMergeTransformer and RandomForestClassifier
    merfish_data : all decoded MERFISH spots (whole panel) with bfs and the classifier features
    fpkm_corr_fn, log_corr_fn, misid_fn : plot_fpkm_corr, calcLogCorrelation, calc_misid from utilsN
    Returns a dict of tables and figures.'''
    assert match_on in ('per_fov_mean', 'pooled')

    # ---- spots: guide genes; test spots scored per FOV including blanks, as in the paper ----
    test_all = gs_data[gs_data['fov'].isin(test_fovs)].copy()
    test_all['pred_score'] = classifier_scores(cm, rf, test_all, features)
    test_gs = test_all[test_all['gene'].isin(gs_genes)]
    train_gs = gs_data[gs_data['fov'].isin(train_fovs) & gs_data['gene'].isin(gs_genes)]
    y = test_gs['Label'].astype(int)
    clf_keep = test_gs['pred_score'] > classifier_cutoff

    # ---- step 1: BFT Guidestar optimised = best F1 on all training FOVs ----
    train_curve = sweep(train_gs['bfs'], train_gs['Label'], BFT_THRESHOLDS, keep='le')
    t_opt = train_curve.loc[train_curve['f1'].idxmax(), 'threshold']

    # ---- step 2: BFT precision-matched to the Trained Classifier on the test FOVs ----
    if match_on == 'per_fov_mean':
        bft_test_curve = sweep_per_fov(test_gs['bfs'], y, test_gs['fov'], BFT_THRESHOLDS, keep='le')
        target = np.mean([counts(test_gs.loc[idx, 'Label'], clf_keep.loc[idx])[3]
                          for idx in test_gs.groupby('fov').groups.values()])
    else:
        bft_test_curve = sweep(test_gs['bfs'], y, BFT_THRESHOLDS, keep='le')
        target = counts(y, clf_keep)[3]
    t_match = closest_precision(bft_test_curve, target)['threshold']
    thresholds = {BFT_DEFAULT: bft_default, BFT_OPT: t_opt, BFT_MATCH: t_match}

    # ---- misidentification rate at each BFT threshold (BFT definition, all FOVs) ----
    barcodes = df_fpkm['genes'].astype(str).tolist()
    blank_barcodes = [b for b in barcodes if 'Blank' in b]
    misid_bft = {k: misid_rate_bft(merfish_data.loc[merfish_data['bfs'] <= t, 'gene'], barcodes, blank_barcodes)
                 for k, t in thresholds.items()}
    labels = {BFT_DEFAULT: 'BFT default (misid=0.05)',
              BFT_OPT: 'BFT Guidestar optimised (misid=%.3f)' % misid_bft[BFT_OPT],
              BFT_MATCH: 'BFT precision-matched (misid=%.3f)' % misid_bft[BFT_MATCH],
              CLF: 'Trained Classifier'}
    box_labels = {BFT_DEFAULT: 'BFT default\n(misid=0.05)',
                  BFT_OPT: 'BFT Guidestar\noptimised\n(misid=%.3f)' % misid_bft[BFT_OPT],
                  BFT_MATCH: 'BFT precision-\nmatched\n(misid=%.3f)' % misid_bft[BFT_MATCH],
                  CLF: 'Trained\nClassifier'}

    # ---- test FOVs: precision / recall / F1 per FOV (guide genes) ----
    keeps_test = {BFT_DEFAULT: test_gs['bfs'] <= bft_default, BFT_OPT: test_gs['bfs'] <= t_opt,
                  BFT_MATCH: test_gs['bfs'] <= t_match, CLF: clf_keep}
    rows = []
    for k in order:
        for fov, idx in test_gs.groupby('fov').groups.items():
            _, _, _, p, r, f = counts(test_gs.loc[idx, 'Label'], keeps_test[k].loc[idx])
            rows.append({'method': k, 'fov': fov, 'precision': p, 'recall': r, 'f1': f})
    test_long = pd.DataFrame(rows)
    test_stats = paired_tests(test_long, ['precision', 'recall', 'f1'])

    # ---- all FOVs, whole panel: bulk correlation / detected RNA / misidentification per FOV ----
    all_scores = classifier_scores(cm, rf, merfish_data, features)
    keeps_all = {BFT_DEFAULT: merfish_data['bfs'] <= bft_default, BFT_OPT: merfish_data['bfs'] <= t_opt,
                 BFT_MATCH: merfish_data['bfs'] <= t_match, CLF: all_scores > classifier_cutoff}
    rows = []
    for fov in merfish_data['fov'].unique():
        m = (merfish_data['fov'] == fov).to_numpy()
        genes = merfish_data.loc[m, 'gene']
        for k in order:
            callouts = list(genes[keeps_all[k].to_numpy()[m]])
            cnt, _, fpkm = fpkm_corr_fn(df_fpkm, callouts)
            corr, _ = log_corr_fn(np.array(cnt), np.array(fpkm))
            rows.append({'method': k, 'fov': fov, 'fpkm_corr': corr,
                         'detected_rna': int(np.sum(cnt)), 'misid': misid_fn(cnt, callouts)})
    panel_long = pd.DataFrame(rows)
    panel_metrics = ['fpkm_corr', 'detected_rna'] + (['misid'] if show_misid_panel else [])
    panel_stats = paired_tests(panel_long, panel_metrics)

    # ---- summary table (one row per method) ----
    summ = []
    for k in order:
        tp, fp, fn, p, r, f = counts(y, keeps_test[k])
        t_rows = test_long[test_long['method'] == k]
        a_rows = panel_long[panel_long['method'] == k]
        summ.append({'method': k, 'label': labels[k],
                     'rule': ('pred_score > %.2f' % classifier_cutoff) if k == CLF else ('bfs <= %.3f' % thresholds[k]),
                     'misid_bft_all_fovs': misid_bft.get(k, np.nan),
                     'test_per_fov_mean_precision': t_rows['precision'].mean(),
                     'test_per_fov_mean_recall': t_rows['recall'].mean(),
                     'test_per_fov_mean_f1': t_rows['f1'].mean(),
                     'test_pooled_precision': p, 'test_pooled_recall': r, 'test_pooled_f1': f,
                     'test_guide_positive_kept (TP)': tp, 'test_false_kept (FP)': fp,
                     'all_fovs_mean_fpkm_corr': a_rows['fpkm_corr'].mean(),
                     'all_fovs_total_detected_rna': a_rows['detected_rna'].sum(),
                     'all_fovs_mean_misid': a_rows['misid'].mean()})
    summary = pd.DataFrame(summ)

    # ---- figures ----
    fig_test = plot_box(test_long, test_stats,
                        [('precision', 'Precision', test_ylim), ('recall', 'Recall', test_ylim),
                         ('f1', 'F1', test_ylim)],
                        box_labels, title + ': held-out test FOVs (each dot = one FOV)', order)
    panels = [('fpkm_corr', 'Correlation to\nbulk sequencing', 'fixed'),
              ('detected_rna', 'Number of\ndetected RNA', 'zero')]
    if show_misid_panel:
        panels.append(('misid', 'Misidentification\nrate', 'zero'))
    fig_panel = plot_box(panel_long, panel_stats, panels,
                         box_labels, title + ': all FOVs, whole panel (each dot = one FOV)', order)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out = lambda f: os.path.join(output_dir, 'reviewer_bft_' + file_tag + '_' + f)
        summary.to_csv(out('summary.csv'), index=False)
        test_long.to_csv(out('test_per_fov.csv'), index=False)
        test_stats.to_csv(out('test_paired_ttests.csv'), index=False)
        panel_long.to_csv(out('allfovs_per_fov.csv'), index=False)
        panel_stats.to_csv(out('allfovs_paired_ttests.csv'), index=False)
        train_curve.to_csv(out('step1_threshold_sweep_training.csv'), index=False)
        bft_test_curve.to_csv(out('step2_threshold_sweep_test_%s.csv' % match_on), index=False)
        fig_test.savefig(out('test_precision_recall_f1.svg'))
        fig_panel.savefig(out('allfovs_fpkm_counts%s.svg' % ('_misid' if show_misid_panel else '')))

    return dict(summary=summary, thresholds=thresholds, misid_bft=misid_bft, labels=labels,
                test_long=test_long, test_stats=test_stats,
                panel_long=panel_long, panel_stats=panel_stats,
                train_curve=train_curve, bft_test_curve=bft_test_curve,
                fig_test=fig_test, fig_panel=fig_panel)
