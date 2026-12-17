import numpy as np, pandas as pd, xgboost as xgb
X = np.load('data/features/tomita3201/mean.npy')
d = pd.read_csv('data/raw/garcia_si/PRO-35-e70453-s002.csv')
y = d['Experimental Success'].astype(int).to_numpy()
m = xgb.XGBClassifier(tree_method='hist', n_jobs=16, random_state=0,
                      eval_metric='logloss').fit(X, y)
g = m.get_booster().get_score(importance_type='gain')
imp = np.zeros(3201)
for k, v in g.items():
    imp[int(k[1:])] = v
blocks = [('esmfold2_plddt_ca', 0, 1), ('esmc6b_mean', 1, 2561),
          ('mpnn_enc_mean', 2561, 2689), ('mpnn_dec_mean', 2689, 2817),
          ('ef2_conf_single_mean', 2817, 3201)]
ref = {'esmfold2_plddt_ca': '0.0 (0%)', 'esmc6b_mean': '809.0 (77%)',
       'mpnn_enc_mean': '19.4 (1.9%)', 'mpnn_dec_mean': '6.8 (0.65%)',
       'ef2_conf_single_mean': '209.8 (20%)'}
tot = imp.sum()
print('使われた次元 %d / 3201   (冨田さん: 472)' % int((imp > 0).sum()))
print()
print('%-22s %9s %7s   %s' % ('ブロック', 'gain合計', '割合', '冨田さんの報告'))
for nm, a, b in blocks:
    s = imp[a:b].sum()
    print('%-22s %9.1f %6.1f%%   %s' % (nm, s, 100 * s / tot, ref[nm]))
