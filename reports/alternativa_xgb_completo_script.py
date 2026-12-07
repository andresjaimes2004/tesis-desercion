import warnings; warnings.filterwarnings("ignore")
import json, sys
import numpy as np, pandas as pd
from sklearn.model_selection import RandomizedSearchCV
from src import config, prep, evaluation as ev, robustez as rb
from src.data import load_raw, binarize_target, features_for_moment
OUT=sys.argv[1]
df = prep.add_no_enrollment_flags(binarize_target(load_raw()))
tr, te = prep.load_split(); T, Te = df.loc[tr], df.loc[te]
ytr, yte = T[config.BINARY_TARGET], Te[config.BINARY_TARGET]
pw = float((ytr==0).sum()/(ytr==1).sum())
cols = features_for_moment(df, "semestre_2")  # completo, 38
pipe = ev.base_pipeline(df, cols, "XGBoost", for_search=True)
s = RandomizedSearchCV(pipe, ev.search_space("XGBoost", pw), n_iter=40, scoring="roc_auc", cv=ev.cv(), random_state=config.SEED, n_jobs=-1)
s.fit(T[cols], ytr); i=s.best_index_; sd=s.cv_results_["std_test_score"][i]
params={k.replace("modelo__",""):ev._plain(v) for k,v in s.best_params_.items()}
print("XGB completo s2: AUC CV", s.best_score_, "de", sd, "ee", sd/5**0.5, params, flush=True)
res={"auc_cv":s.best_score_,"auc_de":sd,"params":params}
# evaluación en los tres momentos con la regla corregida: matricula reducido, s1 completo, s2 completo
ns = prep.non_significant()
rows=[]
for m, ex in (("matricula", ns), ("semestre_1", ()), ("semestre_2", ())):
    c = features_for_moment(df, m, ex)
    p = ev.final_pipeline(df, c, "XGBoost", params)
    thr,_,_ = ev.choose_threshold(ytr, ev.oof_probabilities(p, T[c], ytr))
    p.fit(T[c], ytr); pr = p.predict_proba(Te[c])[:,1]
    rows.append({"momento":m,"variables":len(c),**ev.metrics(yte,pr,thr)})
    if m=="semestre_2":
        lr = rb.test_probabilities(df, tr, te, "Regresión logística", {"C": 0.31622776601683794, "class_weight": None})
        res["delong_vs_lr"]=rb.delong_test(yte.to_numpy(), pr, lr)
r=pd.DataFrame(rows); print(r.round(4).to_string()); r.to_csv(f"{OUT}/alternativa_xgb_completo.csv",index=False)
json.dump(res, open(f"{OUT}/alternativa_xgb_completo.json","w"), ensure_ascii=False, indent=1, default=float)
print(res)
