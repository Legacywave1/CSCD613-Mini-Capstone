"""D5 shared fold operations. All transforms are fitted on the current training rows.
Run from the two notebooks. Keep individual data and predictions outside results/.
"""
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
from itertools import product
import hashlib
import json
import os
import platform

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit, MultilabelStratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import BernoulliNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (f1_score, hamming_loss, accuracy_score, jaccard_score,
                             label_ranking_loss, coverage_error)
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
PRIVATE = Path(os.environ.get("D5_PRIVATE", ROOT / ".d5_private")).expanduser().resolve()
if PRIVATE.is_relative_to(ROOT.resolve()) and PRIVATE != (ROOT / ".d5_private").resolve():
    raise ValueError("Use .d5_private or an external location, never a results folder.")
PRIVATE.mkdir(exist_ok=True, parents=True, mode=0o700)
S3, S4 = RESULTS / "stage3", RESULTS / "stage4"
SEED = 42
LABELS = ["diabetes_self", "hypertension_self", "ckd_self", "depression_self",
          "dyslipidemia_self", "obesity_self"]
DISEASES = ["Diabetes", "Hypertension", "Kidney disease", "Depression",
            "High cholesterol", "Obesity"]
NUM = ["age_years", "physical_unhealthy_days_30d"]
CATS = ["sex", "education", "household_income_11", "smoking_status", "alcohol_any_30d",
        "pa_ltpa_any", "health_insurance", "usual_care_place", "cost_barrier_doctor_12m",
        "general_health"]
FIELDS = NUM + CATS
MEANING = dict(zip(FIELDS, [
    "Age at interview, capped at 80", "Days of poor physical health in 30 days",
    "Survey sex category", "Education group", "Household income band",
    "Never, former or current smoker", "Any alcohol in 30 days", "Leisure-time activity",
    "Insurance coverage", "Regular source of health care", "Cost barrier to seeing a doctor",
    "Overall self-rated health"]))
# Every learner receives two predeclared alternatives and identical inner partitions.
GRID = {
    "Logistic": [{"C": c} for c in (0.05, 2.0)],
    "Bernoulli": [{"alpha": a} for a in (0.5, 10.0)],
    "Tree": [{"max_depth": d, "min_samples_leaf": l} for d,l in [(5,100), (10,40)]],
    "Forest": [{"max_depth": d, "min_samples_leaf": l} for d,l in [(9,40), (15,12)]],
    "Boosting": [{"max_leaf_nodes": k, "learning_rate": a} for k,a in [(7,0.12),(15,0.08)]]
}
ALGS = list(GRID)
FEATURE_SETS = ["all", "selected"]
POLICIES = ["original", "undersampled"]
CONFIGS = list(product(ALGS, FEATURE_SETS, POLICIES))
THRESHOLDS = np.arange(1, 100) / 100
METRICS = {"macro_f1":"higher", "micro_f1":"higher", "hamming_loss":"lower",
           "exact_match":"higher", "jaccard":"higher", "ranking_loss":"lower",
           "coverage_error":"lower"}
IDENTITY = ["model", "features", "policy"]
FOLDS = [f"r{r}_f{k}" for r in (1,2) for k in range(1,6)]
CHECKSUM = "86999978cb1f214afbe107dd7bed43fc70c65016b885861ef072359a3f6c3e4b"
POSITION_CHECKS = {
    "sample_in_input": "c0445b959762944055a3fee8712de911905e9cbba43ea30b19b53c965f8834d9",
    "development_in_sample": "f5d452913dd664139ae2c152d100b4fd52fbc5dced19938d664192a361dd71c2",
    "test_in_sample": "2b609a0f3455e9535d993f4bd26e6b08acf8e94ced44fff4e6a09621640fa379",
}

def key(cfg):
    return "_".join(cfg)

def identity(cfg):
    return dict(zip(IDENTITY,cfg))

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str)+"\n",encoding="utf-8")

def fingerprint(arr):
    return hashlib.sha256(np.asarray(arr, dtype="<i8").tobytes()).hexdigest()

def source_file():
    filename = "hcdd_brfss_v0.2.2.parquet"
    if os.getenv("HCDD_FILE"):
        return Path(os.environ["HCDD_FILE"]).expanduser()
    for base in (PRIVATE, ROOT/"data", ROOT, Path("/content"), Path("/kaggle/input")):
        if (base / filename).is_file():
            return base / filename
        if base == Path("/kaggle/input") and base.exists():
            match = next(base.rglob(filename), None)
            if match:
                return match
    import kagglehub
    return Path(kagglehub.dataset_download("vanthieu/harmonized-chronic-disease-data/versions/1",
                                           path=filename))

def prepare():
    """Rebuild the Stage 2 sample from its fixed source and verify ordered split positions."""
    S3.mkdir(exist_ok=True, parents=True)
    path = source_file()
    if hashlib.sha256(path.read_bytes()).hexdigest() != CHECKSUM:
        raise ValueError("Unexpected BRFSS parquet. Use the original HCDD v0.2.2 Kaggle v1 file.")
    meta = ["source","release","record_id"]
    keys = ["release","record_id"]
    assert set(FIELDS).isdisjoint(LABELS + meta) and len(FIELDS)==12 and len(LABELS)==6
    raw = pd.read_parquet(path, columns=meta+FIELDS+LABELS)
    raw = raw.reset_index(drop=True)
    assert len(raw)==872016 and not raw[meta].isna().any().any()
    assert set(raw.source.astype(str).str.upper()) == {"BRFSS"}
    assert set(raw.release.astype(str)) == {"2021","2023"}
    cleaned = raw.drop_duplicates().copy()
    duplicates = len(raw) - len(cleaned)
    conflicts = cleaned.duplicated(keys, keep=False)
    cleaned = cleaned.loc[~conflicts].copy()
    allowed = {"age_years":range(18,81), NUM[1]:range(31),"sex":[1,2],
               "education":range(1,5),"household_income_11":range(1,12),
               "smoking_status":[0,1,2],"general_health":range(1,6)}
    invalid = 0
    for field in FIELDS + LABELS:
        col = pd.to_numeric(cleaned[field], errors="coerce").astype(float)
        ok = col.isin(allowed.get(field,[0,1]))
        invalid += int((cleaned[field].notna() & ~ok).sum())
        cleaned[field] = col.where(ok)
    usable = cleaned.dropna(subset=LABELS)
    assert len(usable) == 673895
    sample = usable.sample(n=150000, random_state=SEED, replace=False)
    X = sample[FIELDS].reset_index(drop=True)
    Y = sample[LABELS].to_numpy(dtype=np.int8)
    assert np.isin(Y,[0,1]).all() and Y.sum(0).tolist()==[22177,64907,7042,30389,62335,51759]
    split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=.20, random_state=SEED)
    dev, test = next(split.split(X,Y))
    positions = dict(sample_in_input=sample.index.to_numpy(), development_in_sample=dev,
                     test_in_sample=test)
    assert not np.intersect1d(dev,test).size and (len(dev),len(test))==(120000,30000)
    for name,arr in positions.items():
        if fingerprint(arr) != POSITION_CHECKS[name]:
            raise ValueError(f"Stage 2 position mismatch for {name}. Stop before training.")
    # Link to an existing Stage 2 run when available. A mismatch must never be ignored.
    candidates = sorted((ROOT/"D5_outputs").glob("analysis_*/split_positions.npz"))
    ref = os.getenv("D5_STAGE2_SPLIT") or (candidates[-1] if candidates else None)
    if ref:
        with np.load(ref,allow_pickle=False) as prev:
            for name,arr in positions.items():
                np.testing.assert_array_equal(prev[name],arr)
    np.savez(PRIVATE/"positions.npz", **positions)
    X.iloc[dev].reset_index(drop=True).to_parquet(PRIVATE/"x_dev.parquet",index=False)
    np.save(PRIVATE/"y_dev.npy",Y[dev])
    # The holdout has no role in fitting. Read it only from a locked Stage 4 selection.
    label_audit = pd.DataFrame({"label":LABELS, "condition":DISEASES,
        "known_input":cleaned[LABELS].count().values,"missing_input":cleaned[LABELS].isna().sum().values,
        "available_prevalence":cleaned[LABELS].mean().values,
        "complete_prevalence":usable[LABELS].mean().values,
        "sample_positives":Y.sum(0),"sample_prevalence":Y.mean(0),"dev_prevalence":Y[dev].mean(0)})
    label_audit.to_csv(S3/"label_audit.csv",index=False)
    summary = dict(source="Thieu HCDD v0.2.2, CDC BRFSS 2021 and 2023, Kaggle v1, CC BY 4.0",
        source_sha256=CHECKSUM, rows=len(raw), duplicates=duplicates, conflicting_rows=int(conflicts.sum()),
        invalid_values=invalid, missing_label_fraction=float(cleaned[LABELS].isna().to_numpy().mean()),
        incomplete_outcomes=len(cleaned)-len(usable), eligible=len(usable), n_sample=len(Y),
        sampling="Simple random sample without replacement, complete labels only", seed=SEED,
        cardinality=float(Y.sum(1).mean()), density=float(Y.mean()), distinct_sets=len(np.unique(Y,axis=0)),
        multiple=int((Y.sum(1)>=2).sum()), no_labels=int((Y.sum(1)==0).sum()),
        hypertension_with_high_cholesterol=int((Y[:,1] & Y[:,4]).sum()),
        missing_predictor_fraction=float(X.isna().to_numpy().mean()), development=len(dev),holdout=len(test),
        labels=LABELS, predictors=MEANING, exclusions="Unknown labels, identifiers, BMI, diagnostic derivatives, medication, survey weights, mental-health symptom days",
        split_check="Matched ordered Stage 2 reconstruction"+(" and supplied split arrays" if ref else ""),
        python=platform.python_version(), versions={p:version(p) for p in
            ("scikit-learn","numpy","pandas","scipy","pyarrow","joblib","iterative-stratification","matplotlib")})
    write_json(S3/"cohort.json",summary)
    return X.iloc[dev].reset_index(drop=True), Y[dev], summary

def partition(y, n, seed):
    cv = MultilabelStratifiedKFold(n_splits=n, shuffle=True, random_state=seed)
    result = list(cv.split(np.zeros(len(y)),y))
    assert np.array_equal(np.sort(np.concatenate([v for _,v in result])),np.arange(len(y)))
    for tr,va in result:
        assert not np.intersect1d(tr,va).size and len(tr)+len(va)==len(y)
        assert all(((y[a].mean(0)>0)&(y[a].mean(0)<1)).all() for a in (tr,va))
    return result

def make_splits(y):
    rows, arrays = [], {}
    for r in (1,2):
        for k,(tr,va) in enumerate(partition(y,5,SEED+r),1):
            tag = f"r{r}_f{k}"
            for part,idx in [("train",tr),("validation",va)]:
                arrays[f"{tag}_{part}"] = idx
                rows.append({"fold":tag,"outer_seed":SEED+r,"part":part,"n":len(idx),
                             **dict(zip(LABELS,y[idx].mean(0)))})
    np.savez(PRIVATE/"outer_splits.npz", **arrays)
    pd.DataFrame(rows).to_csv(S3/"outer_label_frequencies.csv",index=False)
    return [(tag,arrays[tag+"_train"],arrays[tag+"_validation"]) for tag in FOLDS]

def make_encoder():
    # Stage 2 column blocks. No partial fit, no pooled rankings.
    transformers=[]
    for field in FIELDS:
        if field in NUM:
            steps=[("impute",SimpleImputer(strategy="median"))]
            if field==NUM[1]:
                steps.append(("log",FunctionTransformer(np.log1p,feature_names_out="one-to-one")))
            steps.append(("scale",StandardScaler()))
        else:
            steps=[("impute",SimpleImputer(strategy="constant",fill_value=-1)),
                   ("onehot",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]
        transformers.append((field,Pipeline(steps),[field]))
    return ColumnTransformer(transformers,remainder="drop")

def rank_features(z,y,encoder,seed):
    # Use discrete levels for integer measurements. Sum forest importance over one-hot levels.
    blocks=encoder.output_indices_
    encoded=[]
    for f in FIELDS:
        block=z[:,blocks[f]]
        encoded.append(np.unique(block[:,0],return_inverse=True)[1].ravel() if f in NUM else block.argmax(1))
    discrete=np.column_stack(encoded)
    results=[]
    for j,label in enumerate(LABELS):
        mi=mutual_info_classif(discrete,y[:,j],discrete_features=True,random_state=seed+j)
        rf=RandomForestClassifier(n_estimators=64,max_depth=10,min_samples_leaf=20,
            max_features="sqrt",n_jobs=1,random_state=seed+j).fit(z,y[:,j])
        mdi=rf.feature_importances_
        imp=[mdi[blocks[f]].sum() for f in FIELDS]
        ranks=pd.DataFrame(dict(feature=FIELDS,label=label,mi=mi,forest=imp))
        ranks["mi_rank"]=ranks.mi.rank(ascending=False)
        ranks["forest_rank"]=ranks.forest.rank(ascending=False)
        ranks["combined_rank"]=(ranks.mi_rank+ranks.forest_rank)/2
        results.append(ranks)
    scores=pd.concat(results,ignore_index=True)
    mean=scores.groupby("feature",as_index=False).combined_rank.mean().sort_values(["combined_rank","feature"])
    chosen=mean.feature.head(8).tolist()
    scores["selected"]=scores.feature.isin(chosen)
    scores["meaning"]=scores.feature.map(MEANING)
    return chosen,scores

def features_fit(x,y,seed,select=True):
    # One hot groups are independent. Slicing the chosen blocks is equivalent to
    # refitting the same per-column encoder on just those questions.
    t=perf_counter()
    enc=make_encoder()
    z=enc.fit_transform(x)
    assert np.isfinite(z).all()
    med=np.median(z[:,:2],axis=0)
    prep_time=perf_counter()-t
    t=perf_counter()
    chosen,ranks=rank_features(z,y,enc,seed) if select else (FIELDS,None)
    selection_time=perf_counter()-t if select else 0.
    return dict(enc=enc,median=med,chosen=chosen,ranks=ranks,prep_s=prep_time,
                select_s=selection_time),z

def view(state,z,feature_set,algorithm):
    fields=state["chosen"] if feature_set=="selected" else FIELDS
    if algorithm=="Bernoulli":
        # Learned strictly on training data. Strict > also handles a zero median day count.
        z=z.copy()
        z[:,:2]=(z[:,:2]>state["median"]).astype(float)
    if feature_set=="selected":
        z=np.concatenate([z[:,state["enc"].output_indices_[f]] for f in fields],axis=1)
    return np.ascontiguousarray(z, dtype=np.float64)

def estimator(algorithm,params,seed):
    common=dict(random_state=seed)
    if algorithm=="Logistic":
        return LogisticRegression(solver="lbfgs", max_iter=350,tol=1e-5,**common,**params)
    if algorithm=="Bernoulli":
        return BernoulliNB(binarize=None,**params)
    if algorithm=="Tree":
        return DecisionTreeClassifier(**common,**params)
    if algorithm=="Forest":
        return RandomForestClassifier(n_estimators=32,max_samples=.6,n_jobs=1,
                                      max_features="sqrt",**common,**params)
    if algorithm=="Boosting":
        return HistGradientBoostingClassifier(max_iter=45,min_samples_leaf=40,
                        early_stopping=False,**common,**params)
    raise ValueError(algorithm)

def row_rule(target,policy,seed):
    counts=np.bincount(target,minlength=2)
    if policy=="original" or counts.max()<4*counts.min():
        return np.arange(len(target))
    small=np.flatnonzero(target==counts.argmin())
    large=np.flatnonzero(target==counts.argmax())
    rng=np.random.default_rng(seed)
    return rng.permutation(np.r_[small,rng.choice(large,2*len(small),replace=False)])

def fit_binary_relevance(z,y,algorithm,params,policy,seed):
    models=[]
    for j,label in enumerate(LABELS):
        target=y[:,j]
        idx=row_rule(target,policy,seed+j)
        model=estimator(algorithm,params,seed+j)
        model.fit(z[idx],target[idx])
        assert model.classes_.tolist()==[0,1]
        # Correct the change in class prior from random undersampling on training only.
        a=target.mean()
        b=target[idx].mean()
        prior_factor=(a/(1-a))/(b/(1-b))
        models.append((model,prior_factor))
    return models

def probabilities(models,z):
    columns=[]
    for model,weight in models:
        p=model.predict_proba(z)[:,1]
        columns.append(weight*p/((1-p)+weight*p))
    out=np.column_stack(columns)
    assert out.shape==(len(z),6) and np.isfinite(out).all() and (out>=0).all() and (out<=1).all()
    return out

def best_thresholds(y,p):
    # For every possible threshold, accumulate TP and predicted positives in one pass.
    thresholds,values=[],[]
    for j in range(len(LABELS)):
        levels=np.searchsorted(THRESHOLDS,p[:,j],side="right")
        count=np.bincount(levels,minlength=len(THRESHOLDS)+1)
        actual=np.bincount(levels,weights=y[:,j],minlength=len(THRESHOLDS)+1)
        tp=actual[::-1].cumsum()[::-1][1:]
        predicted=count[::-1].cumsum()[::-1][1:]
        f1=2*tp/(predicted+y[:,j].sum())
        ties=np.flatnonzero(f1==f1.max())
        # Use integer grid indices for exact equidistant ties around 0.50.
        best=ties[np.argmin(abs(ties-49))]
        thresholds.append(THRESHOLDS[best])
        values.append(f1[best])
    return np.array(thresholds),float(np.mean(values))

def metrics(y,p,d):
    return dict(macro_f1=f1_score(y,d,average="macro",zero_division=0),
        micro_f1=f1_score(y,d,average="micro",zero_division=0),hamming_loss=hamming_loss(y,d),
        exact_match=accuracy_score(y,d),jaccard=jaccard_score(y,d,average="samples",zero_division=1),
        ranking_loss=label_ranking_loss(y,p),coverage_error=coverage_error(y,p))

def tune(x,y,configs,seed):
    """Joint grid search with two-fold training-only OOF scores, one grid winner per configuration."""
    inner=partition(y,2,seed)
    grid=[(cfg,i) for cfg in configs for i in range(len(GRID[cfg[0]]))]
    oof={pair:np.full((len(y),6),np.nan) for pair in grid}
    times={cfg:0.0 for cfg in configs}
    ranks=[]
    frequency=[]
    for part,(itr,iva) in enumerate(inner,1):
        inner_seed=seed+100*part
        train_y=y[itr]
        st,z=features_fit(x.iloc[itr],train_y,inner_seed)
        v=st["enc"].transform(x.iloc[iva])
        ranks.append(st["ranks"].assign(part=f"inner{part}",seed=inner_seed))
        for label,idx in (("train",itr),("validation",iva)):
            frequency.append(dict(inner=part,part=label,split_seed=seed,fit_seed=inner_seed,n=len(idx),
                                  **dict(zip(LABELS,y[idx].mean(0)))))
        # For a fixed candidate, cache inner probabilities for binary tasks for which
        # the balanced and untreated policies really use identical training rows.
        cache={}
        for cfg,i in grid:
            model,features,policy=cfg
            t=perf_counter()
            Z,V=view(st,z,features,model),view(st,v,features,model)
            if model=="Bernoulli":
                assert np.isin(Z,[0,1]).all() and np.isin(V,[0,1]).all()
            for j in range(6):
                target=train_y[:,j]
                idx=row_rule(target,policy,inner_seed+j)
                same=(model,features,i,j,len(idx))
                if same not in cache:
                    fitted=estimator(model,GRID[model][i],inner_seed+j).fit(Z[idx],target[idx])
                    p=fitted.predict_proba(V)[:,1]
                    a,b=target.mean(),target[idx].mean()
                    factor=(a/(1-a))/(b/(1-b))
                    cache[same]=factor*p/((1-p)+factor*p)
                oof[cfg,i][iva,j]=cache[same]
            times[cfg]+=perf_counter()-t
        del cache,z,v,Z,V
    rows=[]
    best={}
    for cfg,i in grid:
        scores=oof[cfg,i]
        assert np.isfinite(scores).all()
        cuts,score=best_thresholds(y,scores)
        assert np.isclose(score,f1_score(y,scores>=cuts,average="macro",zero_division=0))
        rows.append(dict(**identity(cfg),candidate=i,inner_macro_f1=score,
                         params=json.dumps(GRID[cfg[0]][i],sort_keys=True),
                         **dict(zip(LABELS,cuts))))
        if cfg not in best or score>best[cfg][0]:
            best[cfg]=(score,i,cuts)
    return best,rows,times,pd.concat(ranks,ignore_index=True),frequency

def evaluate_fold(tag,tr,va,seed):
    """Run one nested split in isolation. Workers never load holdout records."""
    folder=PRIVATE/tag
    folder.mkdir(exist_ok=True)
    marker=folder/"complete.json"
    marker.unlink(missing_ok=True)
    started=perf_counter()
    def progress(message):
        (folder/"progress.txt").write_text(f"{tag}  {perf_counter()-started:.1f}s  {message}\n")
    progress("inner CV")
    X=pd.read_parquet(PRIVATE/"x_dev.parquet")
    Y=np.load(PRIVATE/"y_dev.npy",allow_pickle=False)
    x,y=X.iloc[tr],Y[tr]
    assert set(tr).isdisjoint(va)
    best,grid,times,inner_ranks,inner_frequency=tune(x,y,CONFIGS,seed)
    progress("outer refit")
    st,z=features_fit(x,y,seed)
    t=perf_counter()
    v=st["enc"].transform(X.iloc[va])
    encode_val=perf_counter()-t
    counts=[]
    for j,label in enumerate(LABELS):
        target=y[:,j]
        idx=row_rule(target,"undersampled",seed+j)
        counts.append(dict(label=label,positive_before=int(target.sum()),negative_before=int((target==0).sum()),
                           positive_after=int(target[idx].sum()),negative_after=int((target[idx]==0).sum()),
                           validation_n=len(va),seed=seed+j))
    rows,choices=[],[]
    for cfg in CONFIGS:
        algorithm,features,policy=cfg
        progress(key(cfg))
        score,i,cuts=best[cfg]
        params=GRID[algorithm][i]
        t=perf_counter()
        train=view(st,z,features,algorithm)
        fitted=fit_binary_relevance(train,y,algorithm,params,policy,seed)
        fitting=perf_counter()-t
        t=perf_counter()
        val=view(st,v,features,algorithm)
        p=probabilities(fitted,val)
        d=(p>=cuts).astype("int8")
        prediction=perf_counter()-t+encode_val
        m=metrics(Y[va],p,d)
        keep=st["chosen"] if features=="selected" else FIELDS
        prefix=identity(cfg)
        selection_s=st["select_s"] if features=="selected" else 0.
        rows.append(dict(**prefix,**m,seed=seed,n_train=len(tr),n_validation=len(va),
                    n_features=len(keep),encoded_width=train.shape[1],feature_list="|".join(keep),
                    search_incremental_s=times[cfg],preprocess_s=st["prep_s"],selection_s=selection_s,
                    estimator_fit_s=fitting,fit_s=fitting+st["prep_s"]+selection_s,inference_s=prediction))
        choices.append(dict(**prefix,seed=seed,inner_macro_f1=score,candidate=i,
                            params=json.dumps(params,sort_keys=True),**dict(zip(LABELS,cuts))))
        np.savez(folder/(key(cfg)+".npz"),fold=tag,config=key(cfg),positions=va,labels=LABELS,
                 probabilities=p,decisions=d,thresholds=cuts)
    for filename,data in [("fold_scores",rows),("best_settings",choices),("tuning_trials",grid),
                          ("balancing",counts),("inner_label_frequencies",inner_frequency)]:
        pd.DataFrame(data).assign(fold=tag).to_csv(folder/(filename+".csv"),index=False)
    pd.concat([inner_ranks,st["ranks"].assign(part="outer",seed=seed)]).assign(fold=tag).to_csv(
        folder/"feature_ranks.csv",index=False)
    elapsed=perf_counter()-started
    progress("finished")
    write_json(marker,{"fold":tag,"seed":seed,"elapsed_s":elapsed,"n":len(rows)})
    return tag,elapsed

def process_fold(tag,tr,va,seed):
    """Fail closed and retain a private diagnostic instead of omitting failed rows."""
    import traceback
    try:
        with threadpool_limits(limits=1):
            return evaluate_fold(tag,tr,va,seed)
    except Exception:
        (PRIVATE/f"failure_{tag}.txt").write_text(traceback.format_exc())
        raise

def launch(splits,workers):
    from joblib import Parallel, delayed, parallel_config
    assert len(CONFIGS)==20 and len(set(CONFIGS))==20
    assert [t for t,_,_ in splits]==FOLDS and all(len(c)==2 for c in GRID.values())
    with parallel_config(backend="loky",inner_max_num_threads=1):
        return Parallel(n_jobs=workers,verbose=10,pre_dispatch=workers)(
            delayed(process_fold)(tag,tr,va,SEED+1000*(i+1)) for i,(tag,tr,va) in enumerate(splits))
