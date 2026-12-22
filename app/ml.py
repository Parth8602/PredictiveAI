"""Reproducible training on the supplied synthetic AI4I dataset."""
from pathlib import Path
import json
import math
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, roc_auc_score, precision_score,
    recall_score, f1_score, confusion_matrix, precision_recall_curve, accuracy_score)
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'ai4i2020.csv'
MODEL = ROOT / 'models' / 'bundle.joblib'
FIELDS = ['Type','Air temperature [K]','Process temperature [K]','Rotational speed [rpm]','Torque [Nm]','Tool wear [min]']
NUMERIC = FIELDS[1:]
ENGINEERED = ['Temperature difference','Power','Torque per wear']
def features(frame):
    x = frame[FIELDS].copy()
    x['Temperature difference'] = x[NUMERIC[1]] - x[NUMERIC[0]]
    x['Power'] = x[NUMERIC[3]] * x[NUMERIC[2]] * 2 * np.pi / 60
    x['Torque per wear'] = x[NUMERIC[3]] / (x[NUMERIC[4]] + 1)
    return x

def preprocessor():
    return ColumnTransformer([('numeric', StandardScaler(), NUMERIC + ENGINEERED),
        ('type', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['Type'])],
        sparse_threshold=0)

def scores(y, prob, threshold):
    pred = prob >= threshold
    return dict(accuracy=float(accuracy_score(y,pred)), precision=float(precision_score(y,pred,zero_division=0)),
        recall=float(recall_score(y,pred,zero_division=0)), f1=float(f1_score(y,pred,zero_division=0)),
        roc_auc=float(roc_auc_score(y,prob)), pr_auc=float(average_precision_score(y,prob)),
        confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist())

def train():
    df = pd.read_csv(DATA)
    x, y = df[FIELDS], df['Machine failure']
    xtrain, xtemp, ytrain, ytemp = train_test_split(x,y,test_size=.30,stratify=y,random_state=42)
    xval, xtest, yval, ytest = train_test_split(xtemp,ytemp,test_size=.5,stratify=ytemp,random_state=42)
    candidates = {
        'Logistic Regression': LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=180,max_depth=13,class_weight='balanced',random_state=42,n_jobs=2),
        'Histogram Gradient Boosting': HistGradientBoostingClassifier(max_iter=180,learning_rate=.08,random_state=42)
    }
    try:
        from xgboost import XGBClassifier
        candidates['XGBoost'] = XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.08,
            scale_pos_weight=float((ytrain==0).sum()/(ytrain==1).sum()),eval_metric='logloss',random_state=42,n_jobs=2)
    except ImportError:
        pass
    rows=[]; fitted={}
    for name, estimator in candidates.items():
        pipeline = Pipeline([('preprocess',preprocessor()),('model',estimator)])
        extra={'model__sample_weight':compute_sample_weight('balanced',ytrain)} if name=='Histogram Gradient Boosting' else {}
        pipeline.fit(features(xtrain),ytrain,**extra)
        p = pipeline.predict_proba(features(xval))[:,1]
        precision, recall, thresholds = precision_recall_curve(yval,p)
        f = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
        threshold=float(thresholds[np.argmax(f)])
        metrics=scores(yval,p,threshold)
        rows.append(dict(model=name,threshold=threshold,**metrics))
        fitted[name]=(pipeline,threshold)
    best=max(rows,key=lambda r:r['f1'])
    model,threshold=fitted[best['model']]
    test=scores(ytest,model.predict_proba(features(xtest))[:,1],threshold)
    baseline={key:float(xtrain[key].median()) for key in NUMERIC}
    baseline['Type']=str(xtrain['Type'].mode()[0])
    metrics=dict(selected_model=best['model'],threshold=threshold,validation=rows,test=test,
        dataset_records=len(df), positive_records=int(y.sum()), split={'train':len(xtrain),'validation':len(xval),'test':len(xtest)},
        note='Synthetic AI4I data; scores are model scores, not calibrated real-world failure probabilities.')
    bundle=dict(model=model,threshold=threshold,baseline=baseline,metrics=metrics)
    MODEL.parent.mkdir(exist_ok=True)
    joblib.dump(bundle,MODEL,compress=3)
    (MODEL.parent/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))
    return bundle

def load():
    return joblib.load(MODEL) if MODEL.exists() else train()

def infer(bundle, record):
    row=pd.DataFrame([record])
    return float(bundle['model'].predict_proba(features(row))[:,1][0])

def explain(bundle, record):
    # Exact single-baseline Shapley values for six input features.
    # Evaluate all 2^6 coalitions in one vectorized model call.
    n=len(FIELDS)
    rows=[{field:(record[field] if mask & (1<<j) else bundle['baseline'][field])
        for j,field in enumerate(FIELDS)} for mask in range(1<<n)]
    probs=bundle['model'].predict_proba(features(pd.DataFrame(rows)))[:,1]
    contributions=[]
    for j,field in enumerate(FIELDS):
        value=0.0
        for mask in range(1<<n):
            if mask & (1<<j): continue
            size=mask.bit_count()
            weight=math.factorial(size)*math.factorial(n-size-1)/math.factorial(n)
            value+=weight*(probs[mask|(1<<j)]-probs[mask])
        contributions.append({'feature':field,'contribution':round(float(value),5)})
    return sorted(contributions,key=lambda i:abs(i['contribution']),reverse=True), float(probs[0])

if __name__=='__main__':
    train()
