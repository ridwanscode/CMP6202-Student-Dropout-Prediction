# %% [markdown]
# Student dropout and academic success: worked classification experiment
# Development and verification attribution is documented in README.md.
# This is an educational example, not an automated student decision system.
# %%
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score, classification_report, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
from sklearn.base import clone

ROOT=Path.cwd()
OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SEED=42
LABELS=['Dropout','Enrolled','Graduate']
FEATURES=['approval_band','grade_band','fees_current','scholarship','debtor']
# %% [markdown]
# 1. Data origin and scope
# Realinho et al. (2021), UCI dataset 697, CC BY 4.0, doi:10.24432/C5MC89.
# The included 4424-row table reconstructs only five selected attributes and target
# from grouped counts obtained from a public CSV mirror. Original row order is not retained.
# Repeated feature patterns represent separate students and are not removed as duplicates.
# %%
groups=pd.read_csv(ROOT/'grouped_student_data.csv')
df=groups.loc[groups.index.repeat(groups['count'])].drop(columns='count').reset_index(drop=True)
assert len(df)==4424 and df.Target.value_counts().to_dict()=={'Graduate':2209,'Dropout':1421,'Enrolled':794}
assert not df.isna().any().any()
assert set(df.approval_band).issubset(range(5)) and set(df.grade_band).issubset(range(4))
assert all(set(df[col]).issubset({0,1}) for col in FEATURES[2:])
print('Model data:', df.shape, 'Unique feature patterns:', len(df[FEATURES].drop_duplicates()))
print(df.Target.value_counts())
# %% [markdown]
# Optional source verification. Set VERIFY_SOURCE=True when internet is available.
# Use official UCI data and check every grouped count, not just totals.
# %%
VERIFY_SOURCE=False
if VERIFY_SOURCE:
    source='https://archive.ics.uci.edu/static/public/697/data.csv'
    raw=pd.read_csv(source,sep=None,engine='python')
    raw.columns=raw.columns.str.strip()
    en=raw['Curricular units 1st sem (enrolled)']; ap=raw['Curricular units 1st sem (approved)']; g=raw['Curricular units 1st sem (grade)']
    ratio=ap/en.replace(0,np.nan)
    derived=pd.DataFrame({'approval_band':np.select([en.eq(0),ap.eq(0),ratio.lt(.5),ratio.lt(1)],[0,1,2,3],default=4),
                          'grade_band':np.select([g.eq(0),g.lt(10),g.lt(13)],[0,1,2],default=3),
                          'fees_current':raw['Tuition fees up to date'],'scholarship':raw['Scholarship holder'],
                          'debtor':raw['Debtor'],'Target':raw['Target']})
    check=derived.groupby(FEATURES+['Target']).size().rename('count').reset_index()
    pd.testing.assert_frame_equal(check,groups,check_dtype=False)
    raw.to_csv(ROOT/'uci_original_data.csv',index=False)
    print('Official source group counts match exactly.')
# %% [markdown]
# 2. Split before exploratory analysis: 80/20 stratified, fixed seed.
# Research questions: class imbalance; relationship of first-semester bands to outcomes;
# comparative macro-F1 of algorithms; contribution of semester data vs financial flags.
# %%
train,test=train_test_split(df,test_size=.2,random_state=SEED,stratify=df.Target)
X_train,y_train=train[FEATURES],train.Target
X_test,y_test=test[FEATURES],test.Target
print('Train/test:',len(train),len(test))
print(pd.concat([y_train.value_counts().rename('train'),y_test.value_counts().rename('test')],axis=1))
# %%
def save(name):
    plt.tight_layout(); plt.savefig(OUT/name,dpi=160,bbox_inches='tight'); plt.close()
y_train.value_counts().reindex(LABELS).plot.bar(color='#377d9b',rot=0)
plt.title('Outcome counts in training data'); plt.ylabel('Students'); save('01_class_balance.png')
bands=['No units','None passed','Below 50%','50–<100%','All passed']
ct=pd.crosstab(train.approval_band,train.Target,normalize='index').reindex(index=range(5),columns=LABELS)
ct.to_csv(OUT/'approval_outcome_proportions.csv')
ct.set_axis(bands).plot.bar(stacked=True,rot=20,color=['#b4574c','#d8a23a','#387e99'])
plt.ylabel('Proportion within approval band'); plt.title('Outcome by first-semester approval band'); plt.legend(loc='upper left',bbox_to_anchor=(1,1)); save('02_approval_outcomes.png')
ct2=pd.crosstab(train.fees_current,train.Target,normalize='index').reindex(columns=LABELS)
ct2.to_csv(OUT/'fees_outcome_proportions.csv')
ct2.set_axis(['Not current','Current']).plot.bar(stacked=True,rot=0,color=['#b4574c','#d8a23a','#387e99'])
plt.ylabel('Proportion within fee status'); plt.title('Outcome by tuition fee status'); save('03_fees_outcomes.png')
# %% [markdown]
# 3. Preprocessing and model selection. One-hot encode the five category variables
# inside each CV fold. Compare majority baseline and three supervised classifiers.
# Choose by 5-fold stratified CV macro-F1, not by test scores.
# %%
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
def pipeline(model,cols):
    return Pipeline([('encoding',ColumnTransformer([('categorical',OneHotEncoder(handle_unknown='ignore'),cols)],remainder='drop')),('model',model)])
specs={
 'Majority baseline':(DummyClassifier(strategy='most_frequent'),{}),
 'Logistic regression':(LogisticRegression(max_iter=1000,random_state=SEED),{'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}),
 'Decision tree':(DecisionTreeClassifier(random_state=SEED),{'model__max_depth':[3,6,None],'model__min_samples_leaf':[5,20],'model__class_weight':[None,'balanced']}),
 'Random forest':(RandomForestClassifier(n_estimators=120,random_state=SEED,n_jobs=1),{'model__max_depth':[5,None],'model__min_samples_leaf':[2,10],'model__class_weight':[None,'balanced']})}

def fit_models(cols, names):
    fitted={}; summary=[]
    for name in names:
        model,params=specs[name]
        search=GridSearchCV(pipeline(clone(model),cols),params,cv=cv,scoring='f1_macro',n_jobs=1,refit=True)
        search.fit(train[cols],y_train)
        fitted[name]=search.best_estimator_
        summary.append({'model':name,'cv_macro_f1':search.best_score_,'cv_sd':search.cv_results_['std_test_score'][search.best_index_],'best_params':str(search.best_params_)})
    return fitted,pd.DataFrame(summary).sort_values('cv_macro_f1',ascending=False)
models,validation=fit_models(FEATURES,list(specs))
validation.to_csv(OUT/'validation_results.csv',index=False)
best=validation.iloc[0].model
print(validation.to_string(index=False))
print('Selected using CV only:',best)
# %% [markdown]
# 4. Evaluate all fitted models on seen and unseen data. Do not tune against test scores.
# %%
def evaluate(y,pred):
    return {'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),'balanced_accuracy':balanced_accuracy_score(y,pred),'dropout_recall':recall_score(y,pred,labels=['Dropout'],average='macro',zero_division=0)}
rows=[]
for name,model in models.items():
    for split,X,y in [('train',X_train,y_train),('test',X_test,y_test)]:
        rows.append({'model':name,'split':split,**evaluate(y,model.predict(X))})
metrics=pd.DataFrame(rows); metrics.to_csv(OUT/'model_metrics.csv',index=False)
print(metrics.round(4).to_string(index=False))
model=models[best]; pred=model.predict(X_test)
report=pd.DataFrame(classification_report(y_test,pred,labels=LABELS,output_dict=True,zero_division=0)).T
report.to_csv(OUT/'selected_classification_report.csv')
print(report.round(4))
ConfusionMatrixDisplay.from_predictions(y_test,pred,labels=LABELS,cmap='Blues',colorbar=False)
plt.title('Selected model: held-out confusion matrix'); save('04_confusion_matrix.png')
metrics[metrics.split.eq('test')].set_index('model')[['macro_f1','accuracy']].plot.bar(rot=18,color=['#387e99','#d8a23a'])
plt.ylim(0,1); plt.ylabel('Score'); plt.title('Held-out model comparison'); save('05_model_comparison.png')
# %% [markdown]
# 5. Improvement experiment: compare a financial-flags-only model against the same
# algorithm with first-semester data. This is a feature ablation, not proof of causality.
# Fee status is not guaranteed to have been recorded at enrolment; do not label as intake-only.
# %%
financial=FEATURES[2:]
small,small_cv=fit_models(financial,[best])
small_pred=small[best].predict(test[financial])
ablation=pd.DataFrame([{'feature_set':'Financial flags only','cv_macro_f1':small_cv.iloc[0].cv_macro_f1,**evaluate(y_test,small_pred)},{'feature_set':'Financial + semester bands','cv_macro_f1':validation.iloc[0].cv_macro_f1,**evaluate(y_test,pred)}])
ablation.to_csv(OUT/'feature_ablation.csv',index=False)
print(ablation.round(4).to_string(index=False))
imp=permutation_importance(model,X_test,y_test,scoring='f1_macro',n_repeats=10,random_state=SEED)
importance=pd.DataFrame({'feature':FEATURES,'mean_macro_f1_decrease':imp.importances_mean,'sd':imp.importances_std}).sort_values('mean_macro_f1_decrease')
importance.to_csv(OUT/'permutation_importance.csv',index=False)
plt.barh(importance.feature,importance.mean_macro_f1_decrease,xerr=importance.sd,color='#387e99'); plt.axvline(0,color='black',lw=.8)
plt.xlabel('Mean macro-F1 decrease');plt.title('Held-out permutation importance');save('06_feature_importance.png')
print('Saved figures and tables to',OUT)
# %% [markdown]
# 6. Reflection prompts: explain macro-F1, leakage, errors for enrolled vs dropout,
# limitations of grouped reconstruction, and changes you personally implemented.
# Use independent verification and genuine personal learning evidence in the report.
