from pathlib import Path
import json, platform
import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, confusion_matrix, roc_curve, make_scorer, ConfusionMatrixDisplay)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from preprocessing import load_data, validate_data, build_pipeline

ROOT = Path(__file__).resolve().parent

def main():
    X, Xt, y, yt = load_data()
    validate_data(X, Xt, y, yt)
    out = Path('results/models'); out.mkdir(parents=True, exist_ok=True)
    Path('models').mkdir(exist_ok=True)
    specs = {
        'Logistic Regression': (LogisticRegression(C=1, max_iter=5000, random_state=42), True),
        'SVM (RBF)': (SVC(C=1, gamma='scale', kernel='rbf', probability=True, random_state=42), True),
        'Random Forest': (RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1), False),
        'KNN': (KNeighborsClassifier(n_neighbors=5), True),
        'Decision Tree': (DecisionTreeClassifier(max_depth=5, random_state=42), False),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'accuracy':'accuracy','sensitivity':make_scorer(recall_score,pos_label=1,zero_division=0),
               'specificity':make_scorer(recall_score,pos_label=0,zero_division=0),
               'precision':make_scorer(precision_score,zero_division=0),'f1':make_scorer(f1_score,zero_division=0),'auc':'roc_auc'}
    rows=[]; pipes={}
    for name,(est,scale) in specs.items():
        p=build_pipeline(est,scale=scale); pipes[name]=p
        scores=cross_validate(p,X,y,cv=cv,scoring=scoring,error_score='raise')
        row={'model':name}
        for m in scoring:
            row[m]=float(np.mean(scores['test_'+m])); row[m+'_sd']=float(np.std(scores['test_'+m],ddof=1))
        rows.append(row)
        print(f'{name}: CV F1={row["f1"]:.4f}, duyarlilik={row["sensitivity"]:.4f}',flush=True)
    cvdf=pd.DataFrame(rows).sort_values(['f1','sensitivity','auc','model'],ascending=[False,False,False,True]).reset_index(drop=True)
    cvdf.to_csv(out/'cv_results.csv',index=False)
    winner=str(cvdf.iloc[0]['model']); print('\nSECILEN MODEL:',winner)
    # Test seti yalnızca seçim tamamlandıktan sonra kullanılır.
    best=pipes[winner].fit(X,y)
    pred=best.predict(Xt); prob=best.predict_proba(Xt)[:,list(best.classes_).index(1)]
    tn,fp,fn,tp=map(int,confusion_matrix(yt,pred,labels=[0,1]).ravel())
    metrics={'accuracy':accuracy_score(yt,pred),'sensitivity':recall_score(yt,pred,zero_division=0),'specificity':recall_score(yt,pred,pos_label=0,zero_division=0),'precision':precision_score(yt,pred,zero_division=0),'f1':f1_score(yt,pred,zero_division=0),'auc':roc_auc_score(yt,prob)}
    result={'winner':winner,'test':metrics,'confusion':{'tn':tn,'fp':fp,'fn':fn,'tp':tp},'python':platform.python_version(),'sklearn':sklearn.__version__}
    (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    pd.DataFrame({'actual':yt.to_numpy(),'prediction':pred,'malign_score':prob}).to_csv(out/'test_predictions.csv',index=False)
    joblib.dump({'model':best,'name':winner,'features':list(X.columns),'sklearn':sklearn.__version__},'models/best_model.joblib')
    # Eğitim verisinden örnekler, uygulamanın demosu için.
    examples=[]
    for label in [0,1]:
        i=y[y==label].index[0]; examples.append({'diagnosis':label,'values':{k:float(v) for k,v in X.loc[i].items()}})
    (out/'demo_examples.json').write_text(json.dumps(examples,indent=2),encoding='utf-8')
    ax=cvdf.set_index('model')[['f1','sensitivity','auc']].plot.barh(figsize=(9,4.5),xlim=(0,1.05),color=['#426e9e','#17877c','#c89548'])
    ax.set_xlabel('Mean 5-fold CV score'); ax.invert_yaxis(); ax.legend(loc='lower right'); plt.tight_layout(); plt.savefig(out/'cv_comparison.png',dpi=180); plt.close()
    fig,ax=plt.subplots(figsize=(5,4)); ConfusionMatrixDisplay.from_predictions(yt,pred,labels=[0,1],display_labels=['Benign','Malign'],cmap='Blues',colorbar=False,ax=ax); ax.set_title('Held-out test set'); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=180); plt.close(fig)
    fpr,tpr,_=roc_curve(yt,prob); fig,ax=plt.subplots(figsize=(5,4)); ax.plot(fpr,tpr,label=f'AUC = {metrics["auc"]:.4f}'); ax.plot([0,1],[0,1],'--',color='gray'); ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Test ROC curve'); ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(out/'roc_curve.png',dpi=180); plt.close(fig)
    print('\nTEST METRIKLERI\n'+pd.Series(metrics).round(4).to_string()); print(f'TN={tn}, FP={fp}, FN={fn}, TP={tp}'); print('EGITIM VE DEGERLENDIRME TAMAMLANDI')

if __name__=='__main__':
    main()
