from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
o=Path(__file__).parent
p=pd.read_csv(o/'paired.csv')
fig=plt.figure(figsize=(13.4,7.55),facecolor='#f5f8fa')
navy='#10344a';teal='#08776d';ink='#435d70'
def txt(x,y,s,size=14,color=navy,bold=False,align='left'):
    fig.text(x,y,s,ha=align,va='center',fontsize=size,color=color,weight='bold' if bold else 'normal')
txt(.05,.927,'CSCD 613     /     MATCHED VALIDATION RESULTS',12,teal,True)
txt(.05,.844,'What changed performance within each study?',25,navy,True)
txt(.05,.774,'Each row compares two choices on the same ten folds or forecast years. Read the units within each row.',14,ink)
for x,s in [(.05,'STUDY'),(.265,'CHANGE TESTED'),(.595,'BEFORE'),(.705,'AFTER'),(.815,'DIFFERENCE')]:txt(x,.673,s,11,ink,True)
for j,(ix,study,change,unit) in enumerate([(0,'D1   Yield','Persistence → k-NN','kg/ha'),(2,'D2   Spending','Quantiles → log clusters','F1'),(6,'D3   Readmission','Random forest → boosting','AP'),(7,'D4   Crop type','Original → SMOTE','F1'),(9,'D5   Conditions','Original → undersampled','F1')]):
    v=p.iloc[ix];y=.602-j*.094
    fig.add_artist(plt.Line2D([.05,.95],[y+.047,y+.047],color='#c7d7dc',lw=1,transform=fig.transFigure))
    txt(.05,y,study,13,navy,True);txt(.265,y,change,13)
    f='.2f' if j==0 else '.4f'
    txt(.595,y,format(v.right,f),13);txt(.705,y,format(v.left,f),13)
    txt(.815,y,format(v.difference,'+'+f)+' '+unit,13,teal if j in (1,2,3) else '#934129',True)
txt(.05,.117,'D1 uses mean absolute error (lower is better). D3 uses average precision. F1 denotes macro-F1 (higher is better).',12,ink)
txt(.05,.068,'D1 and D5 changes were small relative to fold variability. These comparisons do not establish performance in new populations.',11,ink)
fig.savefig(o/'comparison.png',dpi=160)
