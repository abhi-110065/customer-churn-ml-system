from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT=Path('reports/figures');OUT.mkdir(parents=True,exist_ok=True)

def block(ax,x,y,w,h,title,description,fill):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=.02',
                               facecolor=fill,edgecolor='#7890a6',linewidth=1.1))
    ax.text(x+w/2,y+h*.67,title,ha='center',va='center',fontsize=10,fontweight='bold',color='#183147')
    ax.text(x+w/2,y+h*.29,description,ha='center',va='center',fontsize=7.5,color='#40566c')

def arrow(ax,a,b):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=15,color='#2f7286',lw=1.6))

fig,ax=plt.subplots(figsize=(12,4));ax.set_xlim(0,12);ax.set_ylim(0,4);ax.axis('off')
block(ax,.1,2,2.15,1.25,'IBM CSV','SHA-256 • schema audit','#e7f2fa')
block(ax,2.65,2,2.15,1.25,'Stratified split','70% train • 15% val • 15% test','#e7f2fa')
block(ax,5.2,2,2.15,1.25,'Train-only pipeline','Impute • scale • one-hot','#d7edf0')
block(ax,7.75,2,2.15,1.25,'Model selection','3 models • cost threshold','#d7edf0')
block(ax,10.15,2,1.7,1.25,'Artifacts','Joblib + JSON','#e2eafb')
for a,b in [(2.25,2.65),(4.8,5.2),(7.35,7.75),(9.9,10.15)]:arrow(ax,(a,2.62),(b,2.62))
block(ax,4.8,.18,2.65,1.05,'FastAPI service','/health • /predict • Pydantic','#e8f1e7')
block(ax,8.25,.18,3.15,1.05,'Production considerations','Latency • drift • alerts • tests','#f2eae2')
arrow(ax,(10.85,1.98),(10.85,1.54));arrow(ax,(10.85,1.54),(6.2,1.54));arrow(ax,(6.2,1.54),(6.2,1.23))
arrow(ax,(7.45,.72),(8.25,.72))
fig.tight_layout();fig.savefig(OUT/'system_architecture.png',dpi=170,bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(11,3.4));ax.set_xlim(0,11);ax.set_ylim(0,3.4);ax.axis('off')
block(ax,.15,1.15,2.5,1.05,'Input and response logs','Schema • missing • latency','#e7f2fa')
block(ax,3.18,1.15,2.4,1.05,'Weekly drift job','PSI • KS • categorical TVD','#d7edf0')
block(ax,6.07,1.15,2.35,1.05,'Review / incident','Alerts • investigate source','#f2eae2')
block(ax,8.88,1.15,1.95,1.05,'Retrain gate','Labeled holdout','#e8f1e7')
for x,y in [(2.65,3.18),(5.58,6.07),(8.42,8.88)]:arrow(ax,(x,1.67),(y,1.67))
ax.text(5.5,2.84,'True churn labels arrive later: track precision, recall, AP and calibration separately',ha='center',fontsize=10,color='#283e50')
ax.text(5.5,.48,'Example thresholds are hypotheses, not production-validated SLOs.',ha='center',fontsize=9,color='#596d7d')
fig.tight_layout();fig.savefig(OUT/'monitoring_architecture.png',dpi=170,bbox_inches='tight');plt.close(fig)
print('Architecture diagrams generated')
