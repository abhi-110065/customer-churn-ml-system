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

# Two lanes: training lifecycle and local deployment components. Larger type for A4.
fig,ax=plt.subplots(figsize=(9,4.1));ax.set_xlim(0,9);ax.set_ylim(0,4.1);ax.axis('off')
def node(x,y,w,h,title,desc,fill):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.035,rounding_size=.10',facecolor=fill,edgecolor='#7890a6',linewidth=1.2))
    ax.text(x+w/2,y+h*.69,title,ha='center',va='center',fontsize=12,fontweight='bold',color='#183147')
    ax.text(x+w/2,y+h*.30,desc,ha='center',va='center',fontsize=9,color='#40566c')
ax.text(.15,3.96,'OFFLINE TRAINING',fontsize=11,weight='bold',color='#126a78')
for x,title,desc in [(0.15,'IBM CSV','Checksum + schema'),(2.42,'Stratified split','Train / val / test'),(4.69,'Train + select','Pipeline + threshold'),(6.96,'Artifact store','Joblib + JSON')]:
    node(x,2.77,1.89,.91,title,desc,'#e7f2fa' if x<4 else '#d7edf0')
for a,b in [(2.04,2.42),(4.31,4.69),(6.58,6.96)]:arrow(ax,(a,3.23),(b,3.23))
ax.text(.15,2.26,'LOCAL SERVING AND OPERATIONS',fontsize=11,weight='bold',color='#126a78')
node(.15,1.08,1.89,.93,'HTTP client','Validated JSON','#e8f1e7')
node(2.42,1.08,2.30,.93,'FastAPI worker','Load once; /predict','#e8f1e7')
node(5.13,1.08,1.72,.93,'JSON logs','Status / latency','#f2eae2')
node(7.20,1.08,1.65,.93,'Ops review','Alerts / rollback','#f2eae2')
arrow(ax,(2.04,1.55),(2.42,1.55));arrow(ax,(4.72,1.55),(5.13,1.55));arrow(ax,(6.85,1.55),(7.20,1.55))
# artifact load dependency
ax.plot([7.9,7.9,3.57],[2.77,2.44,2.44],color='#2f7286',lw=1.5);arrow(ax,(3.57,2.44),(3.57,2.02))
node(2.42,.07,2.30,.70,'Drift job','Reference + input windows','#e2eafb')
arrow(ax,(4.72,.42),(7.98,.42));arrow(ax,(7.98,.42),(7.98,1.08))
ax.text(.15,.43,'Offline prototype',fontsize=9,color='#40566c')
fig.tight_layout(pad=.2);fig.savefig(OUT/'system_architecture.png',dpi=300,bbox_inches='tight');plt.close(fig)

fig,ax=plt.subplots(figsize=(11,3.4));ax.set_xlim(0,11);ax.set_ylim(0,3.4);ax.axis('off')
block(ax,.15,1.15,2.5,1.05,'Input and response logs','Schema • missing • latency','#e7f2fa')
block(ax,3.18,1.15,2.4,1.05,'Weekly drift job','PSI • KS • categorical TVD','#d7edf0')
block(ax,6.07,1.15,2.35,1.05,'Review / incident','Alerts • investigate source','#f2eae2')
block(ax,8.88,1.15,1.95,1.05,'Retrain gate','Labeled holdout','#e8f1e7')
for x,y in [(2.65,3.18),(5.58,6.07),(8.42,8.88)]:arrow(ax,(x,1.67),(y,1.67))
ax.text(5.5,2.84,'True churn labels arrive later: track precision, recall, AP and calibration separately',ha='center',fontsize=10,color='#283e50')
ax.text(5.5,.48,'Example thresholds are hypotheses, not production-validated SLOs.',ha='center',fontsize=9,color='#596d7d')
fig.tight_layout();fig.savefig(OUT/'monitoring_architecture.png',dpi=300,bbox_inches='tight');plt.close(fig)
print('Architecture diagrams generated')
