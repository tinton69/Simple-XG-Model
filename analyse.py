import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import log_loss, roc_auc_score, brier_score_loss
d=pd.read_csv("shots_all.csv")
d=d[d.stype!="Penalty"].dropna(subset=["x","y"]).copy()   # penalties are a different situation
d["goal"]=(d.outcome=="Goal").astype(int)
# geometry (StatsBomb pitch: 120x80 yards, goal centre at (120,40), posts at y=36 and 44)
dx=120-d.x; dy=(d.y-40).abs()
d["dist"]=np.hypot(dx,dy)
d["angle"]=np.arctan2(8*dx, dx**2+dy**2-16)          # angle the goal mouth subtends, radians
d["angle"]=np.where(d.angle<0,d.angle+np.pi,d.angle)
d["header"]=(d.body=="Head").astype(int)
d["open_play"]=(d.play=="Regular Play").astype(int)
d["pressure"]=d.under_pressure.fillna(False).astype(int)
print(f"{len(d)} non-penalty shots, {d.goal.sum()} goals, goal rate {d.goal.mean():.3f}")
print("\nGoal rate by distance band:")
d["band"]=pd.cut(d.dist,[0,6,10,14,18,25,60])
print(d.groupby("band",observed=True).goal.agg(shots="size",goals="sum",rate="mean").round(3))
print("\nGoal rate by body part:"); print(d.groupby("body").goal.agg(shots="size",rate="mean").round(3))

y=d.goal.values
sets={"Baseline (avg rate)":None,
      "Distance only":["dist"],
      "Distance + angle":["dist","angle"],
      "+ header, open play, pressure":["dist","angle","header","open_play","pressure"]}
cv=StratifiedKFold(5,shuffle=True,random_state=0)
res=[];preds={}
for name,f in sets.items():
    if f is None: p=np.full(len(y),y.mean())
    else: p=cross_val_predict(LogisticRegression(max_iter=1000),d[f],y,cv=cv,method="predict_proba")[:,1]
    preds[name]=p
    res.append((name,log_loss(y,p),brier_score_loss(y,p),roc_auc_score(y,p) if f else 0.5))
sb=d.sb_xg.fillna(d.sb_xg.mean()).values
res.append(("StatsBomb's own xG",log_loss(y,sb),brier_score_loss(y,sb),roc_auc_score(y,sb)))
print("\n5-fold cross-validated results (lower log-loss/Brier better, higher AUC better):")
print(pd.DataFrame(res,columns=["model","log_loss","brier","AUC"]).round(4).to_string(index=False))

m=LogisticRegression(max_iter=1000).fit(d[sets["+ header, open play, pressure"]],y)
print("\nCoefficients (log-odds per unit):")
for f,c in zip(sets["+ header, open play, pressure"],m.coef_[0]): print(f"  {f:10s} {c:+.3f}")
print(f"  intercept  {m.intercept_[0]:+.3f}")
print("Total predicted xG:",preds["+ header, open play, pressure"].sum().round(1),"vs actual goals:",y.sum())

fig,ax=plt.subplots(1,3,figsize=(16,4.6))
b=d.groupby("band",observed=True).goal.agg(["mean","size"]); ax[0].bar(range(len(b)),b["mean"],color="#2a6f97")
ax[0].set_xticks(range(len(b))); ax[0].set_xticklabels([str(i) for i in b.index],rotation=30)
ax[0].set_title("Goal rate by shot distance (yards)"); ax[0].set_ylabel("share of shots that were goals")
for i,(v,n) in enumerate(zip(b["mean"],b["size"])): ax[0].text(i,v+.005,f"n={n}",ha="center",fontsize=8)
c=np.where(d.goal==1,"#d62828","#9aa5b1")
ax[1].scatter(d.y,d.x,s=np.where(d.goal==1,30,8),c=c,alpha=.7); ax[1].set_xlim(0,80); ax[1].set_ylim(60,121)
ax[1].set_title("Shot map (red = goal)"); ax[1].set_aspect("equal"); ax[1].invert_xaxis()
p=preds["+ header, open play, pressure"]; bins=pd.qcut(p,8,duplicates="drop")
cal=pd.DataFrame({"p":p,"y":y,"b":bins}).groupby("b",observed=True).mean()
ax[2].plot([0,.4],[0,.4],"k--",lw=1); ax[2].plot(cal.p,cal.y,"o-",color="#2a6f97")
ax[2].set_title("Calibration: predicted vs actual goal rate"); ax[2].set_xlabel("predicted xG"); ax[2].set_ylabel("actual goal rate")
plt.tight_layout(); plt.savefig("xg_analysis.png",dpi=110)
