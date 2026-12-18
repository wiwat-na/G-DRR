import numpy as np
from sklearn.metrics import average_precision_score as ap
rng=np.random.default_rng(0); N=2000; n=5000
y=np.zeros(n,int); y[:N]=1
sc=rng.normal(0,1,n)+1.2*y
order=np.argsort(-sc); rank=np.empty(n,int); rank[order]=np.arange(1,n+1)
# rank among all; AP_y
APy=ap(y,sc)
for m in (5,20,100,500,2000):
    vals=[]
    for _ in range(3000):
        lab=rng.choice(N,m,replace=False); s=np.zeros(n,int); s[lab]=1
        vals.append(ap(s,sc))
    a=(m-1)/(N-1)
    pred=a*APy+(1-a)*np.mean(1/rank[:N])
    print(m, round(np.mean(vals),5), round(pred,5), 'c*APy', round(m/N*APy,5))
