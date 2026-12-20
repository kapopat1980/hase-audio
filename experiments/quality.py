from lib import *; from pesq import pesq; from pystoi import stoi; import json
X,G,N=covers('speech'); r=np.random.default_rng(0).choice(len(X),200,replace=False); o={}
for s,p in ((14,.2),(14,.3),(1,.3),(4,.3)):
    a=[];b=[]
    for i in r: y=embed(X[i],s,int(p*32000),int(i)); a.append(pesq(16000,X[i],y,'wb')); b.append(stoi(X[i]/32768,y/32768,16000))
    o[f'{s}_{p}']=[float(np.mean(a)),float(np.min(a)),float(np.mean(b)),float(np.min(b))]; print(s,p,o[f'{s}_{p}'])
json.dump(o,open('pesq.json','w'))
