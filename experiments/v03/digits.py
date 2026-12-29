"""Exploratory transfer, frozen pair configurations. 32 periods per image."""
from replicate import *
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
D=load_digits()
def run(seed):
    train,other=train_test_split(np.arange(len(D.target)),train_size=900,stratify=D.target,random_state=seed)
    valid,test=train_test_split(other,train_size=300,stratify=D.target[other],random_state=seed+100)
    ids=[train,valid,test]
    X=[(D.data[v]-8)/8 for v in ids]
    Y=[D.target[v] for v in ids]
    rows=[]
    def score(model,sense,B,fail=0):
        if fail:err=1.
        else:err=loss('digits',predict(fit('digits',B,Y)[1],B[2]),Y[2])
        rows.append(dict(seed=seed,model=model,sense=sense,dim=B[0].shape[1] if B else -1,
                         status=fail,error=err))
    score('digital','pixels',X)
    score('digital','last_pair',[x[:,-2:] for x in X])
    score('digital','row_means',[x.reshape(len(x),8,4,2).mean(2).reshape(len(x),16) for x in X])
    for model,p in [('fixed',base),('gain',banks()['gain'][5]),('transfer',chosen('xor','random'))]:
        a,f,d,g,b,_,_=p
        P=(a,f,d,g,b,1,0)
        H=[]
        for j,x in enumerate(X):
            # Adjacent horizontal pixel pairs in row-major order, no label mixing.
            q,s=stream(2,x.reshape(-1,2),P,seed,j)
            if s[0]:break
            H.append(features(q).reshape(len(x),32,6))
        for name,stride in [('end',32),('row',4),('all',1)]:
            B=[z[:,stride-1::stride].reshape(len(z),-1) for z in H]
            score(model,name,B,int(s[0]))
    return rows
if __name__=='__main__':jobs('digits',list(range(1300,1320)),run)
