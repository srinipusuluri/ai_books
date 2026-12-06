import re,sys
src=open('exp_dl.py').read()
pre=src.split("# ---------------- E5")[0]
exec(pre.split("# ---------------- E1")[0])
V,NC=10,6
def make_seq(n,T,seed):
    g=torch.Generator().manual_seed(seed);x=torch.randint(0,V,(n,T),generator=g);return x,x[:,0]%NC
class RNNc(nn.Module):
    def __init__(s,kind,h=32):
        super().__init__();s.emb=nn.Embedding(V,16);s.rnn={"RNN":nn.RNN,"LSTM":nn.LSTM,"GRU":nn.GRU}[kind](16,h,batch_first=True);s.fc=nn.Linear(h,NC)
        if kind=="LSTM":
            for n,p in s.rnn.named_parameters():
                if "bias_hh" in n or "bias_ih" in n: 
                    p.data[h:2*h]=1.0
    def forward(s,x):o,_=s.rnn(s.emb(x));return s.fc(o[:,-1])
def run(kind,T,epochs,lr,seed=0):
    torch.manual_seed(seed);xtr,ytr=make_seq(2400,T,1);xte,yte=make_seq(800,T,2);m=RNNc(kind);o=torch.optim.Adam(m.parameters(),lr=lr)
    for ep in range(epochs):
        p=torch.randperm(len(xtr))
        for i in range(0,len(xtr),64):
            xb,yb=xtr[p[i:i+64]],ytr[p[i:i+64]];o.zero_grad();F.cross_entropy(m(xb),yb).backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.0);o.step()
    m.eval()
    with torch.no_grad():return float((m(xte).argmax(1)==yte).float().mean())
for T in (30,40,60):
    for k in ("RNN","LSTM","GRU"):
        print(T,k,[round(run(k,T,60,lr),3) for lr in (3e-3,1e-2)],flush=True)
