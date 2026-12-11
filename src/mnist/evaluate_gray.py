"""评估灰度行吸收扩散：保真度、类别熵、灰度多样性、谱熵有效秩。"""
import json, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import load_mnist, balanced_idx
from model import SmallUNet
from processes import build_process
from common import set_seed, get_device

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams["font.family"] = ["Noto Sans CJK SC", "WenQuanYi Micro Hei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

class GrayClf(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32,64,3,padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64,128,3,padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(128*7*7,128), nn.ReLU(), nn.Linear(128,10))
    def forward(self,x): return self.net(x)

def train_clf(Xtr,ytr,Xte,yte,dev,epochs=3,batch=256):
    a=torch.from_numpy(Xtr.astype(np.float32)/255).unsqueeze(1)
    b=torch.from_numpy(ytr.astype(np.int64))
    c=torch.from_numpy(Xte.astype(np.float32)/255).unsqueeze(1)
    model=GrayClf().to(dev); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for ep in range(epochs):
        perm=torch.randperm(len(a)); correct=total=0
        for s in range(0,len(a),batch):
            ix=perm[s:s+batch]; xb=a[ix].to(dev); yb=b[ix].to(dev)
            logits=model(xb); loss=F.cross_entropy(logits,yb)
            opt.zero_grad(); loss.backward(); opt.step()
            correct += (logits.argmax(1)==yb).sum().item(); total+=len(ix)
        print(f"clf ep{ep+1} acc={correct/total:.4f}",flush=True)
    model.eval(); correct=0
    with torch.no_grad():
        for s in range(0,len(c),batch):
            pred=model(c[s:s+batch].to(dev)).argmax(1).cpu()
            correct+=(pred==torch.from_numpy(yte[s:s+batch].astype(np.int64))).sum().item()
    acc=correct/len(c); print(f"灰度 CNN 测试准确率={acc:.4f}",flush=True)
    return model,acc

@torch.no_grad()
def score(model,x,dev,batch=500):
    logits=torch.cat([model(x[s:s+batch].to(dev)).cpu() for s in range(0,len(x),batch)])
    p=logits.softmax(1); conf,lab=p.max(1)
    return lab.numpy(),conf.numpy()

def effective_rank(imgs):
    vals=[]
    for a in imgs:
        sv=np.linalg.svd(a,compute_uv=False)
        p=sv/(sv.sum()+1e-12)
        vals.append(float(np.exp(-(p[p>0]*np.log(p[p>0])).sum())))
    return np.array(vals)

def pair_mse(x,n_pair=5000,seed=8):
    rng=np.random.default_rng(seed); n=len(x)
    i=rng.integers(0,n,n_pair); j=rng.integers(0,n,n_pair); keep=i!=j
    d=((x[i[keep]]-x[j[keep]])**2).reshape(keep.sum(),-1).mean(1)
    return float(d.mean()),float(d.std())

def main():
    ap=__import__('argparse').ArgumentParser(); ap.add_argument('--n_gen',type=int,default=1000); ap.add_argument('--seed',type=int,default=20261210); ap.add_argument('--scheme',default='grayA',choices=['grayA','grayA256'])
    args=ap.parse_args(); dev=get_device(); set_seed(args.seed)
    Xtr,ytr,Xte,yte=load_mnist(os.path.join(ROOT,'data'))
    idx=balanced_idx(ytr,1200,20261207); xreal=Xtr[idx].astype(np.float32)/255
    print('== train grayscale classifier ==',flush=True)
    clf,clf_acc=train_clf(Xtr,ytr,Xte,yte,dev)
    ck=torch.load(os.path.join(ROOT,'ckpt',f'mnist_{args.scheme}.pt'),map_location=dev)
    proc=build_process(args.scheme,dev,H=28); model=SmallUNet(proc.in_ch,proc.out_ch).to(dev); model.load_state_dict(ck['ema']); model.eval()
    print(f'== generate {args.n_gen} grayscale samples ==',flush=True)
    set_seed(args.seed+1); t0=time.time(); samples=proc.sample(model,args.n_gen).cpu().numpy()[:,0]; sample_sec=time.time()-t0
    # 同一个灰度分类器评估既有二值 S5-A 权重，作为控制组
    proc_bin=build_process('rowA',dev)
    model_bin=SmallUNet(proc_bin.in_ch,proc_bin.out_ch).to(dev)
    model_bin.load_state_dict(torch.load(os.path.join(ROOT,'ckpt','rowA.pt'),map_location=dev)['ema'])
    set_seed(args.seed+2); bin_samples=proc_bin.sample(model_bin,args.n_gen).cpu().numpy()[:,0]
    bin_labs,bin_confs=score(clf,torch.from_numpy(bin_samples[:,None]),dev)
    bp=np.bincount(bin_labs,minlength=10)/len(bin_labs); bent=-np.sum(bp[bp>0]*np.log(bp[bp>0]))
    bin_div_m,bin_div_s=pair_mse(bin_samples,seed=10)
    labs,confs=score(clf,torch.from_numpy(samples[:,None]),dev)
    # 同一分类器在真实测试集上的类别分布/置信度作对照
    real_in=(Xte[:2000].astype(np.float32)/255.0)[:,None]
    real_labs,real_confs=score(clf,torch.from_numpy(real_in),dev)
    p=np.bincount(labs,minlength=10)/len(labs); ent=-np.sum(p[p>0]*np.log(p[p>0]))
    rp=np.bincount(real_labs,minlength=10)/len(real_labs); rent=-np.sum(rp[rp>0]*np.log(rp[rp>0]))
    div_m,div_s=pair_mse(samples)
    real_div_m,real_div_s=pair_mse(xreal[:1000],seed=9)
    ranks=effective_rank(samples); real_ranks=effective_rank(xreal)
    # 相对均值偏差（whole-image gray MSE）
    result={
      'classifier_test_acc':clf_acc,'real_gray_mean':float(xreal.mean()),'gen_gray_mean':float(samples.mean()),
      'real_gray_std':float(xreal.std()),'gen_gray_std':float(samples.std()),
      'real_class_entropy_norm':float(rent/np.log(10)),'real_classifier_conf':float(real_confs.mean()),
      'real_class_counts':np.bincount(real_labs,minlength=10).tolist(),
      'gen_class_entropy':float(ent),'gen_class_entropy_norm':float(ent/np.log(10)),
      'gen_class_counts':np.bincount(labs,minlength=10).tolist(),'gen_classifier_conf':float(confs.mean()),
      'pairwise_gray_mse_mean':div_m,'pairwise_gray_mse_std':div_s,
      'real_pairwise_gray_mse_mean':real_div_m,'real_pairwise_gray_mse_std':real_div_s,
      'real_effective_rank_mean':float(real_ranks.mean()),'gen_effective_rank_mean':float(ranks.mean()),
      'gen_effective_rank_std':float(ranks.std()),'sample_seconds':sample_sec,
      'binary_rowA_control':{
        'gray_mean':float(bin_samples.mean()),'gray_std':float(bin_samples.std()),
        'class_entropy_norm':float(bent/np.log(10)),'classifier_conf':float(bin_confs.mean()),
        'class_counts':np.bincount(bin_labs,minlength=10).tolist(),
        'pairwise_gray_mse_mean':bin_div_m,'pairwise_gray_mse_std':bin_div_s,
        'effective_rank_mean':float(effective_rank(bin_samples).mean()),
      },
      'continuous_unique_values_sample':int(len(np.unique(np.round(samples[:100],4)))),
      'mean_abs_difference_of_means':float(abs(xreal.mean()-samples.mean())),
    }
    os.makedirs(os.path.join(ROOT,'runs'),exist_ok=True)
    json.dump(result,open(os.path.join(ROOT,'runs',f'metrics_mnist_{args.scheme}.json'),'w'),ensure_ascii=False,indent=2)
    print(json.dumps(result,ensure_ascii=False,indent=2))
    # 图：真值与生成样本网格 + 灰度直方图 + 逐像素方差
    nshow=100; grid=samples[:nshow].reshape(10,10,28,28).transpose(0,2,1,3).reshape(280,280)
    var_map=samples.var(0)
    fig,axes=plt.subplots(2,2,figsize=(11,9))
    axes[0,0].imshow(1-xreal[:100].reshape(10,10,28,28).transpose(0,2,1,3).reshape(280,280),cmap='gray',vmin=0,vmax=1);axes[0,0].set_title('真实灰度 MNIST');axes[0,0].axis('off')
    axes[0,1].imshow(1-grid,cmap='gray',vmin=0,vmax=1);axes[0,1].set_title('grayA 生成灰度样本');axes[0,1].axis('off')
    axes[1,0].hist(xreal.ravel(),bins=50,density=True,alpha=.55,label='真实');axes[1,0].hist(samples.ravel(),bins=50,density=True,alpha=.55,label='生成');axes[1,0].set_title('像素灰度分布');axes[1,0].legend()
    im=axes[1,1].imshow(var_map,cmap='viridis');axes[1,1].set_title('生成逐像素方差');fig.colorbar(im,ax=axes[1,1],fraction=.046)
    fig.tight_layout();fig.savefig(os.path.join(ROOT,'runs',f'summary_mnist_{args.scheme}.png'),dpi=140);plt.close(fig)

if __name__=='__main__':main()
