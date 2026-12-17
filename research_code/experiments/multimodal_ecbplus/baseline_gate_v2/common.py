"""V2 only. First-round code, frozen datasets and encoder assets are read-only."""
import hashlib
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
V2 = Path(__file__).resolve().parent
ROOT = V2.parent
WORKSPACE = ROOT.parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts'), str(WORKSPACE/'experiments/visdom_baseline/_deps')]
os.environ.update(TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
import numpy as np
from acquisition_audit import sha, dump
from evaluation import pair_metrics, cluster_metrics, verified
from modern_baselines import candidate_clusters, load_asset, pair_scores_in_blocks, concatenate
from protocol import validate_mentions, official_helper, official_source, pair_records


def mentions():
    return [json.loads(s) for s in (ROOT/'manifests/public_mentions.jsonl').read_text(encoding='utf-8').splitlines()]


def data(split):
    # Training calls this only for train/dev. No test labels are loaded by it.
    a=np.load(V2/'data'/f'{split}.npz',allow_pickle=False)
    return {k:a[k] for k in a.files}


def embeddings():
    ids=[m['mention_id'] for m in mentions()]
    t,tp,tm=load_asset('e5','embeddings.npy',ids)
    v,vp,vm=load_asset('vision','primary.npy',ids)
    for folder,filename in [(tp,'embeddings.npy'),(vp,'primary.npy')]:
        seal=json.loads((folder/'artifact_sha256.json').read_text())
        for name in [filename,'mention_ids.json','metadata.json']:assert sha(folder/name)==seal[name],('V1 encoder asset seal',folder,name)
    return t.astype(np.float32),v.astype(np.float32),{'text':str(tp),'vision':str(vp)}


def pair_features(z,ii,jj,reverse=False):
    if reverse:ii,jj=jj,ii
    a,b=z[ii],z[jj]
    return np.concatenate([a,b,np.abs(a-b),a*b],axis=1)


def features(t,v,d,kind,indices,reverse=False):
    ii,jj=d['ii'][indices],d['jj'][indices]
    if kind=='text':return pair_features(t,ii,jj,reverse)
    if kind=='vision':return pair_features(v,ii,jj,reverse)
    if kind=='fusion':return np.concatenate([pair_features(t,ii,jj,reverse),pair_features(v,ii,jj,reverse)],axis=1)
    raise ValueError(kind)


def scaler(t,v,d,kind):
    n=len(d['y']);s=q=None
    for start in range(0,n,1024):
        ix=np.arange(start,min(start+1024,n))
        # Fit the symmetric training distribution only, never dev/test.
        for rev in [False,True]:
            x=features(t,v,d,kind,ix,rev).astype(np.float64)
            if s is None:s=np.zeros(x.shape[1]);q=s.copy()
            s+=x.sum(0);q+=np.square(x).sum(0)
    mean=s/(2*n);var=np.maximum(q/(2*n)-mean*mean,0)
    scale=np.maximum(np.sqrt(var),1e-4)
    return mean.astype(np.float32),scale.astype(np.float32)


def make_model(dim,arch):
    import torch
    if arch=='logistic':return torch.nn.Linear(dim,1)
    if arch=='mlp':return torch.nn.Sequential(torch.nn.Linear(dim,64),torch.nn.ReLU(),torch.nn.Linear(64,1))
    raise ValueError(arch)


def score_model(model,t,v,d,kind,mean,scale,batch=1024):
    import torch
    model.eval();out=np.empty(len(d['y']),np.float32)
    with torch.inference_mode():
        for start in range(0,len(out),batch):
            ix=np.arange(start,min(start+batch,len(out)))
            logits=[]
            for rev in [False,True]:
                x=(features(t,v,d,kind,ix,rev)-mean)/scale
                logits.append(model(torch.from_numpy(x)).flatten())
            # Explicit order invariance, with the exact requested concat inputs.
            out[ix]=torch.sigmoid((logits[0]+logits[1])/2).numpy()
    return out


def load_head(name):
    import torch
    spec=json.loads((V2/'models'/name/'selected.json').read_text())
    cp=V2/'models'/name/spec['checkpoint']
    assert sha(cp)==spec['checkpoint_sha256']
    saved=torch.load(cp,map_location='cpu',weights_only=True)
    model=make_model(len(saved['mean']),spec['architecture'])
    model.load_state_dict(saved['state_dict']);model.eval()
    return spec,model,saved['mean'].numpy(),saved['scale'].numpy()


def grid(scores,pair_threshold):
    # Predeclared quantiles resolve the dense high-score tail; includes the
    # all-singleton option based solely on dev maximum, not test singleton F1.
    quantiles=np.unique(np.r_[np.linspace(0,1,31),.90,.925,.95,.96,.97,.975,.98,.985,.99,.9925,.995,.9975,.999,.9995,.9999])
    # Use an actually representable float32 step; a float64 nextafter scalar
    # could round back to the float32 max during NumPy weak-scalar comparison.
    singleton_threshold=float(np.nextafter(np.float32(max(scores)),np.float32(np.inf)))
    values=np.unique(np.r_[np.quantile(scores,quantiles),pair_threshold,singleton_threshold])
    return values


def select_thresholds(name,scores,d):
    pt,df=verified.select_threshold(d['y'],scores)
    ms=mentions();selected=[m for m in ms if m['split']=='dev'];gold={m['mention_id']:m['gold_cluster_id'] for m in selected}
    allids=[m['mention_id'] for m in ms];pairs=[(allids[a],allids[b]) for a,b in zip(d['ii'],d['jj'])]
    rows=[]
    for threshold in grid(scores,pt):
        pred=candidate_clusters(list(gold),pairs,scores,float(threshold))
        cm=cluster_metrics(gold,pred)
        rows.append({'threshold':float(threshold),'CoNLL_F1':cm['CoNLL_F1'],'MUC':cm['MUC']['f1'],'B3':cm['B3']['f1'],'CEAF_e':cm['CEAF_e']['f1'],'clusters':cm['predicted_clusters']})
    best=max(rows,key=lambda r:(r['CoNLL_F1'],r['threshold']))
    result={'pair_threshold':float(pt),'dev_pair_f1':float(df),'cluster_threshold':best['threshold'],'dev_cluster':best,'cluster_curve':rows,'selection_split':'dev only','pair_objective':'max F1; highest threshold tie','cluster_objective':'max CoNLL; highest threshold tie'}
    from sklearn.metrics import precision_recall_curve
    p,r,th=precision_recall_curve(d['y'],scores)
    f=2*p*r/np.maximum(p+r,1e-15)
    np.savez_compressed(V2/'calibration'/f'{name}_pr_curve.npz',precision=p,recall=r,threshold=th,f1=f)
    f2=5*p[:-1]*r[:-1]/np.maximum(4*p[:-1]+r[:-1],1e-15)
    f2index=np.flatnonzero(np.isclose(f2,f2.max(),rtol=0,atol=1e-12))[-1]
    result['diagnostic_operating_points']={'dev_max_F2':float(th[f2index])}
    for recall in [.5,.8]:
        eligible=np.flatnonzero(r[:-1]>=recall)
        result['diagnostic_operating_points'][f'dev_recall_at_least_{recall}']=float(th[eligible[-1]])
    result['diagnostic_policy']='These alternate thresholds are frozen using dev before test. They are diagnostics, never selected by test F1.'
    dump(V2/'calibration'/f'{name}_selection.json',result)
    import csv
    with (V2/'calibration'/f'{name}_pr_threshold_curve.csv').open('w',encoding='utf-8',newline='') as h:
        w=csv.writer(h);w.writerow(['threshold','precision','recall','f1'])
        w.writerows(zip(th,p[:-1],r[:-1],f[:-1]))
    return result


def masks_for(d):
    ms=mentions();types=np.array([m['image_type'] for m in ms]);black=np.load(V2/'data/primary_black.npy')
    a,b=d['ii'],d['jj'];bb=black[a]|black[b]
    return {'overall':np.ones(len(a),bool),'real_image':(types[a]=='real')&(types[b]=='real'),
            'synthetic_image':(types[a]=='synthetic')&(types[b]=='synthetic'),
            'mixed_image':types[a]!=types[b],'black_image':bb,'both_black':black[a]&black[b],
            'non_black_image':~bb,'cross_document':np.array([ms[i]['document_id']!=ms[j]['document_id'] for i,j in zip(a,b)])}


def masked_pair(y,s,threshold,mask):
    if not mask.any():return None
    pm=pair_metrics(y[mask],s[mask],threshold)
    pm['false_positive_rate']=pm['FP']/(pm['FP']+pm['TN']) if pm['FP']+pm['TN'] else None
    pm['error_rate']=(pm['FP']+pm['FN'])/pm['n']
    return pm
