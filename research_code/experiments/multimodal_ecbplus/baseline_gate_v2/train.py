"""Train/dev only. Does not open test pairs/labels or test model scores."""
from common import *
import argparse
from datetime import datetime,timezone
import time
import torch
from sklearn.metrics import average_precision_score


def fit(name,kind,architectures,t,v,tr,dv):
    folder=V2/'models'/name;folder.mkdir(exist_ok=False)
    print('Fitting train-only scaler',name,flush=True);mean,scale=scaler(t,v,tr,kind)
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    weight=float((tr['y']==0).sum()/(tr['y']==1).sum())
    all_candidates=[]
    for arch in architectures:
        torch.manual_seed(13);rng=np.random.default_rng(13)
        model=make_model(len(mean),arch)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight))
        best=-1.;best_epoch=0;history=[];start=time.time()
        for epoch in range(1,41):
            model.train();order=rng.permutation(len(tr['y']));loss_sum=0.
            for k in range(0,len(order),1024):
                ix=order[k:k+1024];x=features(t,v,tr,kind,ix)
                swaps=rng.random(len(ix))<.5
                for offset in ([0,3072] if kind=='fusion' else [0]):
                    left=x[swaps,offset:offset+768].copy();x[swaps,offset:offset+768]=x[swaps,offset+768:offset+1536];x[swaps,offset+768:offset+1536]=left
                x=(x-mean)/scale;yy=torch.from_numpy(tr['y'][ix].astype(np.float32))
                opt.zero_grad(set_to_none=True);logits=model(torch.from_numpy(x)).flatten()
                loss=criterion(logits,yy);loss.backward();opt.step();loss_sum+=float(loss.detach())*len(ix)
            ss=score_model(model,t,v,dv,kind,mean,scale)
            ap=float(average_precision_score(dv['y'],ss));th,ff=verified.select_threshold(dv['y'],ss)
            row={'epoch':epoch,'train_weighted_BCE':loss_sum/len(tr['y']),'dev_AP':ap,'dev_optimal_pair_F1':float(ff),'dev_optimal_threshold':float(th),'seconds':time.time()-start}
            history.append(row);print(name,arch,json.dumps(row),flush=True)
            if ap>best+.0001:
                best=ap;best_epoch=epoch
                cp=folder/f'{arch}_best.pt'
                torch.save({'state_dict':model.state_dict(),'mean':torch.from_numpy(mean),'scale':torch.from_numpy(scale)},cp)
                np.save(folder/f'{arch}_dev.npy',ss)
            if epoch-best_epoch>=7:break
        dump(folder/f'{arch}_history.json',history)
        all_candidates.append({'architecture':arch,'dev_AP':best,'epoch':best_epoch,'epochs_run':len(history),'checkpoint':f'{arch}_best.pt','checkpoint_sha256':sha(folder/f'{arch}_best.pt'),'parameters':sum(p.numel() for p in model.parameters()),'early_stopped':len(history)<40})
        del model,opt
    selected=max(all_candidates,key=lambda x:x['dev_AP']).copy()
    selected.update(name=name,kind=kind,training_split='train',selection_split='dev',candidates=all_candidates.copy(),train_positive_weight=weight,train_pairs=len(tr['y']),dev_pairs=len(dv['y']))
    dump(folder/'selected.json',selected)
    np.save(V2/'scores'/f'{name}_dev.npy',np.load(folder/f"{selected['architecture']}_dev.npy"))
    spec,model,mm,ss=load_head(name)
    train_scores=score_model(model,t,v,tr,kind,mm,ss)
    np.save(V2/'scores'/f'{name}_train.npy',train_scores)
    dump(folder/'train_diagnostic.json',pair_metrics(tr['y'],train_scores,float(selected['candidates'][0].get('threshold',.5))))
    print('SELECTED',name,selected['architecture'],selected['dev_AP'],flush=True)


def late_fusion(tr,dv):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    folder=V2/'models/B3b';folder.mkdir(exist_ok=False)
    x=np.c_[np.load(V2/'scores/B1plus_train.npy'),np.load(V2/'scores/B2plus_train.npy')].astype(np.float64)
    xd=np.c_[np.load(V2/'scores/B1plus_dev.npy'),np.load(V2/'scores/B2plus_dev.npy')].astype(np.float64)
    scale=StandardScaler().fit(x);x=scale.transform(x);xd=scale.transform(xd);candidates=[];best=None
    for c in [.01,.1,1.,10.]:
        model=LogisticRegression(C=c,class_weight='balanced',solver='lbfgs',max_iter=1000,random_state=13).fit(x,tr['y'])
        score=model.decision_function(xd);ap=float(average_precision_score(dv['y'],score))
        weights=model.coef_[0]/scale.scale_;bias=float(model.intercept_[0]-np.dot(weights,scale.mean_))
        item={'C':c,'dev_AP':ap,'wt':float(weights[0]),'wv':float(weights[1]),'b':bias,'iterations':model.n_iter_.tolist()};candidates.append(item)
        if best is None or ap>best['dev_AP']:
            best=item.copy();np.save(V2/'scores/B3b_dev.npy',score)
    best.update(name='B3b',formula='wt*B1plus_score+wv*B2plus_score+b',score_output='raw affine score',fit_loss='logistic loss',candidates=candidates,
                fit_split='train only; train scorer predictions are in-sample, not out-of-fold',selection_split='dev only',train_pairs=len(tr['y']))
    dump(folder/'selected.json',best);print('LATE_FUSION',best,flush=True)


def calibrate():
    assert not (V2/'TEST_EVALUATION_LOCK.json').exists(),'Already locked; never recalibrate or replace the held-out evaluation lock'
    dv=data('dev');allids=[m['mention_id'] for m in mentions()]
    # Expose exactly the requested affine score. The initial trainer used its
    # sigmoid link to rank C candidates, which is strictly monotone and gives
    # the same AP; no parameter fitting or re-selection occurs here.
    late_path=V2/'models/B3b/selected.json';late=json.loads(late_path.read_text())
    raw=late['wt']*np.load(V2/'scores/B1plus_dev.npy').astype(np.float64)+late['wv']*np.load(V2/'scores/B2plus_dev.npy').astype(np.float64)+late['b']
    if late.get('score_output')!='raw affine score':
        previous=np.load(V2/'scores/B3b_dev.npy');from scipy.special import expit
        # The initial trainer's StandardScaler preserved float32 inputs. The
        # folded raw affine formula uses float64 consistently on dev and test.
        np.testing.assert_allclose(expit(raw),previous,rtol=1e-5,atol=1e-6)
        np.save(V2/'scores/B3b_dev_probability_link_preserved.npy',previous)
        dump(V2/'reports/B3b_output_link_note.json',{'change':'Expose affine decision score, exactly as requested; preserve original monotone sigmoid dev scores. No refitting or hyperparameter change. Before test.','max_probability_link_error':float(np.max(np.abs(expit(raw)-previous)))})
    # Evaluate the SAME already-fitted C candidates in the canonical affine
    # arithmetic and select on dev before the test lock; no test or refitting.
    from sklearn.metrics import average_precision_score
    candidates=[]
    for item in late['candidates']:
        candidate=item.copy();rr=item['wt']*np.load(V2/'scores/B1plus_dev.npy').astype(np.float64)+item['wv']*np.load(V2/'scores/B2plus_dev.npy').astype(np.float64)+item['b']
        candidate['initial_dev_AP']=item['dev_AP'];candidate['dev_AP']=float(average_precision_score(dv['y'],rr));candidates.append(candidate)
    winner=max(candidates,key=lambda x:x['dev_AP']);late.update({k:v for k,v in winner.items() if k!='initial_dev_AP'});late['candidates']=candidates
    raw=late['wt']*np.load(V2/'scores/B1plus_dev.npy').astype(np.float64)+late['wv']*np.load(V2/'scores/B2plus_dev.npy').astype(np.float64)+late['b']
    np.save(V2/'scores/B3b_dev.npy',raw)
    late.update(formula='wt*B1plus_score+wv*B2plus_score+b',score_output='raw affine score',fit_loss='logistic loss');dump(late_path,late)
    protocol=json.loads((V2/'protocol.json').read_text());protocol['late_fusion']='score = wt * B1plus_score + wv * B2plus_score + b; fitted with logistic loss on train; C in [0.01,0.1,1,10], dev AP selection; unimodal heads frozen; in-sample train head scores disclosed. Sigmoid link omitted from exposed score, no change to ranking or function class.';dump(V2/'protocol.json',protocol)
    for b in ['B1','B2','B3']:
        old=Path((ROOT/f'outputs/latest_{b}.txt').read_text())
        rows=[json.loads(s) for s in (old/'dev_pair_scores.jsonl').read_text().splitlines()]
        assert [(allids[i],allids[j]) for i,j in zip(dv['ii'],dv['jj'])]==[(r['mention_id_1'],r['mention_id_2']) for r in rows]
        np.save(V2/'scores'/f"{'B3a' if b=='B3' else b+'_original'}_dev.npy",np.array([r['score'] for r in rows]))
    names=['B1plus','B2plus','B3a','B3b','B3c']
    for name in names:
        print('CALIBRATING',name,flush=True);score=np.load(V2/'scores'/f'{name}_dev.npy');select_thresholds(name,score,dv)
    # Freeze all model weights, selected dev thresholds and hardness before test.
    paths=[V2/'protocol.json',V2/'hardness_lock.json',V2/'common.py',V2/'train.py',V2/'evaluate.py',V2/'b4/plan.json',V2/'b4/model_manifest.json']+list((V2/'models').rglob('*.pt'))+list((V2/'models').rglob('selected.json'))+list((V2/'calibration').glob('*_selection.json'))+list((V2/'data').glob('*.npz'))+list((V2/'data').glob('*.npy'))+list((V2/'scores').glob('*_dev.npy'))
    external={}
    for kind,filename in [('e5','embeddings.npy'),('vision','primary.npy')]:
        folder=Path((ROOT/f'manifests/latest_{kind}.txt').read_text());seal=json.loads((folder/'artifact_sha256.json').read_text())
        for name in [filename,'mention_ids.json','metadata.json']:
            assert sha(folder/name)==seal[name];external[str(folder/name)]=seal[name]
    dump(V2/'TEST_EVALUATION_LOCK.json',{'status':'LOCKED_BEFORE_TEST','created':datetime.now(timezone.utc).isoformat(),'sha256':{str(p.relative_to(V2)):sha(p) for p in paths},'external_encoder_sha256':external,'test_scores_generated':False})
    print('LOCKED_BEFORE_TEST',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=['fit','calibrate'],required=True);a=p.parse_args()
    assert (V2/'prepare_complete.json').exists()
    if a.stage=='calibrate':calibrate();return
    assert not (V2/'TEST_EVALUATION_LOCK.json').exists()
    torch.set_num_threads(4);tr=data('train');dv=data('dev');t,v,meta=embeddings()
    fit('B1plus','text',['logistic','mlp'],t,v,tr,dv)
    fit('B2plus','vision',['logistic','mlp'],t,v,tr,dv)
    late_fusion(tr,dv)
    fit('B3c','fusion',['mlp'],t,v,tr,dv)
    dump(V2/'training_complete.json',{'status':'COMPLETE_TRAIN_DEV_ONLY','test_opened':False,'encoders_finetuned':False})

if __name__=='__main__':main()
