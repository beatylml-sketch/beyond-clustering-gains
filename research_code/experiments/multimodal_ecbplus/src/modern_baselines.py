"""B1 frozen text, B2 frozen pixels, B3 equal-block concatenation. No Ours."""
from collections import Counter,defaultdict
from datetime import datetime,timezone,timedelta
import csv
import json
import platform
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from protocol import WORKSPACE,official_helper,official_source,validate_mentions
from acquisition_audit import load_map,sha,dump,COMMIT
from evaluation import pair_metrics,cluster_metrics,verified
import numpy as np


def normalize(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)


def concatenate(text,vision):
    # Pure concatenation followed by L2 normalization; missing pixels are zeros.
    return normalize(np.concatenate([text,vision],axis=1))


def pair_scores_in_blocks(features,ii,jj,block_size=4096):
    scores=np.empty(len(ii),np.float32)
    for start in range(0,len(ii),block_size):
        stop=start+block_size
        scores[start:stop]=np.einsum('ij,ij->i',features[ii[start:stop]],features[jj[start:stop]])
    return np.clip(scores,-1,1)


def candidate_clusters(mention_ids,pairs,scores,threshold):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    lookup={mid:i for i,mid in enumerate(mention_ids)}
    keep=np.asarray(scores)>=threshold
    edges=[pair for pair,k in zip(pairs,keep) if k]
    rows=[lookup[a] for a,b in edges];cols=[lookup[b] for a,b in edges]
    adjacency=csr_matrix((np.ones(len(edges)),(rows,cols)),shape=(len(mention_ids),len(mention_ids)))
    _,labels=connected_components(adjacency,directed=False,return_labels=True)
    return {mid:int(label) for mid,label in zip(mention_ids,labels)}


def load_asset(kind,filename,ids):
    folder=Path((ROOT/f'manifests/latest_{kind}.txt').read_text(encoding='utf-8'))
    assert json.loads((folder/'mention_ids.json').read_text())==ids,'Embedding mention order mismatch'
    values=np.load(folder/filename)
    assert len(values)==len(ids) and np.isfinite(values).all()
    return values,folder,json.loads((folder/'metadata.json').read_text(encoding='utf-8'))


def register(out,config,metrics,model_name,revision):
    path=ROOT/'outputs/experiment_registry.csv'
    with path.open(encoding='utf-8',newline='') as f:fields=next(csv.reader(f))
    record={'experiment_id':out.name,'baseline':config['experiment_id'],'git_commit':None,'official_git_commit':COMMIT,
            'datetime':datetime.now(timezone(timedelta(hours=8))).isoformat(),'seed':config['seed'],'dataset_version':COMMIT,
            'model_name':model_name,'model_revision':json.dumps(revision),'config':json.dumps(config),
            'environment':json.dumps({'python':platform.python_version(),'device':'CPU'}),'metrics':json.dumps(metrics),
            'checkpoint':'frozen public encoders; no learned task checkpoint',
            'status':metrics.get('B0_SCORE_REPRO',metrics.get('B0_MODEL_REPRO',metrics.get('status','COMPLETE'))),
            'run_directory':str(out),'code_sha256':sha(__file__)}
    with path.open('a',encoding='utf-8',newline='') as f:csv.DictWriter(f,fieldnames=fields).writerow({k:record.get(k) for k in fields})


def run(config):
    score_status=json.loads((ROOT/'reports/B0_score_repro.json').read_text())['B0_SCORE_REPRO']
    model_status=json.loads((ROOT/'reports/B0_model_repro.json').read_text())['B0_MODEL_REPRO']
    assert score_status=='PASS_SCORE_LEVEL','B0 score-level gate not verified'
    assert model_status in ['PASS_FULL','PARTIAL_PUBLIC_ASSETS'],'Public model reconstruction must be attempted first'
    manifest=json.loads((ROOT/'manifests/public_asset_manifest.json').read_text())
    assert manifest['DATASET_READY'],'Pending expected images; do not silently drop failed downloads'
    ms=[json.loads(s) for s in (ROOT/'manifests/public_mentions.jsonl').read_text(encoding='utf-8').splitlines()]
    validate_mentions(ms);ids=[m['mention_id'] for m in ms];index={m:i for i,m in enumerate(ids)}
    name=config['baseline'];metas={};sources={}
    if name in ['B1','B3']:
        text,path,meta=load_asset('e5','embeddings.npy',ids);metas['text']=meta;sources['text']=str(path)
    if name in ['B2','B3']:
        vision,path,meta=load_asset('vision','primary.npy',ids);metas['vision']=meta;sources['vision']=str(path)
    if name=='B1':features=text
    elif name=='B2':features=vision
    elif name=='B3':features=concatenate(text,vision)
    else:raise ValueError('Unsupported first-round baseline')
    out=ROOT/'outputs'/name/(config['experiment_id']+'_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'));out.mkdir(parents=True,exist_ok=False)
    dump(out/'config.json',config)
    raw={k:m for k,m in load_map(official_source()).items() if m['men_type']=='evt'}
    helper=official_helper();data={}
    for split in ['dev','test']:
        pairs=helper.generate_mention_pairs(raw,split)
        ii=np.array([index[p[0]] for p in pairs]);jj=np.array([index[p[1]] for p in pairs])
        y=np.array([int(raw[a]['gold_cluster']==raw[b]['gold_cluster']) for a,b in pairs],np.int8)
        scores=pair_scores_in_blocks(features,ii,jj)
        split_ids=sorted(mid for mid in ids if raw[mid]['split']==split)
        data[split]=(pairs,ii,jj,y,scores,split_ids)
    def cluster_at(split,threshold):
        pairs,_,_,_,scores,split_ids=data[split]
        return candidate_clusters(split_ids,pairs,scores,threshold)
    dy,ds=data['dev'][3:5]
    pair_threshold,dev_f1=verified.select_threshold(dy,ds)
    grid=config['cluster_threshold_grid']
    scans=[]
    for threshold in grid:
        pred=cluster_at('dev',threshold)
        cm=cluster_metrics({k:raw[k]['gold_cluster'] for k in pred},pred)
        scans.append({'threshold':threshold,'CoNLL_F1':cm['CoNLL_F1']})
    selected=max(scans,key=lambda r:(r['CoNLL_F1'],r['threshold']))
    ct=selected['threshold'];result={};all_predictions={}
    for split in ['dev','test']:
        pairs,ii,jj,y,scores,split_ids=data[split];pred=cluster_at(split,ct);all_predictions[split]=pred
        pm=pair_metrics(y,scores,pair_threshold)
        cm=cluster_metrics({k:raw[k]['gold_cluster'] for k in split_ids},pred)
        strata={}
        for condition in ['real','synthetic','missing']:
            mask=np.array([ms[a]['image_type']==condition and ms[b]['image_type']==condition for a,b in zip(ii,jj)])
            subset_ids=[k for k in split_ids if ms[index[k]]['image_type']==condition]
            strata[condition]={'pairwise':pair_metrics(y[mask],scores[mask],pair_threshold) if mask.any() else None,
                               'mentions':len(subset_ids),'pairs':int(mask.sum()),
                               'cluster':cluster_metrics({k:raw[k]['gold_cluster'] for k in subset_ids},{k:pred[k] for k in subset_ids}) if subset_ids else None,
                               'cluster_subset_policy':'Project full partition onto condition mentions; no reclustering'}
        result[split]={'pairwise':pm,'cluster':cm,'image_strata':strata}
        with (out/(('pair_scores.jsonl') if split=='test' else 'dev_pair_scores.jsonl')).open('x',encoding='utf-8') as f:
            for pair,yy,sc in zip(pairs,y,scores):f.write(json.dumps({'mention_id_1':pair[0],'mention_id_2':pair[1],
                'same_event':int(yy),'score':float(sc),'prediction':int(sc>=pair_threshold)})+'\n')
    with (out/'predictions.jsonl').open('x',encoding='utf-8') as f:
        for split,pred in all_predictions.items():
            for mid,label in pred.items():f.write(json.dumps({'split':split,'mention_id':mid,'predicted_cluster_id':label})+'\n')
    output={'experiment_id':out.name,'baseline':name,'seed':config['seed'],'status':'COMPLETE',
            'B0_REPRODUCTION_MODE':'PUBLIC_ASSET_RECONSTRUCTION','git_commit':None,'official_commit':COMMIT,
            'dataset_version':manifest['mentions_sha256'],'datetime':datetime.now(timezone(timedelta(hours=8))).isoformat(),
            'models':metas,'model_assets':sources,'metrics':result,'pair_threshold':float(pair_threshold),
            'cluster_threshold':ct,'dev_selection':{'pair_dev_f1':dev_f1,'cluster_grid':scans},
            'training':{'encoder':'frozen','epochs':0,'optimizer':None,'learning_rate':None,'selection_split':'dev only'},
            'environment':{'python':sys.version,'torch':__import__('torch').__version__,'numpy':np.__version__,'device':'CPU','CUDA':None},
            'code_sha256':sha(__file__),'manifest_sha256':sha(ROOT/'manifests/public_mentions.jsonl'),
            'checkpoint':sources,'evaluation_scope':'All upstream helper candidates; no oracle pruning or gold difficulty routing',
            'clustering':'Connected components on scored candidate edges only, score >= dev cluster threshold; absent edges never become zero-score predictions'}
    dump(out/'metrics.json',output)
    dump(out/'artifact_sha256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})
    register(out,config,output,config['experiment_id'],{k:v.get('model',{}).get('revision') for k,v in metas.items()})
    (ROOT/f'outputs/latest_{name}.txt').write_text(str(out),encoding='utf-8')
    print(json.dumps({'run':str(out),'baseline':name,'test':result['test']},indent=2),flush=True)
    return output
