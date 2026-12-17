"""Frozen E5 global semantics; complete within-topic pairs; dev-only decisions.
No event structures, gates, argument features or test tuning.
"""
import os,sys,json,csv,hashlib,time,logging,argparse,platform
from pathlib import Path
R=Path(__file__).resolve().parents[1]; W=R.parents[1]
sys.path.insert(0,str(W/'experiments/visdom_baseline/_deps'))
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModel
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,auc
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment
from collections import defaultdict,Counter

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def pair_metrics(y,s,t):
    pred=s>=t; tp=int(np.sum(pred & (y==1))); fp=int(np.sum(pred & (y==0))); fn=int(np.sum(~pred & (y==1))); tn=int(np.sum(~pred & (y==0)))
    p,r,_=precision_recall_curve(y,s)
    return dict(n=len(y),positive=int(y.sum()),negative=int(len(y)-y.sum()),threshold=float(t),comparison='score >= threshold',ROC_AUC=float(roc_auc_score(y,s)) if len(np.unique(y))==2 else None,
        PR_AUC=float(auc(r,p)),Average_Precision=float(average_precision_score(y,s)),PR_AUC_definition='trapezoidal area under sklearn grouped-tie precision-recall curve; AP separately reported',
        precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,TP=tp,FP=fp,FN=fn,TN=tn)
def select_threshold(y,s):
    p,r,t=precision_recall_curve(y,s); f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-30)
    k=np.flatnonzero(np.isclose(f,f.max(),rtol=0,atol=1e-12))[-1]
    return float(t[k]),float(f[k])
def cluster_components(rows,labels):
    c=defaultdict(set)
    for m,l in zip(rows,labels):c[l].add(m['mention_id'])
    return list(c.values())
def clusters_metrics(gold,pred):
    gm={m:k for k,c in enumerate(gold) for m in c}; pm={m:k for k,c in enumerate(pred) for m in c}
    assert gm.keys()==pm.keys()
    def muc(cs,other):
        return sum(len(c)-len({other[m] for m in c}) for c in cs),sum(len(c)-1 for c in cs)
    pn,pd=muc(pred,gm); rn,rd=muc(gold,pm)
    bpn=brn=0
    for m in gm:
        inter=len(gold[gm[m]] & pred[pm[m]]); bpn+=inter/len(pred[pm[m]]); brn+=inter/len(gold[gm[m]])
    sim=np.zeros((len(gold),len(pred)))
    for i,g in enumerate(gold):
        overlap=Counter(pm[m] for m in g)
        for j,n in overlap.items():sim[i,j]=2*n/(len(g)+len(pred[j]))
    ii,jj=linear_sum_assignment(-sim); opt=float(sim[ii,jj].sum())
    def prf(p,r):return dict(precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0)
    result={'MUC':prf(pn/pd if pd else 0,rn/rd if rd else 0),'B3':prf(bpn/len(gm),brn/len(gm)), 'CEAF_e':prf(opt/len(pred),opt/len(gold))}
    result['CoNLL_F1']=float(np.mean([x['f1'] for x in result.values()]));result['mentions']=len(gm);result['gold_clusters']=len(gold);result['predicted_clusters']=len(pred)
    result['singleton_policy']='included in B3/CEAF_e; singleton contributes zero MUC denominator';return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mentions',required=True);ap.add_argument('--output',required=True);ap.add_argument('--batch-size',type=int,default=16);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--max-length',type=int,default=512);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.FileHandler(out/'run.log',encoding='utf-8'),logging.StreamHandler()])
    torch.manual_seed(42);np.random.seed(42);torch.set_num_threads(a.threads);torch.use_deterministic_algorithms(True)
    source_bytes=Path(a.mentions).read_bytes();(out/'input_mentions_snapshot.jsonl').write_bytes(source_bytes)
    mentions=[json.loads(s) for s in source_bytes.decode('utf-8').splitlines() if s.strip()]
    ids=[m['mention_id'] for m in mentions];assert len(ids)==len(set(ids))
    configs={'B0-A':{'field':'trigger','window':0},'B0-B':{'field':'sentence','window':0},'B0-C':{'field':'mention_context','window':1}}
    configuration={'seed':42,'model':'intfloat/e5-base-v2','revision':json.loads((R/'model_manifest.json').read_text())['revision'],'dimension':768,'pooling':'attention-mask mean pooling','normalization':'L2','prefix':'query: ','max_length':a.max_length,'threads':a.threads,'batch_size':a.batch_size,'input_configs':configs,'pair_generation':'all unordered distinct gold mention pairs within original topic, no negative sampling; includes within-document and different-subtopic pairs','clustering':'topic-level average-linkage agglomerative clustering on 1-cosine; no gold subtopic filtering','pair_threshold_selection':'dev pair F1 maximum; tie highest threshold','cluster_threshold_selection':'dev CoNLL F1 maximum over fixed grid 0.70:0.025:0.975; tie highest threshold','classifier':'cosine + dev-selected threshold; no learned classifier in first model','mentions_sha256':sha(a.mentions)}
    dump(out/'config.json',configuration)
    tok=AutoTokenizer.from_pretrained(R/'model',local_files_only=True);model=AutoModel.from_pretrained(R/'model',local_files_only=True).eval()
    texts=sorted({'query: '+m[c['field']] for m in mentions for c in configs.values()});index={t:i for i,t in enumerate(texts)}
    lengths=np.array([len(tok(t,verbose=False)['input_ids']) for t in texts]);order=np.argsort(lengths,kind='stable');emb=np.empty((len(texts),768),np.float32)
    logging.info('encoding %d unique input texts from %d mentions; truncations=%d',len(texts),len(mentions),int(sum(lengths>a.max_length)))
    started=time.time()
    with torch.inference_mode():
        for start in range(0,len(order),a.batch_size):
            ix=order[start:start+a.batch_size];batch=tok([texts[i] for i in ix],padding=True,truncation=True,max_length=a.max_length,return_tensors='pt')
            hidden=model(**batch).last_hidden_state;mask=batch['attention_mask'][...,None]
            pooled=(hidden*mask).sum(1)/mask.sum(1);emb[ix]=torch.nn.functional.normalize(pooled,p=2,dim=1).numpy()
            if start//a.batch_size%20==0:logging.info('encoded %d/%d in %.1fs',start+len(ix),len(texts),time.time()-started)
    assert np.isfinite(emb).all() and np.allclose(np.linalg.norm(emb,axis=1),1,atol=1e-5)
    np.save(out/'embeddings.npy',emb);dump(out/'embedding_text_index.json',texts)
    results={};distribution=[];allpred=[]
    fields=['input_config','split','pair_id','mention_i','mention_j','gold','score','topic_id','same_topic','same_subtopic','same_document','pair_generation_rule']
    with (out/'B0_ECB_SCORES.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f);writer.writerow(fields)
        for name,cfg in configs.items():
            bysplit={};cluster_trees={}
            for split in ['train','dev','test']:
                ys=[];scores=[];same_docs=[];same_subs=[];topics=defaultdict(list)
                for m in mentions:
                    if m['split']==split:topics[m['topic_id']].append(m)
                trees=[]
                for topic,ms in sorted(topics.items()):
                    x=emb[[index['query: '+m[cfg['field']]] for m in ms]];sim=np.clip(x@x.T,-1,1);np.fill_diagonal(sim,1)
                    ii,jj=np.triu_indices(len(ms),1);y=np.array([ms[i]['gold_cluster_id']==ms[j]['gold_cluster_id'] for i,j in zip(ii,jj)],dtype=np.int8)
                    s=sim[ii,jj];sd=np.array([ms[i]['document_id']==ms[j]['document_id'] for i,j in zip(ii,jj)]);ss=np.array([ms[i]['subtopic_id']==ms[j]['subtopic_id'] for i,j in zip(ii,jj)])
                    ys.append(y);scores.append(s);same_docs.append(sd);same_subs.append(ss)
                    for i,j,yy,sc,d,b in zip(ii,jj,y,s,sd,ss):writer.writerow([name,split,json.dumps([ms[i]['mention_id'],ms[j]['mention_id']],separators=(',',':')),ms[i]['mention_id'],ms[j]['mention_id'],int(yy),format(float(sc),'.9g'),topic,True,bool(b),bool(d),'ALL_UNORDERED_WITHIN_ORIGINAL_TOPIC'])
                    z=linkage(squareform(1-sim,checks=False),method='average') if len(ms)>1 else None;trees.append((ms,z))
                bysplit[split]=(np.concatenate(ys),np.concatenate(scores),np.concatenate(same_docs),np.concatenate(same_subs));cluster_trees[split]=trees
            dy,ds,_,_=bysplit['dev'];threshold,devf=select_threshold(dy,ds)
            def evaluate_clusters(split,t,save=False):
                g=[];p=[]
                for ms,z in cluster_trees[split]:
                    labs=fcluster(z,t=1-t,criterion='distance') if z is not None else np.ones(1,int)
                    g+=cluster_components(ms,[m['gold_cluster_id'] for m in ms]);p+=cluster_components(ms,labs)
                    if save:
                        allpred.extend(dict(input_config=name,split=split,mention_id=m['mention_id'],gold_cluster_id=m['gold_cluster_id'],predicted_cluster_id=f'{m["topic_id"]}:{int(l)}',threshold=float(t)) for m,l in zip(ms,labs))
                return clusters_metrics(g,p)
            grid=[round(.70+i*.025,3) for i in range(12)];scan=[dict(threshold=t,**evaluate_clusters('dev',t)) for t in grid]
            ct=max(scan,key=lambda v:(v['CoNLL_F1'],v['threshold']))['threshold']
            dump(out/(name+'_dev_decisions.json'),dict(pair_threshold=threshold,cluster_threshold=ct,dev_pair_f1=devf,cluster_grid=scan))
            results[name]={}
            for split,(y,s,sd,ss) in bysplit.items():
                mm=pair_metrics(y,s,threshold);mm['cluster']=evaluate_clusters(split,ct,save=True);mm['strata']={}
                for stratum,mask in [('positive',y==1),('negative',y==0),('same_topic_positive',y==1),('same_topic_negative',y==0),('cross_document_positive',(y==1)&~sd),('cross_document_negative',(y==0)&~sd),('same_subtopic_positive',(y==1)&ss),('same_subtopic_negative',(y==0)&ss),('different_subtopic_positive',(y==1)&~ss),('different_subtopic_negative',(y==0)&~ss)]:
                    v=s[mask];counts,edges=np.histogram(v,bins=np.linspace(-1,1,201));summary={'n':len(v),'quantiles':np.quantile(v,[0,.1,.25,.5,.75,.9,1]).tolist() if len(v) else []};mm['strata'][stratum]=summary
                    for lo,hi,n in zip(edges[:-1],edges[1:],counts):distribution.append(dict(input_config=name,split=split,stratum=stratum,left=float(lo),right=float(hi),count=int(n)))
                if (~sd).any():mm['cross_document_pair_metrics']=pair_metrics(y[~sd],s[~sd],threshold)
                results[name][split]=mm;np.savez(out/(name+'_'+split+'_raw.npz'),gold=y,score=s,same_document=sd,same_subtopic=ss)
                logging.info('%s %s pair F1 %.4f AP %.4f cluster CoNLL %.4f',name,split,mm['f1'],mm['Average_Precision'],mm['cluster']['CoNLL_F1'])
    dump(out/'B0_ECB_METRICS.json',results)
    with (out/'score_distribution.csv').open('w',newline='',encoding='utf-8') as f:
        wr=csv.DictWriter(f,fieldnames=list(distribution[0]));wr.writeheader();wr.writerows(distribution)
    (out/'cluster_predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in allpred),encoding='utf-8')
    env={'python':platform.python_version(),'torch':torch.__version__,'transformers':__import__('transformers').__version__,'numpy':np.__version__,'sklearn':__import__('sklearn').__version__,'scipy':__import__('scipy').__version__,'device':'CPU','elapsed_seconds':time.time()-started,'unique_inputs':len(texts),'truncated_inputs':int(sum(lengths>a.max_length))}
    dump(out/'environment.json',env);dump(out/'artifact_manifest.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ['artifact_manifest.json','run.log']})
    logging.info('COMPLETE all pairs preserved. %s',env)
if __name__=='__main__':main()
