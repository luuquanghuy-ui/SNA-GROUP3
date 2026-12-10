"""PA2 similarity-only graph and independent evaluation. No neighbor edges or label-based tuning."""
from pathlib import Path
import argparse, hashlib, json, platform, time
import numpy as np
import pandas as pd
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import adjusted_rand_score

N=224685
EXPECTED={'honduras_account_metadata.csv':'9b3d4e18d7887d6a8a86af40c589338abeeaeea18eea7dd2b3c77090929c069d', 'honduras_tweet_embeddings.npy':'b39f025f0ec06f43149be043cafc0dade0a27aea1bb6440129427036931bc542', 'honduras_labels.npy':'00b50086dc42438ccefce15114d1d6294b5a38a89b87b221a0cf8a8e3d6be4fd', 'best_model.pt':'219c21ca894c6ea4bcd8a4ac009f0383880892aa0df665795e0ef8f880ce7394'}
CONFIGS={'B1':(5,.90,'original',False),'B2':(5,.90,'original',True),'B3':(5,.90,'retrained',True),'S01':(5,.85,'original',True),'S02':(5,.95,'original',True),'S03':(3,.90,'original',True),'S04':(10,.90,'original',True),'R0':(5,.90,'minilm',True)}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def write_json(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def load_inputs(base):
    d=base/'e2_outputs/data'; ck=base/'e1_outputs/e1_handoff/checkpoints/best_model.pt'
    paths=[d/'honduras_account_metadata.csv',d/'honduras_tweet_embeddings.npy',d/'honduras_labels.npy',ck]
    for p in paths:
        if not p.is_file(): raise FileNotFoundError(p)
        if p.stat().st_size<1024: raise ValueError(f'File too small; check Git LFS: {p}')
    m=pd.read_csv(paths[0],dtype={'account_id':str,'split':str})
    x=np.load(paths[1],mmap_mode='r',allow_pickle=False); y=np.load(paths[2],allow_pickle=False)
    assert x.shape==(N,384) and x.dtype==np.float32 and y.shape==(N,)
    assert len(m)==N and m.account_id.str.fullmatch(r'[0-9]+').all() and m.account_id.is_unique
    assert np.array_equal(m.row_index.to_numpy(),np.arange(N))
    assert np.array_equal(y,m.label.to_numpy()) and set(y)=={0,1}
    assert m.label.value_counts().to_dict()=={1:222819,0:1866}
    assert m.split.value_counts().to_dict()=={'train':157279,'test':44938,'validation':22468}
    assert m.selected_tweet_count.between(0,5).all()
    valid=m.selected_tweet_count.to_numpy()>0
    assert valid.sum()==46824 and ((y==0)&valid).sum()==1726
    for i in range(0,N,8192):
        a=x[i:i+8192]; assert np.isfinite(a).all()
        assert np.array_equal(np.any(a!=0,axis=1),valid[i:i+8192])
    hashes={p.name:sha(p) for p in paths}
    assert hashes['best_model.pt']==EXPECTED['best_model.pt'], 'Original checkpoint hash differs from canonical E1 handoff'
    # Optional E2 config: original data hashes are checked against Phase 1 below, not inferred from row counts.
    for name,digest in EXPECTED.items():
        if digest is not None: assert hashes[name]==digest, f'Hash mismatch: {name}'
    return m,x,y,valid,ck,hashes

def extract(x,ck,device):
    state=torch.load(ck,map_location='cpu',weights_only=True)
    state=state.get('model_state_dict',state)
    mapped={}
    for key,v in state.items():
        if 'tweet_branch.' in key:
            k=key.split('tweet_branch.',1)[1].removeprefix('net.')
            if k in mapped: raise ValueError('Ambiguous tweet_branch key')
            mapped[k]=v
    net=torch.nn.Sequential(torch.nn.Linear(384,128),torch.nn.LayerNorm(128),torch.nn.GELU())
    net.load_state_dict(mapped,strict=True); net.to(device).eval()
    z=np.empty((len(x),128),np.float32)
    with torch.inference_mode():
        for i in range(0,len(x),4096):
            a=torch.from_numpy(np.array(x[i:i+4096],copy=True)).to(device)
            z[i:i+4096]=net(a).cpu().numpy()
    assert np.isfinite(z).all()
    return z

def ranked_neighbors(z,mask,max_k,device,batch=256):
    """One shared exact top-k search per cohort; stable nested prefixes. Tie order uses torch.topk on fixed backend."""
    ids=np.flatnonzero(mask); a=np.asarray(z[ids],dtype=np.float32)
    norm=np.linalg.norm(a,axis=1); assert np.isfinite(a).all() and (norm>1e-12).all(), 'Non-finite or zero representation in eligible cohort'
    t=torch.from_numpy(a/norm[:,None]).to(device); n=len(ids); k=min(max_k,n-1)
    if k<1: return ids,np.empty((n,0),int),np.empty((n,0),np.float32),0
    cols=np.empty((n,k),np.int32); vals=np.empty((n,k),np.float32); ties=0
    with torch.inference_mode():
        for i in range(0,n,batch):
            end=min(n,i+batch); s=t[i:end] @ t.T; s.clamp_(-1,1)
            s[torch.arange(end-i,device=device),torch.arange(i,end,device=device)]=-torch.inf
            v,j=torch.topk(s,min(k+1,n-1),dim=1,largest=True,sorted=True)
            if v.shape[1]>k: ties+=int((v[:,k-1]==v[:,k]).sum().item())
            v=v[:,:k].cpu().numpy(); j=j[:,:k].cpu().numpy()
            # Sort ties among returned candidates by canonical row index; boundary tie selection is backend-dependent.
            order=np.lexsort((j,-v),axis=1)
            cols[i:end]=np.take_along_axis(j,order,axis=1); vals[i:end]=np.take_along_axis(v,order,axis=1)
    return ids,cols,vals,ties

def edges_for(ranked,k,tau,n):
    ids,cols,vals,_=ranked; v=vals[:,:k]; j=cols[:,:k]; r,c=np.where(v>=tau)
    a,b=ids[r],ids[j[r,c]]; u=np.minimum(a,b); w=np.maximum(a,b)
    df=pd.DataFrame({'u':u,'v':w,'weight':v[r,c]})
    df=df.groupby(['u','v'],as_index=False,sort=True).weight.max()
    assert (df.u<df.v).all() and not df[['u','v']].duplicated().any()
    assert ((df.weight>=tau)&(df.weight<=1)).all() and (df.v<n).all()
    return df

def structural(e,y,valid):
    n=len(y); u=e.u.to_numpy(dtype=int); v=e.v.to_numpy(dtype=int); w=e.weight.to_numpy(dtype=float)
    deg=np.bincount(np.r_[u,v],minlength=n); active=deg>0; na=int(active.sum()); bad=y==0
    g=coo_matrix((np.ones(2*len(e),np.int8),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
    _,cc=connected_components(g,directed=False); lcc=int(np.bincount(cc).max()) if n else 0
    mm=~valid[u]&~valid[v]; vv=valid[u]&valid[v]; mixed=~(mm|vv)
    def div(a,b):return float(a/b) if b else None
    nvalid=int(valid.sum()); ab=int((active&bad).sum()); eligible_ab=int((active&bad&valid).sum())
    ev=int(vv.sum())
    return {'nodes':n,'edges':len(e),'density_all':div(2*len(e),n*(n-1)), 'active_nodes':na,'isolates':n-na,'isolate_ratio_all':div(n-na,n),'lcc':lcc,
      'eligible_nodes':nvalid,'active_eligible_nodes':int((active&valid).sum()),'isolate_ratio_eligible':div((~active&valid).sum(),nvalid),'eligible_induced_edges':ev,'eligible_induced_density':div(2*ev,nvalid*(nvalid-1)),
      'bad_all':int(bad.sum()),'bad_eligible':int((bad&valid).sum()),'active_bad':ab,'active_bad_eligible':eligible_ab,'bad_coverage_all':div(ab,bad.sum()),'bad_coverage_eligible':div(eligible_ab,(bad&valid).sum()),
      'edges_valid_valid':ev,'edges_missing_missing':int(mm.sum()),'edges_mixed':int(mixed.sum()),'weight_sum':float(w.sum())},active

def modularity_independent(e,c,weighted):
    if not len(e):return None
    u=e.u.to_numpy(dtype=int); v=e.v.to_numpy(dtype=int); w=e.weight.to_numpy(dtype=float) if weighted else np.ones(len(e))
    assert (c[u]>=0).all() and (c[v]>=0).all(); m=w.sum(); degree=np.bincount(np.r_[u,v],weights=np.r_[w,w],minlength=len(c)); act=c>=0
    vol=np.bincount(c[act],weights=degree[act]); inner=w[c[u]==c[v]].sum()
    return float(inner/m-np.sum((vol/(2*m))**2))

def partition(e,n,active):
    import igraph as ig
    import leidenalg as la
    ids=np.flatnonzero(active); c=np.full(n,-1,np.int32)
    if not len(ids):return c,None,None
    remap=np.full(n,-1,np.int32); remap[ids]=np.arange(len(ids)); pairs=np.column_stack([remap[e.u.to_numpy()],remap[e.v.to_numpy()]])
    g=ig.Graph(n=len(ids),edges=pairs.tolist(),directed=False);g.es['weight']=e.weight.astype(float).tolist()
    p=la.find_partition(g,la.RBConfigurationVertexPartition,weights='weight',resolution_parameter=1.0,seed=42,n_iterations=-1)
    c[ids]=np.array(p.membership,dtype=np.int32)
    qw=float(g.modularity(p.membership,weights='weight'));qu=float(g.modularity(p.membership))
    assert np.isclose(qw,modularity_independent(e,c,True),atol=1e-9) and np.isclose(qu,modularity_independent(e,c,False),atol=1e-9)
    return c,qw,qu

def profiles(c,y,valid):
    d=pd.DataFrame({'community_id':c,'bad':y==0,'valid':valid}); d=d[d.community_id>=0].copy();d['valid_bad']=d.bad&d.valid
    a=d.groupby('community_id').agg(size=('bad','size'),bad_count=('bad','sum'),eligible_members=('valid','sum'),eligible_bad=('valid_bad','sum')).reset_index()
    a['good_count']=a['size']-a.bad_count; a['bad_ratio']=a.bad_count/a['size'];a['bad_coverage_all']=a.bad_count/(y==0).sum();a['bad_coverage_eligible']=a.eligible_bad/((y==0)&valid).sum();a['bad_enrichment_all']=a.bad_ratio/((y==0).mean());a['bad_ratio_eligible']=a.eligible_bad/a.eligible_members.replace(0,np.nan);a['bad_enrichment_eligible']=a.bad_ratio_eligible/((y[valid]==0).mean())
    assert a['size'].sum()==(c>=0).sum()
    return a

def compare(a,b,valid):
    aa=a>=0;bb=b>=0; both=aa&bb;union=aa|bb
    def singleton(c):
        z=c.copy().astype(np.int64); z[z<0]=len(c)+np.flatnonzero(z<0);return z
    return {'active_common':int(both.sum()),'active_union':int(union.sum()),'active_only_ref':int((aa&~bb).sum()),'active_only_other':int((bb&~aa).sum()),'active_jaccard':float(both.sum()/union.sum()) if union.any() else None,'ari_active_common':float(adjusted_rand_score(a[both],b[both])) if both.sum()>=2 else None,'ari_all_singletons':float(adjusted_rand_score(singleton(a),singleton(b))), 'ari_eligible_singletons':float(adjusted_rand_score(singleton(a)[valid],singleton(b)[valid]))}

def run(base,out,device='auto',batch=256,run_b1=False,retrained=None,raw_baseline=False,structure_only=False):
    base=Path(base);out=Path(out)
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'Choose a new output directory to prevent stale results: {out}')
    out.mkdir(parents=True,exist_ok=True)
    if not structure_only:
        import igraph as ig, leidenalg as la
    device='cuda' if device=='auto' and torch.cuda.is_available() else ('cpu' if device=='auto' else device)
    torch.set_num_threads(min(4,torch.get_num_threads()));torch.manual_seed(42);torch.set_float32_matmul_precision('highest')
    if torch.cuda.is_available(): torch.backends.cuda.matmul.allow_tf32=False
    m,x,y,valid,ck,hashes=load_inputs(base);print('Input validation PASS',flush=True)
    z=extract(x,ck,device); old=base/'e3_outputs/representations/honduras_tweet_branch_128d.npy'; delta=None
    if old.is_file() and old.stat().st_size>1024:
        prev=np.load(old,mmap_mode='r');assert prev.shape==z.shape;delta=float(np.max(np.abs(z-prev)))
    audit={'hashes':hashes,'representation_recomputed':True,'max_abs_diff_vs_saved_representation':delta,'missing_identical':bool(np.all(z[~valid]==z[~valid][0])),'device':device,'torch':torch.__version__,'numpy':np.__version__,'python':platform.python_version(),'missing_count':int((~valid).sum()),'eligible_count':int(valid.sum()),'graph_a':'EXCLUDED: no validated interaction edges; neighbor not authorized','structure_only':structure_only}
    if not structure_only:
        import importlib.metadata as im
        audit['igraph']=im.version('igraph');audit['leidenalg']=im.version('leidenalg')
    write_json(out/'input_audit.json',audit)
    rows=[];assign={};edge_keys={};run_ids=['B2','S01','S02','S03','S04']
    ranked=ranked_neighbors(z,valid,10,device,batch);print('Shared eligible top-10 ready',flush=True)
    if raw_baseline:run_ids.append('R0')
    if run_b1:run_ids.append('B1')
    if retrained is not None and Path(retrained).is_file():run_ids.append('B3')
    else:rows.append({'config':'B3','status':'BLOCKED_MISSING_RETRAINED_E1'})
    if not run_b1:rows.append({'config':'B1','status':'HISTORICAL_ONLY_NOT_RERUN'})
    for name in run_ids:
        k,tau,which,filtered=CONFIGS[name];start=time.time(); rd=out/'runs'/name;rd.mkdir(parents=True,exist_ok=True)
        digest=hashes['best_model.pt']; source='E1 tweet_branch 128d'
        if name=='B1': r=ranked_neighbors(z,np.ones(len(y),bool),10,device,batch)
        elif name=='B3':
            digest=sha(retrained)
            if digest==hashes['best_model.pt']:
                rows.append({'config':name,'status':'BLOCKED_SAME_CHECKPOINT'});continue
            zz=extract(x,Path(retrained),device);assert not np.array_equal(z,zz),'Retrained representation identical to original';r=ranked_neighbors(zz,valid,10,device,batch)
        elif name=='R0':r=ranked_neighbors(x,valid,10,device,batch);digest=None;source='MiniLM 384d (optional raw representation baseline)'
        else:r=ranked
        e=edges_for(r,k,tau,len(y)); metrics,active=structural(e,y,valid)
        if name in ('B2','S01','S02','S03','S04'):
            edge_keys[name]=set((e.u.to_numpy(dtype=np.int64)*len(y)+e.v.to_numpy(dtype=np.int64)).tolist())
        if filtered:assert metrics['edges_missing_missing']==metrics['edges_mixed']==0
        config={'config':name,'checkpoint_kind':which,'checkpoint_sha256':digest,'representation':source,'filter_missing_before_search':filtered,'node_universe':len(y),'top_k':k,'threshold':tau,'ranked_max_k':10,'tie_boundary_rows_top10':r[3],'tie_policy':'torch.topk fixed backend, shared top10; ties within returned candidates sorted by row index','device':device,'weight':'raw cosine, max undirected union','leiden_resolution':1.0,'leiden_seed':42,'leiden_iterations':-1,'input_hashes':hashes,'graph_fusion':False}
        write_json(rd/'run_config.json',config)
        # Keep ID text (no float cast), edges are stored by account ID.
        ids=m.account_id.to_numpy();pd.DataFrame({'source':ids[e.u.to_numpy(dtype=int)],'target':ids[e.v.to_numpy(dtype=int)],'weight':e.weight}).to_csv(rd/'edges.csv',index=False)
        if structure_only:status='STRUCTURE_ONLY_NO_LEIDEN'
        else:
            c,qw,qu=partition(e,len(y),active);assert np.array_equal(c>=0,active)
            p=profiles(c,y,valid);assert p.bad_count.sum()==metrics['active_bad']
            metrics.update({'communities':len(p),'largest_community':int(p['size'].max()) if len(p) else 0,'weighted_modularity':qw,'unweighted_modularity':qu})
            pd.DataFrame({'account_id':ids,'community_id':c}).to_csv(rd/'community_assignments.csv',index=False);p.to_csv(rd/'community_metrics.csv',index=False);assign[name]=c;status='PASS'
        metrics.update({'config':name,'status':status,'runtime_sec':round(time.time()-start,3)})
        write_json(rd/'graph_metrics.json',metrics);rows.append(metrics);print(name,status,metrics['edges'],metrics['active_nodes'],flush=True)
        if name not in ('B2','S01','S02','S03','S04'):del r
        # Do not compare partial or stale assignments from previous runs.
        pd.DataFrame(rows).to_csv(out/'graph_metrics.csv',index=False)
    nested_checks={'S02_subset_B2':edge_keys['S02']<=edge_keys['B2'],'B2_subset_S01':edge_keys['B2']<=edge_keys['S01'],'S03_subset_B2':edge_keys['S03']<=edge_keys['B2'],'B2_subset_S04':edge_keys['B2']<=edge_keys['S04']}
    assert all(nested_checks.values()), 'Sensitivity edge-set nesting failed'
    aris=[]
    for other in ['B1','B3','S01','S02','S03','S04','R0']:
        if other not in run_ids and other=='R0':continue
        aris.append({'reference':'B2','other':other,'status':'PASS',**compare(assign['B2'],assign[other],valid)} if 'B2' in assign and other in assign else {'reference':'B2','other':other,'status':'NOT_AVAILABLE'})
    pd.DataFrame(aris).to_csv(out/'ari_comparison.csv',index=False);pd.DataFrame(rows).to_csv(out/'graph_metrics.csv',index=False)
    write_json(out/'validation_report.json',{'status':'PARTIAL_STRUCTURE_ONLY' if structure_only else 'PASS_EXECUTED_CONFIGS_WITH_EXPLICIT_SKIPS','edge_nesting_checks':nested_checks,'config_status':{r['config']:r['status'] for r in rows},'no_neighbor_or_lambda':True,'label_usage':'post-hoc metrics only','B1_note':'historical full unfiltered case optional; different backend cannot isolate missing effect','B3_note':'requires genuine distinct E1 retrained checkpoint, never fallback'})
    return pd.DataFrame(rows),pd.DataFrame(aris)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--out',required=True);p.add_argument('--device',default='auto',choices=['auto','cpu','cuda']);p.add_argument('--batch',type=int,default=256);p.add_argument('--run-b1',action='store_true');p.add_argument('--retrained');p.add_argument('--raw-baseline',action='store_true');p.add_argument('--structure-only',action='store_true');a=p.parse_args();run(a.base,a.out,a.device,a.batch,a.run_b1,a.retrained,a.raw_baseline,a.structure_only)
