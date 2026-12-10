"""Small synthetic checks. Not Honduras data; actual Leiden smoke test requires igraph/leidenalg."""
import numpy as np
import pandas as pd
from pa2_similarity import ranked_neighbors,edges_for,structural,modularity_independent,profiles,compare,partition

def test_core():
    x=np.array([[1,0],[1,0],[.8,.6],[0,1],[0,1]],dtype=np.float32)
    valid=np.array([1,1,1,0,0],dtype=bool); y=np.array([0,1,1,1,0])
    r=ranked_neighbors(x,valid,2,'cpu',2)
    e=edges_for(r,1,.95,5)
    assert list(zip(e.u,e.v))==[(0,1)]
    a,active=structural(e,y,valid);assert a['active_nodes']==2 and a['isolates']==3 and a['edges_missing_missing']==0 and a['edges_mixed']==0
    assert a['bad_coverage_all']==.5 and a['bad_coverage_eligible']==1
    e=pd.DataFrame({'u':[0,2],'v':[1,3],'weight':[3.,1.]});c=np.array([0,0,1,1,-1])
    assert np.isclose(modularity_independent(e,c,True),.375)
    assert np.isclose(modularity_independent(e,c,False),.5)
    assert compare(c,np.array([2,2,0,0,-1]),valid)['ari_all_singletons']==1
    assert compare(c,np.array([0,0,-1,-1,-1]),valid)['active_common']==2
    assert profiles(c,y,valid)['size'].sum()==4
    print('PASS: core synthetic tests (edge filtering, metrics, modularity formula, ARI, profiles)')

def test_leiden():
    e=pd.DataFrame({'u':[0,2],'v':[1,3],'weight':[3.,1.]}); active=np.array([1,1,1,1,0],dtype=bool)
    c,qw,qu=partition(e,5,active)
    assert c[0]==c[1] and c[2]==c[3] and c[0]!=c[2] and c[4]==-1
    assert np.isclose(qw,.375) and np.isclose(qu,.5)
    print('PASS: Leiden synthetic smoke test')

if __name__=='__main__':
    test_core();test_leiden()
