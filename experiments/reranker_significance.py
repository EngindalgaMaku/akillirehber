import pandas as pd, numpy as np
from scipy import stats
d=pd.read_csv(__import__("pathlib").Path(__file__).resolve().parent/"results"/"semantic_similarity_results.csv")
d=d[d.llm_model_used=='zai/glm-4.7']
E=d.embedding_model_used
cfg={
 ('Voyage',False): d[(E=='voyage/voyage-4-large')&(d.reranker_used==False)&(d.search_alpha==0.5)&(d.search_top_k==5)],
 ('Voyage',True):  d[(E=='voyage/voyage-4-large')&(d.reranker_used==True)&(d.search_alpha==0.5)&(d.group_name.str.startswith('batch_2026-02-16'))],
 ('OpenAI',False): d[(E=='openai/text-embedding-3-small')&(d.reranker_used==False)],
 ('OpenAI',True):  d[(E=='openai/text-embedding-3-small')&(d.reranker_used==True)],
 ('Jina',False):   d[(E=='jina/jina-embeddings-v3')&(d.reranker_used==False)],
 ('Jina',True):    d[(E=='jina/jina-embeddings-v3')&(d.reranker_used==True)],
}
M={'ROUGE-1':'rouge1','ROUGE-2':'rouge2','ROUGE-L':'rougel','BERTScore F1':'original_bertscore_f1'}
print("== Tablo 6 yeniden üretimi (koşu ortalamalarının ortalaması, ± koşular arası SD)")
for k,x in cfg.items():
    runs=x.groupby('group_name')[list(M.values())+['latency_ms']].mean()
    print(k, 'koşu=',len(runs), 'α=',sorted(x.search_alpha.unique()), 'topk=',sorted(x.search_top_k.unique()),
          ' | '.join(f"{n} {runs[c].mean()*100:.2f}±{runs[c].std()*100:.2f}" for n,c in M.items()),
          f"| süre {runs.latency_ms.mean()/1000:.2f}±{runs.latency_ms.std()/1000:.2f}s")
rows=[]
for m in ['Voyage','OpenAI','Jina']:
    a=cfg[(m,False)]; b=cfg[(m,True)]
    for n,c in M.items():
        qa=a.groupby('question')[c].mean(); qb=b.groupby('question')[c].mean()
        q=qa.index.intersection(qb.index); da=qa[q]; db=qb[q]; diff=(db-da)
        w=stats.wilcoxon(db,da)
        # rank-biserial
        r=diff[diff!=0]; rk=stats.rankdata(r.abs()); rb=(rk[r>0].sum()-rk[r<0].sum())/rk.sum()
        # run-level welch
        ra=a.groupby('group_name')[c].mean(); rb_=b.groupby('group_name')[c].mean()
        t=stats.ttest_ind(rb_,ra,equal_var=False)
        rng=np.random.default_rng(0); bs=[rng.choice(diff.values,len(diff)).mean() for _ in range(5000)]
        rows.append(dict(model=m,metric=n,nq=len(q),delta=diff.mean()*100,ci_lo=np.percentile(bs,2.5)*100,ci_hi=np.percentile(bs,97.5)*100,
                         p_wilcoxon=w.pvalue,r_rb=rb,p_welch_runs=t.pvalue))
R=pd.DataFrame(rows)
# Holm across 12 Wilcoxon tests
p=R.p_wilcoxon.values; o=np.argsort(p); adj=np.empty_like(p); run=0
for i,j in enumerate(o): run=max(run,(len(p)-i)*p[j]); adj[j]=min(1,run)
R['p_holm']=adj
pd.set_option('display.width',250)
print(R.round(4).to_string())
R.to_csv(__import__("pathlib").Path(__file__).resolve().parent/"results"/"reranker_stats.csv",index=False)
