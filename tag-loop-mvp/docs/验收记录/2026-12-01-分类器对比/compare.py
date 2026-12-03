import csv,json,re,sys,time,os,statistics,collections,platform
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
sys.path.insert(0,str(Path.cwd()))
from src.app import build_pipeline,enrich_metadata_features,choose_prediction
from src.online_learning import OnlineTextLearner
from src.bge_adapter import HTTPBGEAdapter
from src.services.bge_service import BGEAdapterService
ROOT=Path.cwd(); OUT=Path(__file__).parent
LABELS=['L1 公开','L2 内部','L3 敏感','L4 核心']; LEVEL={l:i+1 for i,l in enumerate(LABELS)}
base=ROOT/'examples/manual_20261116'
def readcsv(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def template(t):return re.sub(r'\d+','<N>',re.sub(r'记录编号\s*[^。]+。','',t)).strip()
training=readcsv(base/'training.csv');review=readcsv(base/'review.csv')
truth=json.loads((base/'manifest.json').read_text(encoding='utf-8'))['ground_truth']
for r in review:r['label']=truth[r['external_id']]
holdout=[]
for filename in ['sample_training.json','sample_long_training.json']:
 for i,r in enumerate(json.loads((ROOT/'examples/seed'/filename).read_text(encoding='utf-8'))):
  holdout.append({**r,'external_id':filename+':'+str(i+1)})
trainkeys={template(r['text']) for r in training};holdkeys={template(r['text']) for r in holdout}
assert not trainkeys&holdkeys and len(holdkeys)==len(holdout)
audit={'training_rows':len(training),'training_templates':len(trainkeys),'review_rows':len(review),'review_templates':len({template(r['text']) for r in review}),'overlapping_review_templates':len(trainkeys&{template(r['text']) for r in review}),'holdout_rows':len(holdout),'holdout_templates':len(holdkeys),'holdout_template_overlap':0,'training_labels':dict(collections.Counter(r['label'] for r in training)),'holdout_labels':dict(collections.Counter(r['label'] for r in holdout))}
bge=HTTPBGEAdapter('http://127.0.0.1:4282'); health=bge.health();assert health, 'BGE service unavailable'
print('AUDIT',json.dumps(audit,ensure_ascii=False),flush=True);print('BGE',json.dumps(health,ensure_ascii=False),flush=True)
texts=list(dict.fromkeys(r['text'] for r in training+review+holdout));vectors={}
t=time.perf_counter()
for start in range(0,len(texts),64):
 batch=texts[start:start+64];arr=bge.embed_texts(batch)
 vectors.update(zip(batch,arr));print('EMBED',min(start+64,len(texts)),'/',len(texts),flush=True)
embedding_seconds=time.perf_counter()-t
all_rows=[];results={};trained={}
def fit(rows,name):
 tx=[r['text'] for r in rows];y=[r['label'] for r in rows];times={}
 t=time.perf_counter();tfidf=build_pipeline(calibrated=True);tfidf.fit([enrich_metadata_features(x) for x in tx],y);times['tfidf']=time.perf_counter()-t
 t=time.perf_counter();online=OnlineTextLearner(OUT/name/'online.joblib');online.fit_batch(list(zip(tx,y)),LABELS);times['online']=time.perf_counter()-t
 t=time.perf_counter();head=BGEAdapterService._fit_head(None,np.asarray([vectors[x] for x in tx]),y);times['bge_head']=time.perf_counter()-t
 return {'tfidf':tfidf,'online':online,'bge_head':head},times

def probabilities(model,method,rows):
 tx=[r['text'] for r in rows]
 if method=='tfidf':return list(model.classes_),model.predict_proba([enrich_metadata_features(x) for x in tx])
 if method=='online':return list(model.classifier.classes_),model.classifier.predict_proba(model._vectorizer().transform(tx))
 return list(model.classes_),model.predict_proba(np.asarray([vectors[x] for x in tx]))

def evaluate(models,rows,split,fold=None):
 summary={}
 for method,model in models.items():
  classes,ps=probabilities(model,method,rows);preds=[];abstain=0
  for row,pr in zip(rows,ps):
   pred=choose_prediction(classes,pr)[0] if method=='tfidf' else str(classes[int(np.argmax(pr))])
   ranked=sorted(pr,reverse=True);low=float(ranked[0])<.55 or float(ranked[0]-ranked[1])<.08
   abstain+=low;preds.append(pred)
   all_rows.append({'split':split,'fold':fold or '', 'method':method,'external_id':row.get('external_id',''), 'text':row['text'],'truth':row['label'],'prediction':pred,'confidence':float(max(pr)),'low_confidence':low})
  high=[i for i,r in enumerate(rows) if LEVEL[r['label']]>=3]
  summary[method]={'total':len(rows),'incorrect':sum(p!=r['label'] for p,r in zip(preds,rows)),'high_risk_total':len(high),'high_risk_missed_to_low':sum(LEVEL[preds[i]]<3 for i in high),'high_risk_undergraded':sum(LEVEL[preds[i]]<LEVEL[rows[i]['label']] for i in high),'core_total':sum(r['label']==LABELS[3] for r in rows),'core_undergraded':sum(r['label']==LABELS[3] and LEVEL[p]<4 for r,p in zip(rows,preds)),'low_confidence_055_margin008':abstain,'confusion':confusion_matrix([r['label'] for r in rows],preds,labels=LABELS).tolist()}
 return summary
models,fit_times=fit(training,'full');trained=models
results['template_overlapping_1000']=evaluate(models,review,'template_overlapping_1000')
results['independent_existing_56']=evaluate(models,holdout,'independent_existing_56')
print('HOLDOUT',json.dumps(results['independent_existing_56'],ensure_ascii=False),flush=True)
groups=np.asarray([template(r['text']) for r in training]);ys=np.asarray([r['label'] for r in training]);fold_results=[]
for i,(trainidx,testidx) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42).split(np.zeros(len(training)),ys,groups),1):
 testgroups=set(groups[testidx]);subset=[r for r in review if template(r['text']) in testgroups]
 subset_train=[training[int(j)] for j in trainidx];assert not {template(r['text']) for r in subset_train}&testgroups
 foldmodels,_=fit(subset_train,'fold-'+str(i));fold_results.append(evaluate(foldmodels,subset,'grouped_5fold',i));print('FOLD',i,'train',len(subset_train),'test',len(subset),'metrics',json.dumps(fold_results[-1],ensure_ascii=False),flush=True)
results['grouped_5fold']={}
for method in models:
 sums={key:sum(r[method][key] for r in fold_results) for key in ['total','incorrect','high_risk_total','high_risk_missed_to_low','high_risk_undergraded','core_total','core_undergraded','low_confidence_055_margin008']}
 sums['confusion']=np.sum([r[method]['confusion'] for r in fold_results],axis=0).tolist();results['grouped_5fold'][method]=sums
print('TIMING START',flush=True)
latency={m:[] for m in models}
def single(method,text):
 model=models[method]
 if method=='tfidf':
  p=model.predict_proba([enrich_metadata_features(text)])[0];return choose_prediction(model.classes_,p)[0]
 if method=='online':return model.predict(text)['label']
 vec=bge.embed_texts([text]);p=model.predict_proba(vec)[0];return str(model.classes_[int(np.argmax(p))])
for method in models:single(method,holdout[0]['text'])
for repeat in range(3):
 methods=list(models);methods=methods[repeat:]+methods[:repeat]
 for row in holdout:
  for method in methods:
   t=time.perf_counter();single(method,row['text']);latency[method].append((time.perf_counter()-t)*1000)
 print('TIMING ROUND',repeat+1,flush=True)
latencies={method:{'calls':len(values),'median_ms':statistics.median(values),'mean_ms':statistics.mean(values),'p95_ms':float(np.percentile(values,95)),'sum_ms':sum(values)} for method,values in latency.items()}
report={'audit':audit,'bge_health':health,'environment':{'python':platform.python_version(),'baseline_device':'CPU','numpy':np.__version__},'metrics':results,'fit_seconds_excluding_embedding':fit_times,'all_unique_embedding_seconds':embedding_seconds,'unique_embedded_texts':len(texts),'latency_warm_single':latencies,'notes':['Independent set consists only of existing seed labeled samples. They are synthetic labels, not a company acceptance dataset.','Group split removes record IDs and replaces digits for grouping only. Model inputs retain original text. All templates are disjoint between train and test in each fold.','Incorrect counts are model/truth disagreements requiring a label correction if the stored truth is used. Actual human time was not measured.','No policy rules, risk fusion, JEV or Qwen are used in this classifier-only comparison. TF-IDF uses its existing choose_prediction risk threshold.','BGE is the existing frozen BGE-base-zh-v1.5 encoder with the repository calibrated logistic head, no fine-tuning or writing deployed domains.','Single-item BGE timing includes embedding HTTP round trip and local classification head; cached embedding scoring is not used for latency. All timing is warm, excludes service startup.','The same 400 training rows are used for the primary models. Online model uses repository fit_batch (one partial_fit) without retuning.']}
(OUT/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
with (OUT/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(all_rows[0]));writer.writeheader();writer.writerows(all_rows)
print('RESULT',json.dumps(report,ensure_ascii=False),flush=True)
