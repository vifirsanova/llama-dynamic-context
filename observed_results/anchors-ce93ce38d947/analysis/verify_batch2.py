#!/usr/bin/env python3
"""Verify user-exported anchors artifacts; no model/Runtime/GPU execution or experiment edits.

Reads byte-preserved source_batch2.zip. Builds only a C++ deterministic metadata checker
from the delivered parser/store/scorer functions, then compares report/events/artifacts.
Generated caches and executables stay outside persisted scientific output directories.
"""
from pathlib import Path
from collections import Counter,defaultdict
from html.parser import HTMLParser
import csv,hashlib,io,json,math,subprocess,sys,zipfile

HERE=Path(__file__).resolve().parent
D=HERE.parent
R=HERE.parents[2]
W=R/'.cache/anchors-batch2-analysis'
W.mkdir(parents=True,exist_ok=True)
FP='ce93ce38d947ed02d137f9541d3f374e14bf9398d9ea267b973e49b81d6ad78b'
SMOL='smollm2-135m-q4';QWEN='qwen25-05b-q4'
NAMES=['c.txt','c-2.txt','c-3.txt','c-4.txt','combined.txt']
sha=lambda x:hashlib.sha256(x).hexdigest()
compact=lambda x:json.dumps(x,ensure_ascii=False,separators=(',',':'))

def dump(name,x):
 (D/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csvout(name,fields,rows):
 with (D/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
def close(a,b,tol=1e-11):
 return (a is None and b is None) or (a is not None and b is not None and abs(a-b)<=tol)

with zipfile.ZipFile(D/'source_batch2.zip') as z:
 source={name:z.read(name) for name in z.namelist()}
manifest=json.loads((D/'batch2_sources.json').read_text())
assert sha((D/'source_batch2.zip').read_bytes())==manifest['archive_sha256']
assert set(source)=={x['name'] for x in manifest['source_files']}
for f in manifest['source_files']:
 assert len(source[f['name']])==f['bytes'] and sha(source[f['name']])==f['sha256']
summary=json.loads(source['summary.json']);assert summary['fingerprint']==FP
inp=W/'input';inp.mkdir(exist_ok=True)
for name in NAMES+['summary.json']:(inp/name).write_bytes(source[name])
subprocess.run([sys.executable,str(HERE/'build_metadata_check.py')],check=True)
with (W/'checked_payloads.jsonl').open('w') as out:
 subprocess.run([str(W/'metadata_check'),str(R/'contextlab_cpp/data/memory_cases.jsonl'),str(inp/'summary.json'),*[str(inp/name) for name in NAMES]],stdout=out,check=True)
records=[json.loads(line) for line in (W/'checked_payloads.jsonl').read_text().splitlines()]
assert len(records)==200
checks=defaultdict(lambda:{'passed':0,'checked':0});python_hash_ok=0
for x in records:
 x['payload']=json.loads(x['canonical_payload'])
 for key,value in x['checks'].items():
  checks[key]['checked']+=1;checks[key]['passed']+=bool(value)
  assert value,(x['source'],x['index'],key)
 assert sha(x['canonical_payload'].encode())==x['declared_sha256']
 python_hash_ok+=1
by_kind=defaultdict(list)
for x in records:by_kind[x['payload']['kind']].append(x)
raw=[x['payload'] for x in by_kind['extractor_generation']]
stores=[x['payload'] for x in by_kind['anchor_store']]
answers=[x['payload'] for x in by_kind['anchor_answer']]
raw_by={p['key']:p for p in raw};store_by={p['key']:p for p in stores}
assert (len(raw),len(stores),len(answers))==(40,32,128)
model_config=json.loads((R/'contextlab_cpp/configs/anchors.json').read_text())
pinned={p['id']:p['sha256'] for p in model_config['models']}
assert all(p['model_sha256']==pinned[p['model']] for p in raw)
checks['raw_model_id_sha256_metadata_matches_shipped_config']={'passed':len(raw),'checked':len(raw)}
cases=[json.loads(x) for x in (R/'contextlab_cpp/data/memory_cases.jsonl').read_text().splitlines()]
case_by={c['id']:c for c in cases}
texts={m['content'] for c in cases for m in c['history'] if m['role']=='user'}
assert {(p['model'],p['seed'],p['input']['content']) for p in raw}=={(m,17,t) for m in (SMOL,QWEN) for t in texts}
assert {(p['extractor'],p['seed'],p['case_id']) for p in stores}=={(m,17,c['id']) for m in (SMOL,QWEN) for c in cases}
planned={(c['answerer'],c['id']):c for c in summary['plan']['conditions']}
answer_by={(p['condition']['answerer'],p['condition']['id'],p['case_id'],p['seed']):p for p in answers}
assert len(answer_by)==128
assert set(answer_by)=={(m,c,cid,17) for m,c in planned for cid in case_by}
assert all(p['condition']==planned[p['condition']['answerer'],p['condition']['id']] for p in answers)
assert summary['completed']=={'unique_extractor_generations':40,'store_snapshots':32,'answer_rows':128}
assert summary['all_expected_outputs_present'] and summary['run_status']=='complete'

# Reconcile the prior manual transcription without overwriting its original event records.
events=[json.loads(x) for x in (D/'answer_flags_from_events.jsonl').read_text().splitlines()]
for e in events:
 p=answer_by[e['answerer'],e['condition'],e['case_id'],e['seed']]
 assert e['success']==p['metrics']['lexical_success']
 assert (e['group'],e['category'])==(p['group'],p['category'])
exevents=[json.loads(x) for x in (D/'extraction_flags_from_events.jsonl').read_text().splitlines()]
for e in exevents:
 p=raw_by[e['key']]
 assert e['model']==p['model'] and e['schema_valid']==p['parse']['schema_valid']
 assert close(e['seconds'],p['wall_seconds']) and e['source_text_reconstructed_by_cache_key']==p['input']['content']
prior=json.loads((D/'derived_metrics.json').read_text())
native_conditions={(v['condition']['answerer'],v['condition']['id']):v for v in summary['quality']['conditions']}
for p in prior['conditions']:
 n=native_conditions[p['answerer'],p['condition']]
 assert n['rows']==p['n_rows']==16 and n['groups']==p['group_macro']['n']==14
 assert close(p['row_micro'],n['lexical_success_row_micro'])
 for k in ['n','mean','ci_low','ci_high']:assert close(p['group_macro'][k],n['lexical_success_group_macro'][k])
 native_rows=[v for v in answers if (v['condition']['answerer'],v['condition']['id'])==(p['answerer'],p['condition'])]
 assert sum(v['metrics']['lexical_success'] for v in native_rows)==p['passed']
 for k,field in [('mean_answer_stage_seconds','answer_stage_seconds'),('mean_logical_llm_extraction_seconds','logical_llm_extraction_seconds'),('mean_logical_end_to_end_seconds','logical_end_to_end_seconds')]:
  assert close(n['cost'][k],sum(v['trace'][field] for v in native_rows)/len(native_rows))
 for key in ['update_correct','abstention_correct']:
  vals=[v['metrics'][key] for v in native_rows if v['metrics'][key] is not None]
  assert n[key]['n']==len(vals) and close(n[key]['mean'],sum(vals)/len(vals))
 irrelevant=[v for v in native_rows if v['category']=='irrelevant']
 assert n['false_personalization']['n']==len(irrelevant) and close(n['false_personalization']['mean'],sum(v['metrics']['false_personalization'] for v in irrelevant)/len(irrelevant))
# Native report stores all six pairwise contrasts per answerer; previous analysis stored five.
pairs={(v['answerer'],v['left'],v['right']):v for v in summary['quality']['paired_comparisons']}
for p in prior['paired_comparisons']:
 key=(p['answerer'],p['left'],p['right']);reversed_key=(p['answerer'],p['right'],p['left'])
 reverse=key not in pairs;n=pairs[reversed_key if reverse else key]['paired_group_macro_delta'];a=p['paired_group_macro_delta']
 assert a['n']==n['n']
 assert close(a['mean'],-n['mean'] if reverse else n['mean'])
 assert close(a['ci_low'],-n['ci_high'] if reverse else n['ci_low'])
 assert close(a['ci_high'],-n['ci_low'] if reverse else n['ci_high'])

native_csv=list(csv.DictReader(io.StringIO(source['conditions.csv'].decode())))
assert len(native_csv)==8
for p in native_csv:
 n=native_conditions[p['answerer'],p['condition']]
 assert int(p['rows'])==n['rows'] and int(p['groups'])==n['groups']
 for col,actual in [('lexical_group_macro',n['lexical_success_group_macro']['mean']),('ci_low',n['lexical_success_group_macro']['ci_low']),('ci_high',n['lexical_success_group_macro']['ci_high']),('answer_stage_s',n['cost']['mean_answer_stage_seconds']),('logical_extraction_s',n['cost']['mean_logical_llm_extraction_seconds']),('logical_end_to_end_s',n['cost']['mean_logical_end_to_end_seconds'])]:assert close(float(p[col]),actual,0.50001e-6)
class PreParser(HTMLParser):
 def __init__(self):super().__init__(convert_charrefs=True);self.inside=False;self.buf=[];self.pre=[]
 def handle_starttag(self,tag,attrs):
  if tag=='pre':self.inside=True;self.buf=[]
 def handle_endtag(self,tag):
  if tag=='pre' and self.inside:self.pre.append(''.join(self.buf));self.inside=False
 def handle_data(self,data):
  if self.inside:self.buf.append(data)
h=PreParser();h.feed(source['index.html'].decode());htmlrows=[]
for pre in h.pre:
 try:p=json.loads(pre)
 except json.JSONDecodeError:continue
 if p.get('kind')=='anchor_answer':htmlrows.append(p)
assert len(htmlrows)==128
for p in htmlrows:assert p==answer_by[p['condition']['answerer'],p['condition']['id'],p['case_id'],p['seed']]

occ=Counter();accepted_unique=set();rejected_unique={};logical_reasons=Counter()
for p in stores:
 for s in p['sources']:
  key=s['raw_key'];occ[key]+=1;rp=raw_by[key]['parse']['candidates'];v=s['validation']
  for a in v['added']:
   matches=[i for i,c in enumerate(rp) if (c['key'],c['value'],c['quote'])==(a['key'],a['value'],a['source_text'])]
   assert len(matches)==1;accepted_unique.add((key,matches[0]))
  for a in v['rejected']:
   logical_reasons[a['reason']]+=1;k=(key,a['proposal_index'])
   assert k not in rejected_unique or rejected_unique[k]==a['reason'];rejected_unique[k]=a['reason']
assert not (accepted_unique & set(rejected_unique))

extractors=[];excsv=[];storecsv=[]
for model in (SMOL,QWEN):
 rr=[p for p in raw if p['model']==model];ss=[p for p in stores if p['extractor']==model]
 keys={p['key'] for p in rr};allanchors=[a for p in ss for a in p['store']['anchors']];active=[a for a in allanchors if a['status']=='active']
 matched=sum(p['metrics']['matched'] for p in ss);gold=sum(p['metrics']['gold_active_facts'] for p in ss)
 added=sum(len(s['validation']['added']) for p in ss for s in p['sources']);rejected=sum(len(s['validation']['rejected']) for p in ss for s in p['sources'])
 x={'model':model,'unique_generations':len(rr),'json_valid':sum(p['parse']['json_valid'] for p in rr),'schema_valid':sum(p['parse']['schema_valid'] for p in rr),'generation_limit_hits':sum(p['hit_generation_limit'] for p in rr),'unique_candidate_proposals':sum(len(p['parse']['candidates']) for p in rr),'unique_proposals_accepted':sum(k[0] in keys for k in accepted_unique),'unique_proposals_rejected':sum(k[0] in keys for k in rejected_unique),'parse_errors':dict(Counter(str(e) for p in rr for e in p['parse']['errors'])),'unique_cost':{'wall_seconds':sum(p['wall_seconds'] for p in rr),'prompt_tokens':sum(p['generation']['prompt_tokens'] for p in rr),'generated_tokens':sum(p['generation']['generated_tokens'] for p in rr)},'stores':{'snapshots':len(ss),'empty_stores':sum(not p['store']['anchors'] for p in ss),'active_record_count':len(active),'all_record_count':len(allanchors),'matched_active_key_values':matched,'gold_active_key_values':gold,'exact_micro_precision':matched/len(active) if active else None,'exact_micro_recall':matched/gold if gold else None,'false_positive_active_key_values':len(active)-matched,'false_negative_gold_key_values':gold-matched,'evictions':sum(p['store']['evicted_records'] for p in ss)},'logical_per_history':{'source_occurrences':sum(len(p['sources']) for p in ss),'candidate_proposals':added+rejected,'added':added,'rejected':rejected,'retraction_events':sum(len(s['validation']['retractions']) for p in ss for s in p['sources']),'retracted_records':sum(a['status']=='retracted' for a in allanchors)},'interpretation':'Exact key + case-insensitive value against the shipped manual gold. Reused messages/facts across 16 histories are not independent generations, nor general semantic precision/recall.'}
 native=next(p for p in summary['extractors'] if p['model']==model)
 assert native['unique_generations']==x['unique_generations'] and native['format_error_generations']==len(rr)-x['schema_valid']
 for k,v in x['unique_cost'].items():assert close(v,native['actual_unique_extraction_cost'][k])
 for k,v in [('matched',matched),('extracted',len(active)),('gold',gold),('micro_precision',x['stores']['exact_micro_precision']),('micro_recall',x['stores']['exact_micro_recall'])]:assert close(v,native['active_key_value_metrics'][k])
 assert native['logical_per_history_validation']['proposals']==added+rejected and native['logical_per_history_validation']['rejected_proposals']==rejected
 wrappers=[]
 for p in rr:
  if p['parse']['json_valid']:
   parsed=json.loads(p['generation']['text'])
   if isinstance(parsed,dict) and set(parsed)=={'user_text'}:
    wrappers.append((parsed['user_text'],p['input']['content']))
 x['json_user_text_wrapper_outputs']=len(wrappers)
 x['exact_user_text_echoes']=sum(a==b for a,b in wrappers)
 x['stores']['stores_without_active_records']=sum(not any(a['status']=='active' for a in p['store']['anchors']) for p in ss)
 extractors.append(x)
 for p in rr:
  excsv.append({'model':model,'raw_key':p['key'],'input':p['input']['content'],'json_valid':p['parse']['json_valid'],'schema_valid':p['parse']['schema_valid'],'candidate_proposals':len(p['parse']['candidates']),'unique_proposals_accepted':sum(k[0]==p['key'] for k in accepted_unique),'unique_proposals_rejected':sum(k[0]==p['key'] for k in rejected_unique),'logical_source_occurrences':occ[p['key']],'prompt_tokens':p['generation']['prompt_tokens'],'generated_tokens':p['generation']['generated_tokens'],'generation_limit_hit':p['hit_generation_limit'],'wall_seconds':p['wall_seconds']})
 for p in ss:
  act=[{'key':a['key'],'value':a['value']} for a in p['store']['anchors'] if a['status']=='active'];goldfacts=case_by[p['case_id']]['gold_facts']
  norm=lambda a:(a['key'],a['value'].lower())
  extras=[a for a in act if norm(a) not in {norm(g) for g in goldfacts}]
  missing=[{'key':g['key'],'value':g['value']} for g in goldfacts if norm(g) not in {norm(a) for a in act}]
  storecsv.append({'extractor':model,'case_id':p['case_id'],'active_facts':compact(act),'matched':p['metrics']['matched'],'extracted':len(act),'gold':len(goldfacts),'precision':p['metrics']['precision'],'recall':p['metrics']['recall'],'unmatched_active':compact(extras),'missed_gold':compact(missing),'logical_rejected_proposals':p['store']['rejected_proposals']})

prompt_comparisons=[]
for model,condition in [(SMOL,'smol_to_smol'),(QWEN,'smol_to_qwen'),(SMOL,'qwen_to_smol'),(QWEN,'qwen_to_qwen')]:
 rr=[p for p in answers if (p['condition']['answerer'],p['condition']['id'])==(model,condition)]
 x={'answerer':model,'condition':condition,'reference':'recent_window','cases':len(rr)}
 for label,f in [('identical_message_lists',lambda p:p['trace']['messages']),('identical_formatted_prompt_hash',lambda p:p['trace']['formatted_prompt_sha256']),('identical_answer_texts',lambda p:p['generation']['text']),('identical_generated_token_ids',lambda p:p['generation']['token_ids'])]:
  x[label]=sum(f(p)==f(answer_by[model,'recent_window',p['case_id'],p['seed']]) for p in rr)
 prompt_comparisons.append(x)

audits=[]
for kind in ['extractor_generation','anchor_answer']:
 for model in (SMOL,QWEN):
  rr=[p for p in (raw if kind=='extractor_generation' else answers) if (p['model'] if kind=='extractor_generation' else p['condition']['answerer'])==model]
  assert all(sum(p['audit']['audited_ops'].values())==p['audit']['audited_compute_nodes'] for p in rr)
  assert all(not p['audit']['gate_or_reward_training_used'] for p in rr)
  audits.append({'kind':kind,'model':model,'artifacts':len(rr),'min_recorded_compute_nodes':min(p['audit']['audited_compute_nodes'] for p in rr),'max_recorded_compute_nodes':max(p['audit']['audited_compute_nodes'] for p in rr),'summed_recorded_compute_nodes':sum(p['audit']['audited_compute_nodes'] for p in rr),'all_audited_backends':['CUDA0'],'rejected_non_cuda_nodes':sum(p['audit']['rejected_non_cuda_nodes'] for p in rr),'cpu_tensor_fallback_allowed':False,'gate_or_reward_training_used':False})

casecsv=[]
for p in sorted(answers,key=lambda p:(p['condition']['answerer'],p['condition']['id'],list(case_by).index(p['case_id']))):
 casecsv.append({'answerer':p['condition']['answerer'],'condition':p['condition']['id'],'case_id':p['case_id'],'group':p['group'],'category':p['category'],'success':p['metrics']['lexical_success'],'answer_text':p['generation']['text'],'selected_facts':compact([{'key':a['key'],'value':a['value']} for a in p['trace']['assembly']['selected_anchors']]),'prompt_tokens':p['generation']['prompt_tokens'],'generated_tokens':p['generation']['generated_tokens'],'answer_token_limit_hit':p['generation']['stop_token']<0 and p['generation']['generated_tokens']>=32,'answer_stage_seconds':p['trace']['answer_stage_seconds'],'logical_extraction_seconds':p['trace']['logical_llm_extraction_seconds'],'logical_end_to_end_seconds':p['trace']['logical_end_to_end_seconds']})

result={'schema':1,'kind':'offline_verification_of_user_export_NOT_new_GPU_run','fingerprint':FP,'source_archive':'source_batch2.zip','source_archive_sha256':manifest['archive_sha256'],'coverage':{'raw_generations':len(raw),'store_snapshots':len(stores),'answer_payloads':len(answers),'all_200_expected_artifact_keys_present':True,'all_8_planned_condition_objects_exact':True,'original_native_directory_received':False,'original_manifest_suite_preflight_files_received':False},'checks':dict(checks),'independent_python_payload_sha256':{'passed':python_hash_ok,'checked':len(records)},'reconciliation':{'previous_answer_event_flags_confirmed':len(events),'previous_extraction_event_flags_times_confirmed':len(exevents),'native_condition_metrics_and_prior_group_bootstrap_confirmed':8,'previous_paired_comparisons_confirmed_allowing_reversed_orientation':len(prior['paired_comparisons']),'native_paired_comparisons_received':len(pairs),'native_csv_rows_match_to_rounding':len(native_csv),'native_html_answer_payloads_match':len(htmlrows),'changes_to_prior_lexical_success_counts':0},'extractors':extractors,'qwen_validation_rejection_reasons':{'unique_proposals':dict(Counter(rejected_unique.values())),'logical_per_history_occurrences':dict(logical_reasons)},'prompt_and_answer_equality_vs_recent':prompt_comparisons,'recorded_cuda_audits':audits,'audit_caution':'Checks recorded per-output metadata against the shipped valid_audit predicate. Not a fresh GPU inference, external profiler trace, hardware/driver certification, or proof of an unmodified user binary.','metadata_checker_provenance':json.loads((W/'metadata_check_provenance.json').read_text()),'not_recomputed':['LLM generation','tokenization/chat-template formatting from original GGUFs','neural embeddings, ranking scores or context assembly','GPU kernels or CUDA graph placement on user hardware'],'limitations':['One greedy seed, 16 manual scenarios, 14 operational groups; descriptive uncorrected bootstrap, not population or human utility evidence.','Qwen schema-valid means JSON object/array/string field shape, not allow-listed relation, copied source or semantic truth.','Gold facts used only offline after extraction; all 40 recorded extractor message lists exactly match one wrapped user input plus the fixed system prompt.','Source-copy validation is not entailment verification; wrong relations with a verbatim copied value can pass.','Logical per-history extraction reuses the same cache outputs, not extra executions; answer-stage walls are not controlled speed comparisons.']}
dump('batch2_verification.json',result)
csvout('extraction_diagnostics.csv',list(excsv[0]),sorted(excsv,key=lambda p:(p['model'],p['input'])))
csvout('store_diagnostics.csv',list(storecsv[0]),sorted(storecsv,key=lambda p:(p['extractor'],list(case_by).index(p['case_id']))))
csvout('case_diagnostics.csv',list(casecsv[0]),casecsv)
print('PASS: all 200 payloads; parser 40/40; snapshots 32/32; lexical scoring 128/128; audits 168/168; all prior/native reports reconciled.')
for x in extractors:print(x['model'],json.dumps(x,ensure_ascii=False))
print('Output directory:',D)
