"""Build a metadata-only checker from verbatim shipped C++ functions. No Runtime/GPU/model calls."""
from pathlib import Path
import hashlib,json,subprocess
r=Path('/home/user');src=r/'contextlab_cpp';work=r/'.cache/anchors-batch2-analysis';work.mkdir(exist_ok=True)
texts={name:(src/name).read_text() for name in ['src/common.cpp','src/memory.cpp','src/data.cpp','src/anchors.cpp','include/contextlab/memory.hpp','include/contextlab/data.hpp']}
def span(name,a,b):
 s=texts[name];return s[s.index(a):s.index(b,s.index(a))]
parts=['#include "contextlab/common.hpp"\n#include <regex>\n#include <array>\n#include <cstring>\n']
parts+= [span('include/contextlab/memory.hpp','namespace ctxlab {','struct Retrieval {')+'}\n']
parts+= ['namespace ctxlab {\n'+span('include/contextlab/data.hpp','struct Case {','std::vector<Case> load_cases')+'}\n']
parts+= ['namespace ctxlab {namespace {\n'+span('src/common.cpp','class Sha256 {','void signal_handler(')+'}\n'+span('src/common.cpp','std::string sha256(','std::string file_sha256(')+span('src/common.cpp','std::string stable_id(','uint64_t mix64(')+span('src/common.cpp','std::string lower(','std::string csv_cell(')+'}\n']
parts+=[span('src/memory.cpp','namespace ctxlab {','Retriever::Retriever(')+'}\n']
parts+=['namespace ctxlab {\n'+texts['src/memory.cpp'][texts['src/memory.cpp'].index('json anchor_metrics('):]]
parts+=['namespace ctxlab {\n'+span('src/data.cpp','json Case::save()','std::vector<Case> load_cases(')+'namespace {\n'+span('src/data.cpp','bool wordish(','std::optional<std::pair<std::vector<Message>, std::string>> parse_dialogue(')+'}\n'+span('src/data.cpp','json score_case(','std::optional<Pair> parse_hh_pair(')+'}\n']
parts+=['namespace ctxlab {\n'+span('src/anchors.cpp','std::vector<Message> anchor_extractor_messages(','namespace anchor_detail {')+'namespace anchor_detail {\n'+span('src/anchors.cpp','std::string raw_key(','fs::path raw_path(')+span('src/anchors.cpp','bool valid_audit(','json read_source(')+r'''
std::map<std::string,json> supplied_raw;
json read_source(const fs::path&,const std::string&,const std::string& model,uint64_t seed,const std::string& text,const std::string&) {
    return supplied_raw.at(raw_key(model,seed,text));
}
'''+span('src/anchors.cpp','json make_snapshot(','std::vector<Case> frozen_cases(')+'}}\n']
parts += [r'''
using namespace ctxlab;
int main(int argc,char** argv) {
 try {
  if(argc<4)throw std::runtime_error("suite.jsonl summary.json artifact-texts...");
  std::ifstream sin(argv[2]); json summary; sin>>summary;
  const std::string fp=summary.at("fingerprint"),build=summary.at("execution").at("build");
  std::map<std::string,Case> cases; std::ifstream cin(argv[1]);std::string line;
  while(std::getline(cin,line)){if(line.empty())continue;Case c=Case::load(json::parse(line));cases.emplace(c.id,c);}
  json cfg={{"evaluation",{{"anchor_capacity",summary.at("plan").at("evaluation").at("anchor_capacity")}}}};
  std::vector<json> records;std::map<std::string,json> stores;
  std::set<std::string> keys;
  for(int i=3;i<argc;i++){
   std::ifstream in(argv[i]);if(!in)throw std::runtime_error("missing artifact-text source");int n=0;
   while(in>>std::ws && in.peek()!=EOF){
    json e;in>>e;auto p=e.at("payload");std::string kind=p.at("kind"),key=p.at("key");
    if(!keys.insert(key).second)throw std::runtime_error("duplicate payload key");
    records.push_back({{"source",argv[i]},{"index",++n},{"declared_sha256",e.at("payload_sha256")},{"canonical_payload",p.dump()},{"checks",{{"exact_two_field_envelope",e.is_object() && e.size()==2},{"payload_sha256",sha256(p.dump())==e.at("payload_sha256")},{"fingerprint",p.at("fingerprint")==fp}}}});
    if(kind=="extractor_generation")anchor_detail::supplied_raw.emplace(key,p);
    if(kind=="anchor_store")stores.emplace(key,p);
   }
  }
  for(auto& record:records){
   auto p=json::parse(record.at("canonical_payload").get<std::string>());std::string kind=p.at("kind");auto& checks=record["checks"];
   if(kind=="extractor_generation"){
    std::string model=p.at("model");uint64_t seed=p.at("seed");auto input=p.at("input").get<Message>();
    checks["raw_key"]=p.at("key")==anchor_detail::raw_key(model,seed,input.content);
    checks["parse_replay"]=p.at("parse")==parse_anchor_output(p.at("generation").at("text"));
    checks["exact_single_user_prompt"]=p.at("messages")==json(anchor_extractor_messages(input));
    checks["recorded_positive_cuda_audit"]=anchor_detail::valid_audit(p.at("audit"),build);
   } else if(kind=="anchor_store") {
    const auto& c=cases.at(p.at("case_id").get<std::string>());
    auto expected=anchor_detail::make_snapshot(cfg,c,p.at("extractor"),p.at("seed"),{},fp,build);
    checks["complete_deterministic_snapshot_replay"]=p==expected;
    checks["store_key"]=p.at("key")==anchor_detail::store_key(p.at("extractor"),p.at("seed"),c);
    checks["history_hash"]=p.at("history_sha256")==sha256(json(c.history).dump());
   } else if(kind=="anchor_answer") {
    const auto& c=cases.at(p.at("case_id").get<std::string>());const auto& q=p.at("condition");std::string ck=q.at("kind");
    checks["answer_key"]=p.at("key")==anchor_detail::answer_key(q,p.at("seed"),c);
    checks["case_hash_vs_shipped_suite"]=p.at("case_sha256")==sha256(c.save().dump());
    checks["group_category_language"]=p.at("group")==c.group && p.at("category")==c.category && p.at("language")==c.language;
    checks["score_case_replay"]=p.at("metrics")==score_case(c,p.at("generation").at("text"));
    checks["recorded_positive_cuda_audit"]=anchor_detail::valid_audit(p.at("audit"),build);
    const auto& t=p.at("trace"); AnchorStore store(128,ck=="llm_anchors");
    if(ck=="llm_anchors"){
     std::string key=anchor_detail::store_key(q.at("extractor"),p.at("seed"),c);const auto& st=stores.at(key);store=AnchorStore::load(st.at("store"));
     checks["answer_store_reference"]=p.at("store_ref").at("path")==("extraction/"+q.at("extractor").get<std::string>()+"/stores/"+key+".json") && p.at("store_ref").at("payload_sha256")==sha256(st.dump());
     checks["store_metrics"]=t.at("store_metrics")==st.at("metrics");
     checks["logical_extraction_seconds"]=t.at("logical_llm_extraction_seconds")==st.at("logical_cost").at("seconds");
    } else if(ck=="rule_anchors"){
     for(size_t turn=0;turn<c.history.size();turn++)store.ingest(c.history[turn],turn);
     checks["rule_store_metadata_replay"]=t.at("rule_store")==store.save();
     checks["store_metrics"]=t.at("store_metrics")==anchor_metrics(store,c.gold_facts);
     checks["no_external_store_reference"]=p.at("store_ref").is_null();
    } else {
     checks["recent_no_stored_anchors"]=t.at("store_metrics").is_null() && p.at("store_ref").is_null() && t.at("assembly").at("selected_anchors").empty();
    }
    bool selected_ok=true;
    for(const auto& a:t.at("assembly").at("selected_anchors")){
     bool found=false;for(const auto& b:store.active())if(a==b.save())found=true;selected_ok &= found;
    }
    checks["selected_anchors_are_active_store_records"]=selected_ok;
    checks["final_query_matches_shipped_case"]=t.at("messages").back()==json(Message{"user",c.query});
    checks["answer_prompt_within_budget"]=p.at("generation").at("prompt_tokens").get<int>()<=summary.at("plan").at("evaluation").at("prompt_budget").get<int>();
   }else throw std::runtime_error("unexpected artifact kind");
   std::cout<<record.dump()<<'\n';
  }
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 2;}
}
''']
cpp='\n'.join(parts);(work/'metadata_check.cpp').write_text(cpp)
manifest={'kind':'metadata_only_analysis_NOT_GPU_execution','copied_source_files':[{ 'path':name,'sha256':hashlib.sha256(text.encode()).hexdigest()} for name,text in texts.items()],'generated_checker_sha256':hashlib.sha256(cpp.encode()).hexdigest(),'models_loaded':False,'Runtime_or_GPU_symbols_linked':False,'note':'Verbatim shipped SHA/parser/prompt/Case/store/score functions, in-memory read_source adapter. Only source chronology, format, deterministic metadata and recorded audit assertions are checked, not hardware execution or embedding/assembly recomputation.'}
(work/'metadata_check_provenance.json').write_text(json.dumps(manifest,indent=2)+'\n')
subprocess.run(['c++','-std=c++17','-O1','-I'+str(src/'include'),'-I'+str(src/'third_party'),str(work/'metadata_check.cpp'),'-o',str(work/'metadata_check')],check=True)
print(work/'metadata_check')
