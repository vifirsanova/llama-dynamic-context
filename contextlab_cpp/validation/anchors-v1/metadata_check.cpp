#include "contextlab/data.hpp"
using namespace ctxlab;
int main() {
    json out=json::array();
    for(const auto& c: load_cases("data/memory_cases.jsonl")) {
        AnchorStore s(128);
        for(size_t t=0;t<c.history.size();++t) s.ingest(c.history[t],t);
        out.push_back({{"case",c.id},{"store",s.save()},{"metrics",anchor_metrics(s,c.gold_facts)}});
    }
    std::cout<<out.dump(2)<<'\n';
}
