#include "contextlab/anchors.hpp"
using namespace ctxlab;
int main() {
    auto cfg=read_json("configs/anchors.json");
    auto cases=load_anchor_cases(cfg);
    llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
    llama_backend_init();
    json report={{"kind","tokenizer-only vocabulary load; NO inference, NO GPU quality evidence"},{"models",json::array()}};
    for(const auto& m:cfg.at("models")) {
        auto mp=llama_model_default_params();mp.vocab_only=true;mp.n_gpu_layers=0;
        auto* model=llama_model_load_from_file(expand_path(m.at("path")).c_str(),mp);
        if(!model) return 1;
        auto* v=llama_model_get_vocab(model);
        int maximum=0;size_t count=0;
        for(const auto& c:cases) for(const auto& source:c.history) {
            if(source.role!="user")continue;
            auto ms=anchor_extractor_messages(source);
            std::vector<llama_chat_message> chat;
            for(const auto& x:ms)chat.push_back({x.role.c_str(),x.content.c_str()});
            std::string text(10000,'\0');
            int n=llama_chat_apply_template(llama_model_chat_template(model,nullptr),chat.data(),chat.size(),true,text.data(),text.size());
            if(n<0||n>=int(text.size()))return 2;
            int tokens=-llama_tokenize(v,text.data(),n,nullptr,0,true,true);
            maximum=std::max(maximum,tokens);count++;
        }
        report["models"].push_back({{"model",m.at("id")},{"source_occurrences",count},{"max_extraction_prompt_tokens",maximum},{"configured_cap",cfg["extraction"]["max_prompt_tokens"]},{"pass",maximum<=cfg["extraction"]["max_prompt_tokens"].get<int>()}});
        llama_model_free(model);
    }
    std::cout<<report.dump(2)<<'\n';
}
