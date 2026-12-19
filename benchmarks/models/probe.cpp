// Standalone Linux adapter. Build twice to keep each process's RSS independent.
#include "bench_metrics.h"
#include "tokenizer.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>
#ifdef LLAMA
#include "llama.h"
#else
#include "engine.h"
#endif
using namespace std;
using Timer = chrono::steady_clock;
using Row = vector<int>;


double mid(vector<double> a) {
    sort(a.begin(),a.end());
    return (a[a.size()/2]+a[(a.size()-1)/2])/2;
}
double rss() {
    ifstream f("/proc/self/status");
    string key;
    while (f >> key) {
        if (key=="VmRSS:") { double kb; f>>kb; return kb/1024; }
        getline(f,key);
    }
    throw runtime_error("No VmRSS");
}
template<int N>
int test(const string& file, int steps, int rounds, const string& mode, int capacity) {
    // Read the native header to choose the identical output mask in both
    // processes. No TinyLLM weights are mapped by the llama.cpp process.
    char magic[8];
    if (!ifstream("tinyllm.bin", ios::binary).read(magic, 8)) return 2;
    bool is_qwen = !memcmp(magic, "QWENPI01", 8);
    if (!is_qwen && memcmp(magic, "SMOLPI01", 8) && memcmp(magic, "SMOLPI02", 8)) return 2;
    int vocab = is_qwen ? 151936 : 49152;
    auto pick = [&](float* logits) -> int {
        if (!logits) throw runtime_error("Missing logits");
        Tokenizer::mask(logits, vocab, is_qwen ? Format::Qwen : Format::ChatML);
        return max_element(logits, logits+vocab)-logits;
    };
    ifstream f(file);
    vector<Row> prompts;
    string line;
    while (getline(f,line)) {
        istringstream s(line);
        int id;
        Row row;
        while (s>>id) {
            if (id<0 || id>=(is_qwen ? 151669 : vocab)) throw runtime_error("Bad token");
            row.push_back(id);
        }
        if (row.empty() || !s.eof() || int(row.size())+steps>capacity) throw runtime_error("Bad input");
        prompts.push_back(row);
    }
    int count=prompts.size();
    if (count!=8 || count%N) throw runtime_error("Bad batch");
    vector<Row> answers(count, Row(steps));
    vector<double> first,total,decode;
    BenchMetrics usage;
    cout<<fixed<<setprecision(5);
    int ids[N]={};
#ifdef LLAMA
    ggml_backend_load_all_from_path("../bin");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    auto model=llama_model_load_from_file("model.gguf",mp);
    if (!model) return 2;
    int dictionary = llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (dictionary != vocab && !(is_qwen && dictionary == 151669))
        throw runtime_error("Wrong GGUF vocabulary: " + to_string(dictionary));
    vocab = dictionary;
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=4;
    cp.n_ctx=capacity*N;
    cp.n_seq_max=N;
    cp.kv_unified=false;
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx) return 3;
    int limit=llama_n_batch(ctx);
    cout<<"context="<<llama_n_ctx(ctx)<<" seq_limit="<<llama_n_ctx_seq(ctx)
        <<" batch="<<limit<<" ubatch="<<llama_n_ubatch(ctx)<<" unified="<<cp.kv_unified<<endl;
    auto b=llama_batch_init(limit,0,1);
    auto add=[&](int id,int pos,int seq,bool output) {
        int i=b.n_tokens++;
        b.token[i]=id; b.pos[i]=pos; b.logits[i]=output;
        b.n_seq_id[i]=1; b.seq_id[i][0]=seq;
    };
    auto flush=[&]() {
        if (!b.n_tokens) return;
        if (llama_decode(ctx,b)) throw runtime_error("decode failed");
        for (int j=0;j<b.n_tokens;j++)
            if (b.logits[j]) ids[b.seq_id[j][0]]=pick(llama_get_logits_ith(ctx,j));
        b.n_tokens=0;
    };
    b.n_tokens=0;
    for (int n=0;n<N;n++) add(0,0,n,true);
    flush();
    auto advance=[&](const Row* rows,int t) {
        if (!t) {
            llama_memory_clear(llama_get_memory(ctx),false);
            int longest=0;
            for (int n=0;n<N;n++) longest=max(longest,int(rows[n].size()));
            for (int p=0;p<longest;p++) for (int n=0;n<N;n++) {
                int end=rows[n].size();
                if (p<end) add(rows[n][p],p,n,p+1==end);
                if (b.n_tokens==limit) flush();
            }
        } else {
            for (int n=0;n<N;n++) add(ids[n],int(rows[n].size())+t-1,n,true);
        }
        flush();
    };
#else
    File weights("tinyllm.bin");
    Reader reader{weights};
    auto model=make_unique<Model>(reader);
    if (capacity!=model->context || model->vocab!=vocab || mode!="tiny") return 2;
    auto engine=make_unique<Engine>(*model,4);
    auto sessions=engine->sessions(N);
    Session* ptr[N];
    for (int n=0;n<N;n++) ptr[n]=&sessions[n];
    engine->step<N>(ptr,ids);
    cout<<"context="<<capacity*N<<" seq_limit="<<capacity<<" batch="<<prompt_block
        <<" ubatch="<<prompt_block<<" unified=0"<<endl;
    auto advance=[&](const Row* rows,int t) {
        if (!t) engine->prefill_batch<N>(ptr,rows,false);
        else engine->step<N>(ptr,ids);
        for (int n=0;n<N;n++) ids[n]=pick(engine->logits+n*vocab);
    };
#endif
    double warm=rss();
    for (int r=0;r<rounds;r++) {
        double sec=0,dt=0;
        for (int i=0;i<count;i+=N) {
            usage.begin_batch();
            auto start=Timer::now(),ft=start;
            for (int t=0;t<steps;t++) {
                advance(prompts.data()+i,t);
                for (int n=0;n<N;n++) {
                    auto& out=answers[i+n][t];
                    if (r && out!=ids[n]) throw runtime_error("Nonrepeatable output");
                    out=ids[n];
                }
                if (!t) ft=Timer::now();
            }
            auto end=Timer::now();
            usage.end_batch();
            first.push_back(chrono::duration<double,milli>(ft-start).count());
            sec+=chrono::duration<double>(end-start).count();
            dt+=chrono::duration<double>(end-ft).count();
        }
        total.push_back(sec);
        decode.push_back(dt);
        cout<<"round="<<r+1<<" seconds="<<sec<<" decode_s="<<dt<<endl;
    }
    for (auto& row:answers) {
        cout<<"ids";
        for (int id:row) cout<<" "<<id;
        cout<<"\n";
    }
    cout<<"mode="<<mode<<" chats="<<N<<" rounds="<<rounds<<" steps="<<steps<<" prompts="<<count
        <<" aggregate_tok_s="<<count*steps/mid(total)<<" decode_only_tok_s="<<count*(steps-1)/mid(decode)
        <<" first_ms="<<mid(first)<<" warm_mib="<<warm<<" end_mib="<<rss();
    usage.report(cout,double(count)*steps*rounds,accumulate(total.begin(),total.end(),0.0));
    cout<<endl;
#ifdef LLAMA
    llama_batch_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
#endif
    return 0;
}
int main(int argc,char** argv) {
    if (argc!=7) throw runtime_error("probe FILE CHATS STEPS ROUNDS MODE CAPACITY");
    int n=stoi(argv[2]), steps=stoi(argv[3]), rounds=stoi(argv[4]), cap=stoi(argv[6]);
    string mode=argv[5];
    if ((n!=1 && n!=4) || steps<2 || rounds<1 || cap<1 || cap>2048) return 1;
#ifdef LLAMA
    if (mode!="llama") return 1;
#endif
    return (n==1?test<1>:test<4>)(argv[1],steps,rounds,mode,cap);
}
