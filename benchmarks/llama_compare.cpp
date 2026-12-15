// Optional benchmark adapter for llama.cpp b13298. Run from the folder
// containing the CPU backends in bin/, smol.gguf and inputs.txt.
#include "llama.h"
#include "../src/bench_metrics.h"
#include <numeric>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <cmath>
#include <stdexcept>
using namespace std;
using Clock=chrono::steady_clock;
double median(vector<double> v) {
    sort(v.begin(),v.end());
    return (v[v.size()/2]+v[(v.size()-1)/2])/2;
}
int main(int argc,char** argv) {
    if (argc != 4) {
        cerr << "Usage: compare THREADS BATCH REPEATS\n";
        return 1;
    }
    const int threads=stoi(argv[1]), N=stoi(argv[2]), repeats=stoi(argv[3]);
    if (threads < 1 || threads > 4 || (N != 1 && N != 2 && N != 4) || repeats < 1) return 1;
    ifstream f("inputs.txt");
    vector<vector<int>> prompts;
    string line;
    while (getline(f,line)) {
        istringstream ss(line);
        prompts.emplace_back();
        int id;
        while (ss >> id) {
            if (id < 0 || id >= 49152) return 1;
            prompts.back().push_back(id);
        }
        if (prompts.back().empty() || prompts.back().size() > 128) return 1;
    }
    if (prompts.size()!=8) return 1;
    ggml_backend_load_all_from_path("./bin");
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    auto model=llama_model_load_from_file("smol.gguf",mp);
    if(!model || llama_vocab_n_tokens(llama_model_get_vocab(model)) != 49152) return 2;
    auto cp=llama_context_default_params();
    cp.n_threads=cp.n_threads_batch=threads;
    cp.n_ctx=2048*N;
    cp.n_seq_max=N;
    cp.kv_unified=true;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx) return 3;
    auto batch=llama_batch_init(512,0,N);
    auto add=[&](int id,int pos,int seq,bool output) {
        int i=batch.n_tokens++;
        batch.token[i]=id; batch.pos[i]=pos; batch.logits[i]=output;
        batch.n_seq_id[i]=seq<0?N:1;
        for(int j=0;j<batch.n_seq_id[i];++j) batch.seq_id[i][j]=seq<0?j:seq;
    };
    auto run=[&](){if(llama_decode(ctx,batch))throw runtime_error("llama_decode");};
    batch.n_tokens=0;
    for(int n=0;n<N;++n) add(0,0,n,true);
    run();
    BenchMetrics usage;
    vector<double> elapsed,first,decode;
    for(int r=0;r<repeats;++r) {
        double total=0, dt=0;
        for(int i=0;i<8;i+=N) {
            usage.begin_batch();
            auto start=Clock::now();
            llama_memory_clear(llama_get_memory(ctx),false);
            int common=0;
            if(N>1) {
                common=prompts[i].size()-1;
                for(int n=1;n<N;n++) {
                    int j=0;
                    while(j<common && j+1<int(prompts[i+n].size()) && prompts[i][j]==prompts[i+n][j]) ++j;
                    common=j;
                }
            }
            batch.n_tokens=0;
            for(int p=0;p<common;p++) add(prompts[i][p],p,-1,false);
            for(int n=0;n<N;n++){
                auto &ids=prompts[i+n];
                for(int p=common;p<int(ids.size());p++) add(ids[p],p,n,p+1==int(ids.size()));
            }
            auto ft=start;
            for(int t=0;t<32;t++){
                run();
                batch.n_tokens=0;
                for(int n=0;n<N;n++){
                    auto l=llama_get_logits_ith(ctx,n-N);
                    if(!l) throw runtime_error("logits");
                    l[1]=-INFINITY; fill(l+3,l+17,-INFINITY);
                    int id=max_element(l,l+49152)-l;
                    add(id,prompts[i+n].size()+t,n,true);
                }
                if(!t) ft=Clock::now();
            }
            auto end=Clock::now();
            usage.end_batch();
            first.push_back(chrono::duration<double,milli>(ft-start).count());
            total+=chrono::duration<double>(end-start).count();
            dt+=chrono::duration<double>(end-ft).count();
        }
        elapsed.push_back(total); decode.push_back(dt);
    }
    cout<<"llama.cpp batch="<<N<<" threads="<<threads<<" aggregate_tok_s="<<256/median(elapsed)<<" decode_only_tok_s="<<248/median(decode)<<" median_first_token_ms="<<median(first);
    usage.report(cout, 256.0*repeats, accumulate(elapsed.begin(), elapsed.end(), 0.0));
    cout << endl;
    llama_batch_free(batch); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
