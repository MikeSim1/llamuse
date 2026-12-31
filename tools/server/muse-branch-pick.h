#pragma once
#include "muse-race.h"
#include "muse-38g.h"
#include "muse-next-verify.cuh"
#include "muse-38kn-sampling-request.h"
#include "muse-38j-tree-policy.h"
#include "muse-38j-recycle.h"
#include "ggml-muse-38j.h"
#include <array>
#include <vector>
#include <cstdlib>
#include <cmath>
#include <algorithm>

// Select an arbitrary prefix-closed subtree from the DFlash2 lattice.
// Relative scores drive candidate selection only. The sampler is unaware
// of this ranking and may always select any token in the target vocabulary.
struct muse_branch_plan {
    static constexpr int max_rows = 32;
    static constexpr int max_lattice_rows = 16;

    static int requested_rows(int lattice_rows) {
        if (lattice_rows != max_lattice_rows || !muse38g::enabled("MUSE_38G_TREE")) {
            return lattice_rows;
        }
        const int rows = muse38g::integer("MUSE_38G_TREE_ROWS", 24, 16, max_rows);
        return rows == 24 || rows == 32 ? rows : lattice_rows;
    }
    static constexpr int k = 16;
    static constexpr int pool_k = 64;
    int width=0;
    int lattice_width=0;
    int leaves=0;
    int deepest=0;
    int parent[max_rows]={}, depth[max_rows]={}, pred[max_rows]={};
    llama_token token[max_rows]={};
    int path[max_rows]={};
    llama_token path_input[max_rows]={};
    double score[max_rows]={};
    bool race=false;
    bool device_committed = false;
    muse_verify::request gpu_verify;
    muse38kn_sampling::request sample_gpu;
    explicit operator bool() const { return width>0; }
    struct option { int p, j; llama_token id; double mass; bool graft; };
    bool grafted[max_rows]={};
    llama_token pool[max_rows][pool_k]={};
    bool conditioned = false;
    bool built_38j = false;
    int pool_size[max_rows] = {};
    muse_recycle::top_row recycled[muse_verify::max_rows]{};
    bool recycle_deferred = false;
    static constexpr int pool_offset = k*(k+1);
    static constexpr int pool_marker = pool_offset+pool_k*(pool_k+1);
    // Estimate the chance an edge is the next target token. Differences
    // between draft scores, proposal depth and per-position draws enter the
    // ranking. Normalization includes an outside class for missing tokens.
    static double estimate(const float * logits, double peak, double inv_t, const double * noise,
                           double * value, int d, bool sample) {
        static constexpr double sample_data[19]={1.66867427,-0.35145419,-3.58842107,1.32290462,0.9537689,-0.04554157,0.19680456,0.28381382,0.04688981,-0.25661814,-0.60034634,0.04214275,-0.05858783,-0.32354242,-0.20495088,0.22248443,-0.21963956,0.23389017,-0.16869224};
        static constexpr double greedy_data[10]={1.41758072,-0.47319712,-2.07888403,2.0474348,0.6618339,0.02143523,0.24501909,0.52861937,0.25902624,-0.33548524};
        const auto * w=sample ? sample_data : greedy_data;
        double diff[k],q[k],ln[k],race_value[k];
        double total=0.0,entropy=0.0,highest=-1.e30;
        const double depth=std::min(5,d-1)/3.0;
        for(int j=0;j<k;j++) {
            diff[j]=std::max(-14.,(logits[j]-peak)*inv_t);
            q[j]=std::exp(diff[j]);
            total+=q[j];
        }
        const double normal=std::log(total);
        for(int j=0;j<k;j++) {
            q[j]/=total;
            const double logq=diff[j]-normal;
            entropy-=q[j]*logq;
            if (sample) {
                ln[j]=std::clamp(std::log(std::max(1.e-14,noise[j])),-8.,4.);
                race_value[j]=logq-ln[j];
                highest=std::max(highest,race_value[j]);
            }
        }
        const double h=0.5*entropy;
        const double base=w[0]+w[1]*depth+w[2]*h+w[3]/total;
        const double slope=w[4]+w[5]*depth+w[6]*h;
        double sum=1;
        for(int j=0;j<k;j++){
            double score=base+slope*diff[j]+w[7]*q[j]+w[8]*(diff[j]==0.0)+w[9]*std::max(-2.,diff[j]);
            if(sample) {
                const double gap=race_value[j]-highest;
                score+=ln[j]*(w[10]+w[11]*depth+w[12]*h)+w[13]*highest+w[14]*gap+
                    (w[15]+w[18]*h)*std::max(-2.,gap)+(w[16]+w[17]*depth)*std::max(-1.,gap);
            }
            value[j]=std::exp(std::clamp(score,-40.,40.));
            sum+=value[j];
        }
        return sum;
    }
    bool build(const float * lattice, int stride, int n, int pos, float temp,
               const muse_race & random, const llama_vocab * vocab, llama_token anchor,
               int verification_rows = 0, const muse38j::tree_round * round = nullptr) {
        built_38j = false;
        budget_38j = nullptr;
        device_committed = false;
        if (round && temp == 0.f && muse38j::tree_enabled() &&
                build_38j(lattice, stride, n, pos, random, vocab, anchor, *round)) {
            return true;
        }
        const int rows = requested_rows(n);
        // A larger budget adds siblings without increasing lattice depth.
        // Fall back to the original verifier if there are too few valid edges.
        if (verification_rows > n && verification_rows <= rows &&
                (verification_rows == 24 || verification_rows == max_rows) &&
                build_rows(lattice, stride, n, verification_rows, pos, temp, random, vocab, anchor)) {
            return true;
        }
        return build_rows(lattice, stride, n, n, pos, temp, random, vocab, anchor);
    }

    bool build_copy(llama_token anchor, const llama_tokens & candidates) {
        if (candidates.size() != 7 && candidates.size() != 15) return false;
        *this = {};
        width = int(candidates.size()) + 1;
        lattice_width = width;
        leaves = 1;
        deepest = width - 1;
        built_38j = true;
        token[0] = anchor;
        parent[0] = -1;
        pred[0] = -1;
        score[0] = 1.;
        for (int row = 1; row < width; ++row) {
            token[row] = candidates[row - 1];
            parent[row] = row - 1;
            depth[row] = row;
            pred[row] = -1;
            grafted[row] = true;
        }
        return true;
    }

    void observe_38j(int64_t verifier_us, int committed, bool censored = false) const {
        if (budget_38j) {
            budget_38j->observe(budget_region_38j, budget_shape_38j, verifier_us, committed,
                                expected_38j, deepest + 1, censored);
            if (muse38j::tree_trace_enabled()) {
                const auto cost = budget_38j->coefficients(budget_region_38j, budget_shape_38j);
                std::fprintf(stderr, "Muse 38j budget shape=%d rows=%d leaves=%d verify_us=%lld commits=%d censored=%d "
                                     "mean_us=%.1f correction=%.4f\n", budget_shape_38j, width, leaves,
                             static_cast<long long>(verifier_us), committed, int(censored), cost.verifier_us, cost.correction);
            }
        }
    }

    void recycle_verified(muse38j::recycle_cache & cache, llama_context * ctx, const std::vector<int> & indices,
                          const llama_tokens & accepted) const {
        cache.observe_path(ctx, path, path_input, indices, accepted, recycled, recycle_deferred);
    }

private:
    muse38j::tree_budget * budget_38j = nullptr;
    int budget_region_38j = 0;
    int budget_shape_38j = 0;
    double expected_38j = 0;

    bool build_38j(const float * lattice, int stride, int n, int pos, const muse_race & random,
                   const llama_vocab * vocab, llama_token anchor, const muse38j::tree_round & round);

    bool build_rows(const float * lattice, int stride, int n, int rows, int pos, float temp,
                    const muse_race & random, const llama_vocab * vocab, llama_token anchor) {
        width=0;
        lattice_width=0;
        if ((n!=8 && n!=16) || !lattice || stride<k*(k+1) || !vocab) return false;
        race=temp>0;
        if (race && !random.active) return false;
        auto * const muse_next_state = random.muse_next_owner.ptr.get();
        const auto & cfg = muse38e::options();
        const int history_limit = muse_next_state ?
            muse_next_state->begin(pos,anchor,rows,race) : n/2;
        int limit = rows == n ? history_limit : rows/2;
        const double inv_t=race ? 1.0/temp : 1.0;
        if (!(inv_t>0.0) || !std::isfinite(inv_t)) return false;
        int num[max_rows]={};
        conditioned = cfg.conditioned && race && stride>pool_marker && lattice[stride+pool_marker]==-3864.f;
        const int size = conditioned ? pool_k : k;
        double noise[max_lattice_rows][pool_k];
        for (int d=1;d<n;++d) {
            const auto * row=lattice+d*stride;
            if (conditioned) {
                if (row[pool_marker]!=-3864.f) return false;
                row+=pool_offset;
            }
            for (int j=0;j<size;j++) {
                if (!(row[j]>=0.f && row[j]<llama_vocab_n_tokens(vocab))) return false;
                const auto id=(llama_token)row[j];
                if (row[j]!=(float)id) return false;
                noise[d][j]=race ? random.draw(pos+d-1,id) : 1.;
            }
        }
        std::array<option,max_rows*(k+2)> options;
        size_t end=0;
        auto expand=[&](int p) {
            const int d=depth[p]+1;
            if (d>=n) return true;
            const auto * row=lattice+d*stride+(conditioned ? pool_offset : 0);
            const auto * all_ids=row;
            const double * draws=noise[d];
            int pick[k];
            for (int j=0; j<k; ++j) pick[j]=j;
            float chosen_ids[k], chosen_scores[k];
            double chosen_draws[k];
            // A suffix-only predecessor has no entry in the DFlash2 lattice.
            double value[k]={}, sum=1;
            if (pred[p] >= 0) {
                const auto * logits=row+size+size*pred[p];
                if (conditioned) {
                    for (int j=0;j<size;++j) if (!std::isfinite(logits[j])) return false;
                    muse38e::shortlist(row,logits,draws,inv_t,cfg.keep,pick);
                    for (int j=0;j<k;++j) {
                        chosen_ids[j]=row[pick[j]];
                        chosen_scores[j]=logits[pick[j]];
                        chosen_draws[j]=draws[pick[j]];
                    }
                    row=chosen_ids;
                    logits=chosen_scores;
                    draws=chosen_draws;
                }
                const double peak=*std::max_element(logits,logits+k);
                if (!std::isfinite(peak)) return false;
                sum=estimate(logits,peak,inv_t,draws,value,d,race);
                if (muse_next_state) {
                    muse_next_state->reweight(p,d,&parent[0],&token[0],row,k,value,sum);
                }
            }
            if (cfg.diagnostics) for (int j=0; j<k; ++j) pool[p][j]=(llama_token)row[j];
            if (!(sum>0) || !std::isfinite(sum)) return false;
            // A confident anchor often leads to an ambiguous name or number.
            // A likely descendant may reopen sibling slots without changing
            // the number of rows or violating the grouped-attention path cap.
            if (cfg.dynamic && (p == 0 || (limit < rows/2 && score[p] >= .20 && pred[p] >= 0))) {
                double high = 0, second = 0;
                for (double item : value) {
                    if (item > high) { second = high; high = item; }
                    else second = std::max(item, second);
                }
                const int needed=muse38e::leaf_cap(rows, high/sum, second/sum);
                limit = p == 0 ? needed : std::max(limit, needed);
            }
            const double mass = score[p] * (cfg.dynamic && d > 1 ? cfg.depth_scale : 1.0);
            bool matched[k]={};
            if (random.indexed) {
                llama_token extra[max_rows], copy[2];
                double confidence[2];
                for (int v=p; v>0; v=parent[v]) extra[depth[v]-1]=token[v];
                const int num_copy = random.history.candidates(extra, depth[p], copy, confidence, 2);
                for (int g=0; g<num_copy; ++g) {
                    const auto id=copy[g];
                    if (id<0 || id>=llama_vocab_n_tokens(vocab) || llama_vocab_is_eog(vocab,id)) continue;
                    int j=0;
                    while (j<k && (llama_token)row[j]!=id) ++j;
                    const double strength = confidence[g]*cfg.graft_weight;
                    if (j<k) {
                        // Resume the conditional DFlash2 path when a graft rejoins the shortlist.
                        if (cfg.diagnostics) ++random.stats.matched;
                        matched[j]=true;
                        const double prior=value[j]/sum;
                        value[j]=sum*(prior+(1-prior)*strength*confidence[g]);
                    } else if (strength>0) {
                        if (cfg.diagnostics) ++random.stats.injected;
                        const auto * it=std::find(all_ids,all_ids+size,float(id));
                        const int index=it==all_ids+size ? -1 : int(it-all_ids);
                        options[end++]={p,index,id,mass*strength*confidence[g],true};
                    }
                }
            }
            for (int j=0;j<k;j++) {
                const auto id=(llama_token)row[j];
                // Keep EOS available to the target, skip useless expansion.
                if (!llama_vocab_is_eog(vocab,id) && value[j]>0.0)
                    options[end++]={p,pick[j],id,mass*value[j]/sum,matched[j]};
            }
            return true;
        };
        parent[0]=-1;depth[0]=0;token[0]=anchor;pred[0]=0;score[0]=1;
        leaves=1;deepest=0;
        for (int r=1;r<rows;++r) {
            if (!expand(r-1)) return false;
            size_t best=end;
            for (size_t z=0;z<end;z++) {
                const auto & cur=options[z];
                if (leaves>=limit && num[cur.p]>0) continue;
                if (best==end || cur.mass>options[best].mass ||
                        (cur.mass==options[best].mass && cur.id<options[best].id)) best=z;
            }
            if (best==end && end && random.indexed && leaves<rows/2) {
                // A copy path may run out of continuations before the row budget.
                best=0;
                for (size_t z=1; z<end; ++z) if (options[z].mass>options[best].mass) best=z;
            }
            if (best==end) return false;
            const option v=options[best];
            options[best]=options[--end];
            parent[r]=v.p;
            leaves+=num[v.p]++!=0;
            depth[r]=depth[v.p]+1;
            deepest=std::max(deepest,depth[r]);
            token[r]=v.id; pred[r]=v.j; score[r]=v.mass;
            grafted[r]=v.graft;
        }
        if (leaves>rows/2) return false;
        // The last allocated node is never expanded by the selection loop.
        if (cfg.diagnostics && depth[rows-1]+1<n) {
            if (conditioned && pred[rows-1]>=0) {
                const auto * row=lattice+(depth[rows-1]+1)*stride+pool_offset;
                const auto * logits=row+size*(1+pred[rows-1]);
                int pick[k];
                for (int j=0;j<size;++j) if (!std::isfinite(logits[j])) return false;
                muse38e::shortlist(row,logits,noise[depth[rows-1]+1],inv_t,cfg.keep,pick);
                for (int j=0; j<k; ++j) pool[rows-1][j]=(llama_token)row[pick[j]];
            } else {
                const auto * row=lattice+(depth[rows-1]+1)*stride;
                for (int j=0; j<k; ++j) pool[rows-1][j]=(llama_token)row[j];
            }
        }
        width=rows;
        lattice_width=n;
        return true;
    }
public:
    llama_tokens joint_verify(common_sampler_ptr & owner, llama_context * ctx, const muse_race & random,
                              int pos, const std::vector<int> & indices) {
        muse38e::joint<max_rows> block;
        std::array<common_sampler_ptr, max_rows> states;
        for (int i=0; i<width; ++i) {
            if (!(block.reach[i] > 0)) continue;
            // Each child inherits its parent's post-logit state, including the
            // reasoning budget. Do not touch the original sampler on failure.
            states[i].reset(common_sampler_clone(i ? states[parent[i]].get() : owner.get()));
            if (i) common_sampler_accept(states[i].get(),token[i],true);
            const auto fallback=common_sampler_sample(states[i].get(),ctx,indices[i]);
            muse38e::distribution law;
            if (!random.conditional(states[i].get(),pos+depth[i],fallback,law)) return {};
            block.add(i,width,parent,token,law);
        }
        const auto * exit=block.pick(random.uniform(pos));
        if (!exit) return {};
        llama_tokens result(depth[exit->row]+1);
        result.back()=exit->id;
        for (int v=exit->row; v>=0; v=parent[v]) {
            path[depth[v]]=v;
            path_input[depth[v]]=token[v];
            if (v) result[depth[v]-1]=token[v];
        }
        owner=std::move(states[exit->row]);
        common_sampler_accept(owner.get(),exit->id,true);
        ++random.stats.blocks;
        random.stats.evaluated+=block.evaluated;
        random.stats.alternatives+=block.evaluated>int(result.size());
        return result;
    }
    void record(const muse_race & random, llama_context * ctx, const llama_tokens & result) const {
        if (!muse38e::options().diagnostics) return;
        auto & t=random.stats;
        ++t.rounds;
        t.wide+=width>=16;
        t.rows+=width-1;
        t.leaves+=leaves;
        t.commits+=int(result.size());
        t.dynamic+=muse38e::options().dynamic;
        t.pooled+=conditioned;
        for (int j=1; j<width; ++j) t.grafted+=grafted[j];
        for (int j=1; j<width; ++j) t.selected_late+=pred[j]>=k;
        for (int j=1; j<int(result.size()); ++j) {
            t.successful+=grafted[path[j]];
            t.unique_success+=pred[path[j]]<0;
            t.recovered+=pred[path[j]]>=k;
        }
        const int d=int(result.size());
        ++t.first[d-1];
        const auto exit=result.back();
        if (llama_vocab_is_eog(llama_model_get_vocab(llama_get_model(ctx)),exit)) { ++t.eos; return; }
        if (d>=lattice_width) { ++t.limit; return; }
        bool has_child=false;
        for (int j=1; j<width; ++j) has_child|=parent[j]==path[d-1];
        t.frontier+=!has_child;
        const auto * selected=pool[path[d-1]];
        const int count = built_38j ? pool_size[path[d-1]] : k;
        if (std::find(selected,selected+count,exit)!=selected+count) {
            ++t.pruned; ++t.cut[d-1];
        } else {
            ++t.absent; ++t.missing[d-1];
        }
    }
    llama_tokens verify(common_sampler_ptr & owner, llama_context * ctx, const muse_race & random, int pos, const std::vector<int> & indices) {
        GGML_ASSERT((int)indices.size()==width);
        llama_tokens result;
        device_committed = false;
        recycle_deferred = false;
        std::fill_n(recycled, muse_verify::max_rows, muse_recycle::top_row{});
        if (race && muse38e::options().block) {
            result=joint_verify(owner,ctx,random,pos,indices);
            if (!result.empty()) {
                record(random,ctx,result);
                if (auto * state=random.muse_next_owner.ptr.get()) state->finish(pos,width,result.data(),result.size());
                return result;
            }
            static const bool warned=[] {
                std::fprintf(stderr,"Muse 38e joint verifier fallback to sequential conditional sampling\n");
                return true;
            }();
            (void)warned;
        }
        auto * sampler=owner.get();
        muse38kn_sampling::receipt sampled{};
        if (race && sample_gpu.read(sampler, pos, sampled)) {
            if (muse38kn::validate()) {
                common_sampler_ptr reference(common_sampler_clone(sampler));
                for (int j = 0; j < sampled.count; ++j) {
                    const auto row = indices[sampled.row[j]];
                    const auto fallback = common_sampler_sample(reference.get(), ctx, row);
                    const auto expected = random.target(reference.get(), pos+j, fallback);
                    GGML_ASSERT(expected == sampled.token[j] && "Muse sampled GPU path differs from the CPU sampler");
                    common_sampler_accept(reference.get(), expected, true);
                }
            }
            muse38kn_sampling::advance(sampler, sampled.count);
            result.reserve(sampled.count);
            for (int j = 0; j < sampled.count; ++j) {
                path[j] = sampled.row[j];
                path_input[j] = token[sampled.row[j]];
                common_sampler_accept(sampler, sampled.token[j], true);
                result.push_back(sampled.token[j]);
            }
            static const bool logged = [] {
                std::fprintf(stderr, "Muse 38k-next GPU sampled tree active\n");
                return true;
            }();
            (void) logged;
            record(random, ctx, result);
            if (auto * state = random.muse_next_owner.ptr.get()) state->finish(pos, width, result.data(), result.size());
            return result;
        }
        muse_verify::answer verified{};
        bool gpu_ready = false;
        int checked_rows = 0;
        static const bool requested_gpu_check = std::getenv("MUSE_NEXT_GPU_VERIFY_CHECK") != nullptr;
        if (!race && common_sampler_muse_verify_greedy(sampler)) {
            bool direct_rows = true;
            for (int j=0; j<width; ++j) direct_rows = direct_rows && indices[j] == j;
            if (direct_rows) {
                gpu_ready = gpu_verify.read(verified) && muse_verify::validate(gpu_verify.plan, verified);
                GGML_ASSERT(!verified.committed || gpu_ready);
            }
        }
        if (gpu_ready) {
            recycle_deferred = verified.deferred;
            std::copy_n(verified.alternatives, width, recycled);
            muse38j::validate_recycle_path(verified.row, verified.token, verified.size, verified.alternatives);
        }
        if (gpu_ready && verified.committed) {
            GGML_ASSERT(common_sampler_muse_verify_device_commit(sampler, verified.size - 1));
            result.reserve(verified.size);
            for (int j = 0; j < verified.size; ++j) {
                path[j] = verified.row[j];
                path_input[j] = verified.input[j];
                GGML_ASSERT(common_sampler_muse_accept_gpu_commit(sampler, ctx, verified.token[j]));
                result.push_back(verified.token[j]);
            }
            GGML_ASSERT(llama_muse_branch_finish_device(ctx, path, verified.size));
            device_committed = true;
            record(random, ctx, result);
            if (auto * state = random.muse_next_owner.ptr.get()) state->finish(pos, width, result.data(), result.size());
            return result;
        }
        const bool gpu_check = requested_gpu_check || (gpu_ready &&
                (verified.shadow_commit || (built_38j && muse38j::tree_validate_enabled())));
        int r=0;
        for (;;) {
            const int step = int(result.size());
            path[step]=r;
            path_input[step]=token[r];
            const int row=indices[r];
            llama_token next;
            if (race) {
                const auto fallback=common_sampler_sample(sampler,ctx,row);
                next=random.target(sampler,pos+(int)result.size(),fallback);
                common_sampler_accept(sampler,next,true);
            } else {
                // Each accept can transition the reasoning budget to FORCING.
                // Recheck at each row and discard the remaining GPU path if
                // the host needs to choose any token in this round.
                const int j = int(result.size());
                if (gpu_ready) {
                    GGML_ASSERT(j < verified.size && verified.row[j] == r);
                    const bool permitted = verified.deferred && !gpu_check
                            ? common_sampler_muse_accept_gpu_commit(sampler, ctx, verified.token[j])
                            : common_sampler_muse_can_accept_gpu(sampler, ctx, row, verified.token[j]);
                    if (!permitted) {
                        GGML_ASSERT(!verified.shadow_commit);
                        gpu_ready = false;
                        static const bool logged=[] {
                            std::fprintf(stderr,"Muse IQ2 stateful sampler fallback\n");
                            return true;
                        }();
                        (void)logged;
                    }
                }
                if (gpu_ready && !gpu_check) {
                    next=verified.token[j];
                    if (verified.deferred) {
                        path_input[step]=verified.input[j];
                        static const bool reported_commit = [] {
                            std::fprintf(stderr, "Muse 38g deferred greedy commit active\n");
                            return true;
                        }();
                        (void) reported_commit;
                    } else {
                        common_sampler_accept(sampler,next,true);
                    }
                    static const bool reported=[] {
                        std::fprintf(stderr,"Muse IQ2 greedy GPU path accepted\n");
                        return true;
                    }();
                    (void)reported;
                } else {
                    next=common_sampler_sample_and_accept_n_greedy(sampler,ctx,{row},{}).front();
                    if (gpu_ready) {
                        GGML_ASSERT(next==verified.token[j]);
                        ++checked_rows;
                    }
                }
            }
            result.push_back(next);
            if (gpu_ready && verified.deferred && !gpu_check) {
                const int j = int(result.size());
                if (j == verified.size) break;
                r = verified.row[j];
                continue;
            }
            int found=-1;
            for (int j=r+1;j<width;++j) {
                if (parent[j]==r && token[j]==next) {
                    found=j;break;
                }
            }
            if (found<0) break;
            r=found;
        }
        if (gpu_ready) GGML_ASSERT(int(result.size()) == verified.size);
        record(random,ctx,result);
        if (checked_rows && built_38j && muse38j::tree_validate_enabled()) {
            if (gpu_ready && checked_rows == verified.size) {
                static thread_local bool reported[2]{};
                if (!reported[verified.shadow_commit]) {
                    std::fprintf(stderr, "Muse 38j GPU verifier validated shadow=%d rows=%d\n",
                            int(verified.shadow_commit), checked_rows);
                    reported[verified.shadow_commit] = true;
                }
            }
        } else if (checked_rows) {
            std::fprintf(stderr,"Muse IQ2 greedy GPU path checked rows=%d\n",checked_rows);
        }
        if (auto * state = random.muse_next_owner.ptr.get()) {
            state->finish(pos,width,result.data(),result.size());
        }
        return result;
    }
};

#include "muse-38j-tree-build.h"

