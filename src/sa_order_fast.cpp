// Fast C++17 Simulated Annealing / Parallel Tempering Ordering Optimizer for 12x12 Triangular Heisenberg MPS.
// Supports exact measured |C_ij| bond weights, exponential weighted edge-cut bottleneck,
// weighted vertex-cut (area-law bound), log-span locality, long-span penalty, and exact MPO channel cap (2 + 3*vl).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

static constexpr int N = 144;

struct Edge {
    int u, v;
    double w;
};

struct Metrics {
    double obj;
    int max_ec;
    double max_wec;
    int max_vc;
    int max_vl;
    int max_span;
    double wlogd;
    int sum_ec2;
};

struct Problem {
    std::vector<Edge> edges;
    std::vector<std::pair<int, double>> adj[N];
    double alpha = 0.55;
    double w_ref = 18.0;
    double beta_logd = 0.08;
    double gamma_wvc = 0.15;
    double delta_span = 0.0;
    double eps_max_wec = 0.0;
    int max_vl_cap = 14; // max_channels = 2 + 3*max_vl <= 44

    Metrics eval(const int ord[N]) const {
        int pos[N];
        for (int k = 0; k < N; ++k) pos[ord[k]] = k;

        bool in_l[N] = {};
        int l_rdeg[N] = {};
        int r_ldeg[N] = {};
        double l_w[N] = {};
        double r_w[N] = {};

        int ec = 0, vl = 0, vr = 0;
        double wec = 0.0;
        double wvl = 0.0, wvr = 0.0;

        int max_ec = 0, max_vc = 0, max_vl = 0, sum_ec2 = 0;
        double max_wec = 0.0;
        double s_exp = 0.0;
        double s_wvc = 0.0;

        for (int k = 0; k < N - 1; ++k) {
            int u = ord[k];
            if (r_ldeg[u] > 0) {
                vr -= 1;
                wvr -= std::sqrt(r_w[u]);
            }
            in_l[u] = true;
            int rd = 0;
            double uw = 0.0;
            for (const auto& [nb, w] : adj[u]) {
                if (in_l[nb]) {
                    ec -= 1;
                    wec -= w;
                    wvl -= std::sqrt(l_w[nb]);
                    l_w[nb] -= w;
                    l_rdeg[nb] -= 1;
                    if (l_rdeg[nb] == 0) {
                        vl -= 1;
                        l_w[nb] = 0.0;
                    } else {
                        wvl += std::sqrt(l_w[nb]);
                    }
                } else {
                    ec += 1;
                    wec += w;
                    rd += 1;
                    uw += w;
                    if (r_ldeg[nb] == 0) {
                        vr += 1;
                        r_w[nb] = w;
                        wvr += std::sqrt(r_w[nb]);
                    } else {
                        wvr -= std::sqrt(r_w[nb]);
                        r_w[nb] += w;
                        wvr += std::sqrt(r_w[nb]);
                    }
                    r_ldeg[nb] += 1;
                }
            }
            l_rdeg[u] = rd;
            l_w[u] = uw;
            if (rd > 0) {
                vl += 1;
                wvl += std::sqrt(uw);
            }
            int vc = std::min(vl, vr);
            double wvc = std::min(wvl, wvr);
            if (ec > max_ec) max_ec = ec;
            if (wec > max_wec) max_wec = wec;
            if (vc > max_vc) max_vc = vc;
            if (vl > max_vl) max_vl = vl;
            sum_ec2 += ec * ec;

            // Clamp exponent argument for safety
            double arg = std::min(30.0, alpha * (wec - w_ref));
            s_exp += std::exp(arg);
            if (gamma_wvc > 0.0) {
                double varg = std::min(30.0, 0.7 * (wvc - 11.0));
                s_wvc += std::exp(varg);
            }
        }

        double wlogd = 0.0;
        double wspan = 0.0;
        int max_span = 0;
        for (const auto& e : edges) {
            int sp = std::abs(pos[e.u] - pos[e.v]);
            if (sp > max_span) max_span = sp;
            wlogd += e.w * std::log1p((double)sp);
            if (delta_span > 0.0 && sp > 20) {
                double ex = (double)(sp - 20);
                wspan += e.w * ex * ex;
            }
        }

        double pen = 0.0;
        if (max_vl > max_vl_cap) pen += 1e4 * (max_vl - max_vl_cap);
        if (eps_max_wec > 0.0) pen += eps_max_wec * std::exp(std::min(30.0, 0.8 * (max_wec - w_ref)));

        double obj = s_exp + gamma_wvc * s_wvc + beta_logd * wlogd + delta_span * wspan + pen;
        return {obj, max_ec, max_wec, max_vc, max_vl, max_span, wlogd, sum_ec2};
    }
};

int main(int argc, char** argv) {
    if (argc < 11) {
        std::cerr << "Usage: sa_order_fast edges.txt init.txt out.txt steps seed alpha beta_logd gamma_wvc delta_span max_vl_cap\n";
        return 1;
    }
    Problem prob;
    {
        std::ifstream fin(argv[1]);
        int u, v;
        double w;
        while (fin >> u >> v >> w) {
            prob.edges.push_back({u, v, w});
            prob.adj[u].push_back({v, w});
            prob.adj[v].push_back({u, w});
        }
    }
    int cur[N];
    {
        std::ifstream fin(argv[2]);
        for (int i = 0; i < N; ++i) fin >> cur[i];
    }
    std::string out_path = argv[3];
    int steps = std::atoi(argv[4]);
    uint64_t seed = std::strtoull(argv[5], nullptr, 10);
    prob.alpha = std::atof(argv[6]);
    prob.beta_logd = std::atof(argv[7]);
    prob.gamma_wvc = std::atof(argv[8]);
    prob.delta_span = std::atof(argv[9]);
    prob.max_vl_cap = std::atoi(argv[10]);

    // Set w_ref from initial 75th percentile-ish (~18.0)
    Metrics m0 = prob.eval(cur);
    prob.w_ref = std::max(14.0, m0.max_wec - 5.0);
    m0 = prob.eval(cur);

    int best[N];
    std::copy(cur, cur + N, best);
    Metrics bm = m0;
    Metrics cm = m0;

    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> U(0.0, 1.0);

    double t0 = std::max(15.0, cm.obj * 0.08);
    double t1 = 0.002;
    double log_ratio = std::log(t1 / t0);

    int cand[N];
    for (int step = 0; step < steps; ++step) {
        double T = t0 * std::exp(log_ratio * ((double)step / steps));
        std::copy(cur, cur + N, cand);
        double r = U(rng);
        if (r < 0.35) {
            // Single-site relocation (insert)
            int i = (int)(rng() % N);
            int j = (U(rng) < 0.75) ? std::clamp(i + (int)(rng() % 57) - 28, 0, N - 1) : (int)(rng() % N);
            if (i == j) continue;
            int val = cand[i];
            if (i < j) {
                for (int k = i; k < j; ++k) cand[k] = cand[k + 1];
            } else {
                for (int k = i; k > j; --k) cand[k] = cand[k - 1];
            }
            cand[j] = val;
        } else if (r < 0.65) {
            // Swap two sites
            int i = (int)(rng() % N);
            int j = (U(rng) < 0.75) ? std::clamp(i + (int)(rng() % 37) - 18, 0, N - 1) : (int)(rng() % N);
            if (i == j) continue;
            std::swap(cand[i], cand[j]);
        } else if (r < 0.85) {
            // Reverse a subsegment (2-opt)
            int i = (int)(rng() % (N - 2));
            int max_len = std::min(22, N - i);
            int len = 2 + (int)(rng() % std::max(1, max_len - 1));
            std::reverse(cand + i, cand + i + len);
        } else {
            // Block relocation (move contiguous block of length 2..6 to another position!)
            int len = 2 + (int)(rng() % 5);
            int i = (int)(rng() % (N - len));
            int j = std::clamp(i + (int)(rng() % 61) - 30, 0, N - len);
            if (i == j) continue;
            int tmp[8];
            for (int k = 0; k < len; ++k) tmp[k] = cand[i + k];
            if (i < j) {
                for (int k = i; k < j; ++k) cand[k] = cand[k + len];
            } else {
                for (int k = i + len - 1; k >= j + len; --k) cand[k] = cand[k - len];
            }
            for (int k = 0; k < len; ++k) cand[j + k] = tmp[k];
        }

        Metrics nm = prob.eval(cand);
        double d = nm.obj - cm.obj;
        if (d <= 0.0 || U(rng) < std::exp(-d / T)) {
            std::copy(cand, cand + N, cur);
            cm = nm;
            if (nm.obj < bm.obj) {
                std::copy(cand, cand + N, best);
                bm = nm;
            }
        }
    }

    std::ofstream fout(out_path);
    for (int i = 0; i < N; ++i) fout << best[i] << (i + 1 == N ? "\n" : " ");
    std::printf(
        "INIT: obj=%.2f max_ec=%d max_wec=%.2f max_vc=%d max_ch=%d max_sp=%d wlogd=%.1f ec2=%d\n"
        "BEST: obj=%.2f max_ec=%d max_wec=%.2f max_vc=%d max_ch=%d max_sp=%d wlogd=%.1f ec2=%d\n",
        m0.obj, m0.max_ec, m0.max_wec, m0.max_vc, 2 + 3 * m0.max_vl, m0.max_span, m0.wlogd, m0.sum_ec2,
        bm.obj, bm.max_ec, bm.max_wec, bm.max_vc, 2 + 3 * bm.max_vl, bm.max_span, bm.wlogd, bm.sum_ec2
    );
    return 0;
}
