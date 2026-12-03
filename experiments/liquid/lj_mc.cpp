// Isothermal-isobaric Metropolis sampler, reduced LJ units, energy shifted at sqrt(6).
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using V3 = std::array<double, 3>;
constexpr double rc2 = 6.0;
constexpr double vshift = 4.0*(1.0/46656 - 1.0/216);
constexpr double temperature = 0.85, pressure = 0.5;

struct MC {
    int n;
    double bias;
    double L, energy = 0.0;
    std::vector<V3> x, walk;
    std::mt19937_64 rng;
    std::uniform_real_distribution<double> uniform{0, 1};

    MC(int cells, int seed, double b): n(4*cells*cells*cells), bias(b), L(std::cbrt(n/0.80)), x(n), walk(n), rng(seed) {
        const V3 sites[4] = {{0,0,0},{.5,.5,0},{.5,0,.5},{0,.5,.5}};
        int k=0;
        for (int i=0; i<cells; ++i) for (int j=0; j<cells; ++j) for (int h=0; h<cells; ++h)
            for (const auto& s: sites) x[k++] = {(i+s[0])/cells, (j+s[1])/cells, (h+s[2])/cells};
        energy = total(L);
    }
    double pair(const V3& p, const V3& q, double box2) const {
        double f2=0;
        for (int a=0; a<3; ++a) {
            double d = p[a] - q[a];
            d -= std::nearbyint(d);
            f2 += d*d;
        }
        const double r2=box2*f2;
        if (r2>=rc2) return 0;
        const double inv6 = 1.0/(r2*r2*r2);
        return 4.0*inv6*(inv6-1.0)-vshift;
    }
    double total(double box) const {
        double s=0;
        for (int i=0; i<n; ++i) for (int j=0; j<i; ++j) s += pair(x[i],x[j],box*box);
        return s;
    }
    bool translate(double delta, double temp) {
        int i = int(uniform(rng)*n);
        auto xp = x[i];
        V3 dx;
        for (int a=0; a<3; ++a) {
            dx[a] = (uniform(rng)-0.5)*2*delta;
            xp[a] += dx[a]/L;
            xp[a] -= std::floor(xp[a]);
        }
        double de=0;
        for (int j=0; j<n; ++j) {
            if (i!=j) de += pair(xp,x[j],L*L) - pair(x[i],x[j],L*L);
        }
        if (de > 0 && uniform(rng) >= std::exp(-de/temp)) return false;
        x[i]=xp;
        for (int a=0;a<3;++a) walk[i][a]+=dx[a];
        energy += de;
        return true;
    }
    bool volume() {
        double oldv = L*L*L;
        double logratio=(uniform(rng)-0.5)*2*.035;
        double newl=L*std::exp(logratio/3);
        double newv=newl*newl*newl;
        double u=total(newl);
        double db = bias*n*n*n*(1.0/(newv*newv)-1.0/(oldv*oldv));
        double ratio=-(u-energy+db+pressure*(newv-oldv))/temperature+(n+1)*logratio;
        if (ratio<0 && uniform(rng)>=std::exp(ratio)) return false;
        L=newl;
        energy=u;
        return true;
    }
    double msd() const {
        V3 mean{};
        for (const auto& v:walk) for (int a=0;a<3;++a) mean[a]+=v[a]/n;
        double s=0;
        for (const auto& v:walk) for (int a=0;a<3;++a) s+=(v[a]-mean[a])*(v[a]-mean[a]);
        return s/n;
    }
};

#ifndef LJ_MC_LIBRARY
int main(int argc, char** argv) {
    if (argc!=9) throw std::runtime_error("usage: lj_mc cells seed melt equil production stride output.bin bias");
    const int cells=std::stoi(argv[1]), seed=std::stoi(argv[2]), melt=std::stoi(argv[3]),
        equil=std::stoi(argv[4]), production=std::stoi(argv[5]), stride=std::stoi(argv[6]);
    MC m(cells,seed,std::stod(argv[8]));
    std::ofstream stream(argv[7],std::ios::binary);
    if (!stream) throw std::runtime_error("opening output failed");
    int accepts=0, volumes=0;
    const int start=melt+equil;
    auto emit=[&](double v){stream.write(reinterpret_cast<const char*>(&v),sizeof(v));};
    for (int sweep=1;sweep<=start+production;++sweep) {
        const bool hot = sweep<=melt;
        for(int move=0;move<m.n;++move) accepts+=m.translate(hot?.19:.13,hot?1.8:temperature);
        if (!hot) volumes+=m.volume();
        if(sweep==start) {
            accepts=0;volumes=0;
            std::fill(m.walk.begin(),m.walk.end(),V3{});
        }
        if(sweep>start && (sweep-start)%stride==0) {
            const double verified=m.total(m.L);
            if(std::abs(verified-m.energy)>1.e-7) throw std::runtime_error("energy bookkeeping drift");
            emit(sweep-start);emit(m.L);emit(verified);emit(m.msd());
            emit(double(accepts)/(stride*m.n));emit(double(volumes)/stride);
            accepts=0;volumes=0;
            for(auto pos:m.x) for(double a:pos) emit(a*m.L);
        }
    }
    if(!stream) throw std::runtime_error("writing frames failed");
}
#endif
