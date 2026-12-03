// Bulk NPT branch samples for free-energy differences at solid–liquid coexistence.
// Uses identical energy-shifted pair moves to the independently validated LJ sampler.
#define LJ_MC_LIBRARY
#include "../../liquid/lj_mc.cpp"

int main(int argc, char** argv) {
    if(argc != 12) throw std::invalid_argument("cells seed solid T p b pre eq prod stride path");
    const int cells=std::stoi(argv[1]),seed=std::stoi(argv[2]),solid=std::stoi(argv[3]);
    const double T=std::stod(argv[4]),p=std::stod(argv[5]),b=std::stod(argv[6]);
    const int pre=std::stoi(argv[7]),eq=std::stoi(argv[8]),prod=std::stoi(argv[9]),stride=std::stoi(argv[10]);
    MC m(cells,seed,b);
    m.L = std::cbrt(m.n/(solid?.938:.828));
    m.energy=m.total(m.L);
    auto volume=[&]() {
        const double v=std::pow(m.L,3),dvlog=.035*(2*m.uniform(m.rng)-1);
        const double proposed=m.L*std::exp(dvlog/3),vv=std::pow(proposed,3),rho=m.n/vv;
        // A broad density wall defines condensed restricted branches at metastable pressures.
        if(rho<.55 || rho>1.12) return;
        const double u=m.total(proposed);
        const double de=u-m.energy+p*(vv-v)+b*m.n*(rho*rho-std::pow(m.n/v,2));
        if(std::log(m.uniform(m.rng)) < -de/T+(m.n+1)*dvlog) {m.energy=u;m.L=proposed;}
    };
    std::ofstream out(argv[11],std::ios::binary);
    if(!out) throw std::runtime_error("cannot write");
    auto emit=[&](double d){out.write(reinterpret_cast<const char*>(&d),sizeof(d));};
    for(int sweep=1; sweep<=pre+eq+prod; ++sweep) {
        const bool hot=!solid && sweep<=pre;
        for(int i=0;i<m.n;i++) m.translate(hot?.18:(solid?.10:.13),hot?1.8:T);
        if(sweep>pre) volume();
        if(sweep==pre+eq) std::fill(m.walk.begin(),m.walk.end(),V3{});
        if(sweep>pre+eq && (sweep-pre-eq)%stride==0) {
            const double u=m.total(m.L);
            if(std::abs(u-m.energy)>1e-6) throw std::runtime_error("energy bookkeeping mismatch");
            emit(m.L);emit(u);emit(m.msd());
            for(auto x:m.x) for(auto d:x) emit(d*m.L);
        }
    }
}
