// Reversible pair-MC proposal used in a second Metropolis step for spectral Hamiltonians.
#define LJ_MC_LIBRARY
#include "../../liquid/lj_mc.cpp"
struct MeltChain {
    MC m;
    double T,p,b,old_E,old_L;
    std::vector<V3> old_x;
    MeltChain(int cells,int seed,double temp,double pres,double bias,const double* x,double box):
        m(cells,seed,bias),T(temp),p(pres),b(bias) {
        m.L=box;
        for(int i=0;i<m.n;++i) for(int a=0;a<3;++a) m.x[i][a]=x[3*i+a]/box;
        m.energy=m.total(m.L);
    }
    void volume() {
        double v=std::pow(m.L,3),dvlog=.035*(2*m.uniform(m.rng)-1);
        double nl=m.L*std::exp(dvlog/3),nv=std::pow(nl,3),rho=m.n/nv;
        if(rho<.55 || rho>1.12) return;
        double e=m.total(nl), delta=e-m.energy+p*(nv-v)+b*m.n*(rho*rho-std::pow(m.n/v,2));
        if(std::log(m.uniform(m.rng))<-delta/T+(m.n+1)*dvlog) {m.L=nl; m.energy=e;}
    }
};
extern "C" {
void* melt_new(int cells,int seed,double T,double p,double b,const double*x,double L) {
    return new MeltChain(cells,seed,T,p,b,x,L);
}
void melt_propose(MeltChain* c,int sweeps,double* x,double* L,double* E) {
    auto& m=c->m;
    c->old_x=m.x;c->old_L=m.L;c->old_E=m.energy;
    for(int s=0;s<sweeps;++s) {
        for(int k=0;k<m.n/2;++k) m.translate(.105,c->T);
        c->volume();
        for(int k=0;k<m.n/2;++k) m.translate(.105,c->T);
    }
    for(int i=0;i<m.n;++i) for(int a=0;a<3;++a) x[3*i+a]=m.x[i][a]*m.L;
    *L=m.L;*E=m.energy;
}
void melt_reject(MeltChain* c) {
    c->m.x.swap(c->old_x);c->m.L=c->old_L;c->m.energy=c->old_E;
}
void melt_destroy(MeltChain*c){delete c;}
}
