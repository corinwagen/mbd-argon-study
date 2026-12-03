#define LJ_MC_LIBRARY
#include "../../liquid/lj_mc.cpp"

// Independent homogeneous phases. For liquid runs draw N−1/ghost-A and N/B
// distributions separately. Scaled insertion coordinates have unit measure.
static constexpr double centers[] = {-13.,-11.,-9.,-7.,-5.,-3.};
double sigmoid(double x) {return x>=0 ? 1./(1.+std::exp(-x)) : std::exp(x)/(1.+std::exp(x));}

int main(int argc,char** argv) {
    if(argc!=12) throw std::runtime_error("cells T P bias seed minusone equil production stride trials outfile");
    int cells=std::stoi(argv[1]), seed=std::stoi(argv[5]),minusone=std::stoi(argv[6]);
    const double T=std::stod(argv[2]), P=std::stod(argv[3]), b=std::stod(argv[4]);
    const int equil=std::stoi(argv[7]),prod=std::stoi(argv[8]),stride=std::stoi(argv[9]),trials=std::stoi(argv[10]);
    MC m(cells,seed,b);
    if(minusone){m.n--;m.x.pop_back();m.walk.pop_back();m.energy=m.total(m.L);}
    const int n=m.n;
    std::ofstream file(argv[11],std::ios::binary);if(!file)throw std::runtime_error("open");
    auto emit=[&](double v){file.write(reinterpret_cast<const char*>(&v),sizeof(v));};
    auto interact=[&](const V3& p,int exclude){
        double u=0;
        for(int j=0;j<n;++j) if(j!=exclude)u+=m.pair(p,m.x[j],m.L*m.L);
        return u;
    };
    int walls=0;
    for(int sweep=1;sweep<=450+equil+prod;++sweep){
        const bool melt=sweep<=450;
        for(int move=0;move<n;move++)m.translate(melt?.18:.11,melt?1.5:T);
        if(!melt){
            double v=std::pow(m.L,3), q=(2*m.uniform(m.rng)-1)*.035, Lnew=m.L*std::exp(q/3), vnew=v*std::exp(q);
            // Bound the reference density to sample the homogeneous dense branch.
            if(n/vnew<.48)walls++;
            else {
                double u=m.total(Lnew);
                double db=b*n*(std::pow(n/vnew,2)-std::pow(n/v,2));
                double lr=(n+1)*q-(u-m.energy+db+P*(vnew-v))/T;
                if(lr>=0 || std::log(m.uniform(m.rng))<lr){m.L=Lnew;m.energy=u;}
            }
        }
        if(sweep==450+equil){walls=0;std::fill(m.walk.begin(),m.walk.end(),V3{});}
        if(sweep<=450+equil || (sweep-450-equil)%stride!=0)continue;
        const double v=std::pow(m.L,3);
        double insert=0, forward[6]{}, reverse[6]{};
        if(b==0){
            for(int j=0;j<trials;++j){
                V3 site{m.uniform(m.rng),m.uniform(m.rng),m.uniform(m.rng)};
                double d=interact(site,-1)/T-std::log(v/(n+1));
                insert+=std::exp(-d);
                for(int k=0;k<6;k++)forward[k]+=sigmoid(centers[k]-d);
            }
            for(int i=0;i<n;++i){
                double d=interact(m.x[i],i)/T-std::log(v/n);
                for(int k=0;k<6;k++)reverse[k]+=sigmoid(d-centers[k]);
            }
        }
        emit(m.L);emit(m.energy);emit(m.msd());emit(walls);emit(insert/trials);
        for(double s:forward)emit(s/trials);for(double s:reverse)emit(s/n);
        for(const auto &x:m.x)for(double a:x)emit(a*m.L);
    }
    if(!file)throw std::runtime_error("write");
}
