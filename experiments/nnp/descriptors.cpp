// Batched monatomic radial densities and rotation-invariant moments through l=2.
#include <array>
#include <cmath>
#include <vector>
#include <algorithm>

constexpr int nr = 13;
constexpr int na = 3;
constexpr int nf = nr + 2 * na * (na + 1) / 2;
constexpr double cutoff = 6.0 / 3.4;

extern "C" void local_features(int b, int n, const double* x, const double* box, double* out) {
    for (int f=0; f<b; ++f) {
        std::vector<std::array<double, 8*na>> moments(n);
        const double* coord = x + f*n*3;
        const double* cell = box + 3*f;
        double* y = out + f*n*nf;
        for (int i=0; i<n; ++i) for (int j=i+1; j<n; ++j) {
            double d[3], rr = 0;
            for (int a=0; a<3; ++a) {
                d[a] = coord[j*3+a] - coord[i*3+a];
                if (cell[a] > 0) d[a] -= cell[a] * std::nearbyint(d[a] / cell[a]);
                rr += d[a]*d[a];
            }
            if (rr >= cutoff*cutoff) continue;
            const double r = std::sqrt(rr);
            const double t = std::clamp((r - (cutoff-0.35)) / 0.35, 0.0, 1.0);
            // Evaluate at 1-t near cutoff to avoid cancellation.
            const double u = 1-t;
            const double window = u*u*u * (10 + u*(-15 + 6*u));
            const double inv3 = 1.0 / (r*rr);
            double radial[nr] = {};
            double power = inv3;
            for (int k=0; k<4; ++k) {
                radial[k] = window * power;
                power *= inv3;
            }
            for (int k=0; k<9; ++k) {
                const double z = (r - (0.85 + 0.105*k)) / 0.115;
                radial[4+k] = window * std::exp(-0.5*z*z);
            }
            for (int k=0; k<nr; ++k) {
                y[nf*i+k] += radial[k];
                y[nf*j+k] += radial[k];
            }
            double a=d[0]/r, c=d[1]/r, e=d[2]/r;
            double Y[8] = {a,c,e, std::sqrt(3.)*a*c,std::sqrt(3.)*c*e,
                           (3*e*e-1)/2,std::sqrt(3.)*a*e,std::sqrt(3.)*(a*a-c*c)/2};
            for (int k=0; k<na; ++k) {
                const double z = (r - (1.02 + 0.25*k)) / 0.19;
                const double w = window*std::exp(-0.5*z*z);
                for (int m=0;m<8;++m) {
                    moments[i][8*k+m] += w*Y[m];
                    moments[j][8*k+m] += (m<3 ? -w : w)*Y[m];
                }
            }
        }
        for (int i=0;i<n;++i) {
            int component = nr;
            for (int k=0;k<na;++k) for(int h=k;h<na;++h) {
                double dot1=0, dot2=0;
                for(int m=0;m<3;++m) dot1+=moments[i][8*k+m]*moments[i][8*h+m];
                for(int m=3;m<8;++m) dot2+=moments[i][8*k+m]*moments[i][8*h+m];
                y[nf*i+component++] = dot1;
                y[nf*i+component++] = dot2;
            }
        }
    }
}
