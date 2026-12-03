// Force kernels in reduced LJ units. Enumerate each physical pair-image edge
// once.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

using V3 = std::array<double, 3>;
constexpr double rc = 2.449489742783178, rn = 6. / 3.4,
                 alpha = 1.64 / (3.4 * 3.4 * 3.4);
struct Edge {
  int i, j;
  V3 u;
  double r;
};
template <class Func>
void pairs(int n, const double *x, const double *L, double cut, Func f) {
  for (int i = 0; i < n; ++i)
    for (int j = i + 1; j < n; ++j) {
      V3 d;
      int lo[3] = {}, hi[3] = {};
      bool skip = false;
      for (int k = 0; k < 3; ++k) {
        double z = x[3 * j + k] - x[3 * i + k];
        z -= L[k] * std::nearbyint(z / L[k]);
        d[k] = z;
        if (std::abs(z) >= cut) {
          skip = true;
          break;
        }
        if (L[k] < 2 * cut) {
          lo[k] = (z - L[k] > -cut) ? -1 : 0;
          hi[k] = (z + L[k] < cut) ? 1 : 0;
        }
      }
      if (skip)
        continue;
      for (int a = lo[0]; a <= hi[0]; ++a)
        for (int b = lo[1]; b <= hi[1]; ++b)
          for (int c = lo[2]; c <= hi[2]; ++c) {
            V3 v = {d[0] + a * L[0], d[1] + b * L[1], d[2] + c * L[2]};
            double sq = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if (sq >= cut * cut)
              continue;
            double r = std::sqrt(sq);
            for (auto &val : v)
              val /= r;
            f(Edge{i, j, v, r});
          }
    }
}
// W_ab = -dU/dF_ab for x' = F x and the same affine deformation of the cell.
// The extensive tensor is symmetric for this rotationally invariant Hamiltonian.
void add(const Edge &e, const V3 &grad, double *force, double *vir) {
  for (int k = 0; k < 3; ++k) {
    force[3 * e.i + k] += grad[k];
    force[3 * e.j + k] -= grad[k];
    vir[k] -= e.r * e.u[k] * grad[k];
  }
  vir[3] -= e.r * (grad[0] * e.u[1] + grad[1] * e.u[0]) / 2;
  vir[4] -= e.r * (grad[0] * e.u[2] + grad[2] * e.u[0]) / 2;
  vir[5] -= e.r * (grad[1] * e.u[2] + grad[2] * e.u[1]) / 2;
}
extern "C" double pair_forces(int n, const double *x, const double *L,
                              double *force, double *vir) {
  double energy = 0;
  std::fill(force, force + 3 * n, 0);
  std::fill(vir, vir + 6, 0);
  pairs(n, x, L, rc, [&](const Edge &e) {
    double p = 1 / std::pow(e.r, 6);
    energy += 4 * (p * (p - 1) - (1. / 46656 - 1. / 216));
    double slope = 24 * p * (1 - 2 * p) / e.r;
    V3 g = e.u;
    for (auto &v : g)
      v *= slope;
    add(e, g, force, vir);
  });
  return energy;
}
void window(double r, double cutoff, double width, double &w, double &dw) {
  double t = std::clamp((r - cutoff + width) / width, 0., 1.), u = 1 - t;
  w = u * u * u * (1 + 3 * t + 6 * t * t);
  dw = -30 * t * t * u * u / width;
}
struct Term {
  Edge geom;
  std::array<double, 13> r, dr;
  std::array<double, 3> a, da;
  std::array<double, 8> Y;
};
extern "C" double nnp_forces(int n, const double *x, const double *L,
                             const double *scale, const double *linear,
                             const double *W, const double *bias,
                             const double *v, double *force, double *vir) {
  std::vector<std::array<double, 25>> feat(n), grad(n);
  std::vector<std::array<double, 24>> moments(n), dm(n);
  std::vector<Term> edges;
  edges.reserve(n * 20);
  constexpr double sqrt3 = 1.7320508075688772935;
  pairs(n, x, L, rn, [&](const Edge &edge) {
    Term e{};
    e.geom = edge;
    double r = edge.r, w, dw;
    window(r, rn, .35, w, dw);
    double inv3 = 1 / (r * r * r), p = inv3;
    for (int k = 0; k < 4; ++k) {
      e.r[k] = w * p;
      e.dr[k] = p * (dw - 3 * (k + 1) * w / r);
      p *= inv3;
    }
    for (int k = 0; k < 9; ++k) {
      double z = (r - (.85 + .105 * k)) / .115, g = std::exp(-.5 * z * z);
      e.r[4 + k] = w * g;
      e.dr[4 + k] = g * (dw - w * z / .115);
    }
    for (int k = 0; k < 13; ++k) {
      feat[edge.i][k] += e.r[k];
      feat[edge.j][k] += e.r[k];
    }
    auto [a, b, c] = edge.u;
    e.Y = {a,
           b,
           c,
           sqrt3 * a * b,
           sqrt3 * b * c,
           (3 * c * c - 1) / 2,
           sqrt3 * a * c,
           sqrt3 * (a * a - b * b) / 2};
    for (int k = 0; k < 3; ++k) {
      double z = (r - (1.02 + .25 * k)) / .19, g = std::exp(-.5 * z * z);
      e.a[k] = w * g;
      e.da[k] = g * (dw - w * z / .19);
      for (int h = 0; h < 8; ++h) {
        moments[edge.i][8 * k + h] += e.a[k] * e.Y[h];
        moments[edge.j][8 * k + h] += (h < 3 ? -1 : 1) * e.a[k] * e.Y[h];
      }
    }
    edges.push_back(e);
  });
  double energy = 0;
  std::fill(force, force + 3 * n, 0);
  std::fill(vir, vir + 6, 0);
  for (int i = 0; i < n; ++i) {
    auto &m = moments[i];
    auto &F = feat[i];
    auto &dF = grad[i];
    int col = 13;
    for (int k = 0; k < 3; ++k)
      for (int h = k; h < 3; ++h) {
        for (int z = 0; z < 8; ++z)
          F[col + (z >= 3)] += m[8 * k + z] * m[8 * h + z];
        col += 2;
      }
    double hidden[8], back[8];
    std::copy(bias, bias + 8, hidden);
    for (int k = 0; k < 25; ++k) {
      double value = F[k] / scale[k];
      energy += value * linear[k];
      for (int j = 0; j < 8; ++j)
        hidden[j] += value * W[8 * k + j];
    }
    for (int h = 0; h < 8; ++h) {
      double t = std::tanh(hidden[h]);
      energy += (t - std::tanh(bias[h])) * v[h];
      back[h] = (1 - t * t) * v[h];
    }
    for (int k = 0; k < 25; ++k) {
      double d = linear[k];
      for (int h = 0; h < 8; ++h)
        d += W[8 * k + h] * back[h];
      dF[k] = d / scale[k];
    }
    col = 13;
    for (int k = 0; k < 3; ++k)
      for (int h = k; h < 3; ++h) {
        for (int z = 0; z < 8; ++z) {
          double coeff = dF[col + (z >= 3)];
          dm[i][8 * k + z] += coeff * m[8 * h + z];
          dm[i][8 * h + z] += coeff * m[8 * k + z];
        }
        col += 2;
      }
  }
  for (const auto &t : edges) {
    const Edge &e = t.geom;
    double slope = 0;
    for (int k = 0; k < 13; ++k)
      slope += (grad[e.i][k] + grad[e.j][k]) * t.dr[k];
    double A[8] = {};
    for (int k = 0; k < 3; ++k)
      for (int h = 0; h < 8; ++h) {
        double g = dm[e.i][8 * k + h] + (h < 3 ? -1 : 1) * dm[e.j][8 * k + h];
        slope += g * t.da[k] * t.Y[h];
        A[h] += g * t.a[k];
      }
    auto [a, b, c] = e.u;
    V3 out = {A[0] + sqrt3 * (b * A[3] + c * A[6] + a * A[7]),
              A[1] + sqrt3 * (a * A[3] + c * A[4] - b * A[7]),
              A[2] + sqrt3 * (b * A[4] + a * A[6]) + 3 * c * A[5]};
    double parallel = out[0] * a + out[1] * b + out[2] * c;
    for (int k = 0; k < 3; ++k)
      out[k] = (out[k] - parallel * e.u[k]) / e.r + slope * e.u[k];
    add(e, out, force, vir);
  }
  return energy;
}
extern "C" void coupling(int n, const double *x, const double *L,
                         double *matrix) {
  int s = 3 * n;
  std::fill(matrix, matrix + s * s, 0);
  pairs(n, x, L, rc, [&](const Edge &e) {
    double sw, dsw;
    window(e.r, rc, .25, sw, dsw);
    double z = alpha * sw / std::pow(e.r, 3);
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        double val = z * ((a == b) - 3 * e.u[a] * e.u[b]);
        matrix[(3 * e.i + a) * s + 3 * e.j + b] += val;
        matrix[(3 * e.j + b) * s + 3 * e.i + a] += val;
      }
  });
}
extern "C" void coupling_backward(int n, const double *x, const double *L,
                                  const double *G, double *force, double *vir) {
  int s = 3 * n;
  std::fill(force, force + 3 * n, 0);
  std::fill(vir, vir + 6, 0);
  pairs(n, x, L, rc, [&](const Edge &e) {
    double sw, dsw;
    window(e.r, rc, .25, sw, dsw);
    double r3 = std::pow(e.r, 3), g = sw / r3, dg = dsw / r3 - 3 * g / e.r;
    double tr = 0, utu = 0;
    V3 h{};
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b) {
        double gab = G[(3 * e.i + a) * s + 3 * e.j + b],
               gba = G[(3 * e.i + b) * s + 3 * e.j + a];
        tr += (a == b) * gab;
        utu += e.u[a] * e.u[b] * gab;
        h[a] += (gab + gba) * e.u[b];
      }
    V3 grad{};
    for (int k = 0; k < 3; ++k)
      grad[k] = 2 * alpha *
                ((tr - 3 * utu) * dg * e.u[k] -
                 3 * g / e.r * (h[k] - 2 * utu * e.u[k]));
    add(e, grad, force, vir);
  });
}
