#define LJ_MC_LIBRARY
#include "../../liquid/lj_mc.cpp"

int main(int argc, char **argv) {
  if (argc != 6)
    throw std::runtime_error("usage: sample gas|cold seed T rho output");
  const bool gas = std::string(argv[1]) == "gas";
  const double target = std::stod(argv[3]), density = std::stod(argv[4]);
  MC mc(gas ? 2 : 3, std::stoi(argv[2]), 0.);
  mc.L = std::cbrt(mc.n / density);
  mc.energy = mc.total(mc.L);
  std::ofstream out(argv[5], std::ios::binary);
  if (!out)
    throw std::runtime_error("Could not open sample output");
  auto emit = [&](double v) {
    out.write(reinterpret_cast<const char *>(&v), sizeof(v));
  };

  const int warmup = gas ? 800 : 4000;
  for (int sweep = 1; sweep <= warmup + 6000; ++sweep) {
    double t = target;
    if (!gas && sweep <= 1800)
      t = 1.8;
    else if (!gas && sweep <= 2400)
      t = 1.8 + (target - 1.8) * (sweep - 1800) / 600.;
    for (int k = 0; k < mc.n; ++k) {
      double step = gas ? (mc.uniform(mc.rng) < .5 ? .18 : mc.L / 2.) : .115;
      mc.translate(step, t);
    }
    if (sweep <= warmup || (sweep - warmup) % 20)
      continue;
    if (std::abs(mc.energy - mc.total(mc.L)) > 1.e-7)
      throw std::runtime_error("Energy drift");
    emit(mc.L);
    emit(mc.energy);
    for (const auto &pos : mc.x)
      for (double p : pos)
        emit(p * mc.L);
  }
}
