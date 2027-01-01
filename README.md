# Code for "Rare bending defects and short-chain cyclization in a discrete wormlike chain"

Benaoumeur Bakhti, Mustapha Stambouli University of Mascara, Algeria

This Python code produces every figure and table of the paper, along with the other numbers quoted in the text. It covers a two-dimensional discrete wormlike chain (DWLC) with a two-state kinkable bending potential:

P(γ) ∝ exp(−αγ²/2) + exp(−ε\_k) exp(−α\_k γ²/2)

## Requirements

* Python ≥ 3.8
* numpy, scipy, matplotlib

```
pip install numpy scipy matplotlib
```

Nothing else is needed: no compiled code and no GPU. The run times below are for a 4-core machine with 8 GB of memory.

## Usage

Keep all the files in one folder and run each script from that folder, for example:

```
python figure4.py
```

Each script writes its PDF or prints its numbers in that same folder.

## Models

All lengths are in units of the segment length a.

|model|α|ε\_k|α\_k|p\_k|l\_p/a|
|-|-|-|-|-|-|
|harmonic|20|–|–|0|40.0|
|K1|20|6|0.4|1.643 %|27.93|
|K2 (l\_p-matched)|29.4266|6.5|0.4|1.214 %|40.00|

Physical units, used only for the force axes and the base-pair axis: a = 1.25 nm ≈ 3.7 bp, k\_BT = 4.11 pN nm (298 K).

## Programs

### Library

**`dwlc\\\_core.py`** holds the routines that every other script imports:

* **Single-joint density:** `make\\\_P` returns the normalised P(γ) together with its harmonic and kinked parts.
* **Single-joint statistics:** `z\\\_gamma`, `cos\\\_n` and `lp\\\_over\\\_a`.
* **Matched models:** `matched\\\_alpha` solves for the core stiffness that gives l\_p = 40a.
* **Real-space propagator:** the `Propagator` class propagates the joint position–tangent density. It uses a circulant angular convolution and a bilinear, mass-conserving shift on a grid of spacing h with n\_θ angular bins. It has an origin-cell estimator and a disk estimator.
* **Closure densities:**

  * `closure` gives J\_bond, J\_free and the disk-averaged J for all N in one propagation.
  * `closure\\\_by\\\_defects` gives the defect-resolved closure J\_m with the closing joint resolved (Eq. 16).
  * `extrapolate` applies the O(h²) Richardson step.
* **Transfer matrices:**

  * `force\\\_extension` gives ⟨R\_x⟩/L and p\_k(f).
  * `quenched\\\_extension` handles quenched defects using random transfer products.
  * `y2\\\_linear` evaluates Eq. (14).
  * `bending\\\_tip` gives the tip deflection of a grafted chain.
* **Monte Carlo:**

  * `direct\\\_mc` samples directly.
  * `is\\\_mc\\\_harmonic` does importance sampling around clockwise and anticlockwise rings.
  * `closed\\\_configs`, `closed\\\_configs\\\_harmonic\\\_is` and `min\\\_separation` are used for the excluded-volume test.
* **Plotting style:** shared helpers for the figures.

### Figures

|script|output file|figure|content|time|
|-|-|-|-|-|
|`figure1.py`|fig1.pdf|Fig. 1|(a) schematic of the two routes to a short loop; (b) P(γ) of the three models|seconds|
|`figure2.py`|fig2.pdf|Fig. 2|(a) error against the exact freely-jointed closure density, Eq. (11), at h = a/2, a/4, a/8; (b) grid convergence of J(N=25); (c) tangent correlation|\~5 min|
|`figure3.py`|fig5.pdf|Fig. 3|(a) force–extension curves with the deviation inset; (b) kink fraction p\_k(f) under tension|\~2 min|
|`figure4.py`|fig3.pdf|Fig. 4|(a) J\_bond(N) for N = 8–70; (b) enhancement under bond-weighted and free-end closure, with the long-chain limits of Eq. (15)|\~10 min|
|`figure5.py`|fig6.pdf|Fig. 5|(a,b) share of J\_bond by number of kinked joints for K1 and K2; (c) l\_p-matched scan of the enhancement at N = 25 for α\_k = 0.05, 0.4, 1, 2|\~10 min|
|`figure6.py`|fig4.pdf|Fig. 6|(a) loop free energy −ln(Ja²) against 1/N; (b) enhancement for ε\_k = 5–8 at α = 20|\~3 min|

The output file names are the ones included by the LaTeX source.

* **Shared data:** `figure4.py` computes the cyclization curves once and stores them in `cyclization\\\_data.json`, and `figure6.py` reuses that file. Delete it to recompute.
* **Redrawing Fig. 5:** `figure5.py` stores its data in `figure5\\\_data.json`, and `python figure5.py --replot` redraws the figure without recomputing.

### Tables

|script|table|content|time|
|-|-|-|-|
|`table1\\\_monte\\\_carlo.py`|Table 1|Monte Carlo against the propagator at N = 25 and matched r\_c: direct sampling for K1 and K2, importance sampling for the harmonic chain|\~20 min|
|`convergence\\\_tables.py --table 2`|Table 2|combined spatial and angular convergence (h = a/4…a/16, n\_θ = 48, 96, 192)|\~30 min, 3 GB|
|`convergence\\\_tables.py --table 3`|Table 3|N = 25: dependence on h, n\_θ, box size and capture radius r\_c; h → 0 extrapolation; enhancements at r\_c = 2a|\~10 min|
|`convergence\\\_tables.py --table 4`|Table 4|grid convergence at N = 15 and N = 50|\~10 min|
|`table5\\\_excluded\\\_volume.py`|Table 5|excluded-volume test at N = 25 (k ≥ 5 and k ≥ 3, d = 0, 0.5a, a, 1.6a)|\~30 min|

Options:

* `table1\\\_monte\\\_carlo.py --ladder` adds the direct-sampling check for the harmonic chain at α = 2, 5, 10.
* `--samples-scale x` scales the Monte Carlo sample counts in `table1\\\_monte\\\_carlo.py` and `table5\\\_excluded\\\_volume.py`; for example, 0.01 gives a quick test.

### Numbers in the text

**`text\\\_numbers.py`** prints the numbers quoted in the text that appear in no figure or table. Pick the sections you want (`python text\\\_numbers.py models bending`), or give no argument to run them all.

|section|numbers|time|
|-|-|-|
|`models`|p\_k, l\_p, ⟨cos γ⟩, c₂, z\_γ ratios, long-chain limits (Eq. 15), N\* (Eq. 17)|seconds|
|`r2`|⟨R²⟩ from the propagator against Eq. (6)|\~2 min|
|`closure`|J\_bond versus J\_free enhancements at N = 25|\~2 min|
|`defects`|defect shares, mean number of defects and kinked closing joint at N = 25 (h = a/8)|\~5 min|
|`evenodd`|enhancements at N = 24, 25, 26|\~5 min|
|`seglength`|segment-length test with a′ = a/2|\~15 min|
|`bending`|⟨y²⟩ of a grafted chain (Eq. 14) and tip deflection at 0.1, 1, 5 pN|\~1 min|
|`quenched`|quenched versus annealed force–extension|\~15 min|

## Notes on reproducibility

* **Propagator settings:** unless a script says otherwise, it uses n\_θ = 48 angular bins, box half-width (N + 1)a and the origin-cell estimator. Quoted N = 25 values are the h → 0 extrapolations from h = a/8 and a/16.
* **Monte Carlo seeds:** the Monte Carlo routines use fixed seeds. Results with other seeds or sample counts agree within the quoted standard errors.
* **Agreement with the paper:**

  * The entries of Tables 3 and 4, and the curves of Figs. 4 and 6, are reproduced by this code to within 0.6 %.
  * The extrapolated enhancement ratios at N = 25 (439.9 and 146.8) agree to within 0.3 %.
  * All other figures and tables are reproduced to the digits printed.

## License

MIT License (see `LICENSE`). Anyone may use, copy, modify and distribute this code for any
purpose, including commercial use, provided the copyright notice "Copyright (c) 2027 Benaoumeur
Bakhti" and the license text are kept in all copies or substantial portions of the code.

If you use this code in published work, please cite the paper "Rare bending defects and
short-chain cyclization in a discrete wormlike chain" (B. Bakhti) and this Zenodo record.

