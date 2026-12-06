# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Added
- `torchtt.TT.interpolate`: one entry point for the cross interpolation with both methods (`method='dmrg'` or `'amen'`). The tensor is given by a function of one or more TT tensors (`x`) or by a function of the indices (`shape`). The result is rounded at the end (`round`), which needs no function evaluations.
- Hooks for the cross interpolation (`torchtt.interpolate.Hook`, argument `hooks`): `on_start`, `before_step`, `on_block`, `after_step`, `after_sweep` and `on_finish`. A hook sees the run through `torchtt.interpolate.State`, can change the settings, replace the values of a block, end the run (`state.stop()`) or continue it although it converged (`state.keep_going()`).
- `torchtt.interpolate.Validate`, a hook that measures the error on a fixed set of entries after every sweep and can take over the stopping test.
- `torchtt.interpolate.Sampler` (argument `sampler`): replaces how a block of function values is obtained, for example from a part of its entries.
- `rank_cap`: a hard limit of the rank during the cross iterations that includes the enrichment (`rmax` only limits the truncation). Both limits take one value or one value per rank.
- `generator`: the random numbers of a cross run (initial approximation and enrichment) can come from a `torch.Generator` instead of the global random stream.
- Example `examples/cross_hooks.py` / `.ipynb`: observing and steering the cross interpolation with hooks and a sampler.
- `torchtt.functional.TTFunction`: a function of several variables `f(x) = g(T(x))` with the coefficients of the basis expansion `g` in a `torchtt.TT` and an optional chain of shears `T` (unit Jacobian, holding their parameters) to a frame with lower ranks. The constructor takes the values on the grid of interpolation points, `TTFunction.from_coeffs` the coefficients, and `TTFunction.interpolate` computes the function with the cross interpolation of `TT.interpolate` (same settings, hooks and samplers). Evaluation, gradient, integration over all or some variables and with a weight (moments), sums and scalar multiples, rounding, composition with a shear and re-expression in other bases or another frame.
- `TTFunction.project`: the L2 projection onto the bases. The cross interpolation runs on the tensor grid of quadrature points (`deg + 1` Gauss points per knot interval by default, or a given rule), and the coefficients are the weighted least-squares fit on that grid, one rank-preserving map per mode. It keeps the integral for clamped B-splines and handles kinks better than interpolation, at about `deg + 1` times the evaluations. `return_error=True` adds the relative residual of the fit as an L2 error estimate. A `TTFunction` with the same shears is projected onto other bases without cross interpolation. `reexpress(projection=True)` uses it.
- `torchtt.functional.Frame`: the grid, the chain of shears and the bases of a cross run of `TTFunction.interpolate` and `project` (grid index to frame point to original point), available to hooks as `state.frame`. Its chain can grow during a run (`push`, `pop`).
- `torchtt.functional.ShearSearch`: a hook for the DMRG cross of `TTFunction.interpolate` that finds a frame while the function is sampled. At a two-site step it picks a rotation, a linear shear or a nonlinear (lower or upper) shear of the plane of the two modes from the block itself (no evaluations), appends it to the chain and keeps it only if one more evaluated block confirms that the rank dropped. Intended use: a search at rank 2, then the accurate cross in the found frame. It finds the correlation coefficient of an AR(1) Gaussian on every bond (ranks 14 to 2), the 45 degree rotation of a correlated 2d Gaussian and the curvature of a banana density.
- Frame changes during a cross run: `state.push_shear()` and `state.pop_shear()`, the event `on_change(state, what)` for hooks and samplers (`Validate` evaluates its entries again), a sweep with a change does not count as converged, and a warning if the run ends right after a half sweep with a change. Blocks of the DMRG step carry the factors the step applies before its truncation (`block.factors`).
- Example `examples/shear_interpolation.py` / `.ipynb`: the shear search tested on five manufactured densities in 6 variables (a chain of bananas, an S-shaped chain, a C with a point in the middle, a spherical shell, Neal's funnel), compared with direct AMEn: evaluations, ranks, error at exact samples, the found shear parameters and slices with the lines of the frame.
- `start='peak'` for `TT.interpolate`, `TTFunction.interpolate` and `project`: the run starts with rank 1 at the largest of 400 random entries (counted, drawn from `generator`). It makes the shear search reliable for functions that are small on most of the grid.
- `torchtt.functional.transforms`: the transformations of `torchtt.nn` (`Transform`, `AffineTransform`, `Rank1Shear`, `TriangularShear`, `TriangularPolyShear`, `SinhArcsinhWarp`, `ComposedTransform`) moved here and are still available from `torchtt.nn`. They can store their parameters (`params=` in the constructor; a vector passed to the call takes precedence, as `TTDensityLayer` does), and the shears have an explicit inverse (`inverse(z)`); other transforms raise `NotImplementedError`. New: `PlaneShear` (lower or upper shear of two neighbouring coordinates with a Hermite polynomial), `plane_rotation` (a plane rotation as three plane shears) and `TriangularShear.from_matrix`.

### Changed
- `torchtt.interpolate.function_interpolate` and `torchtt.interpolate.dmrg_cross` run the implementation behind `TT.interpolate`; their arguments and results are unchanged. There is one DMRG loop (`torchtt._dmrg_approx.dmrg_approx` with callbacks, like `torchtt._amen_approx.amen_approx`) instead of two copies.
- `dmrg_cross` orthogonalizes the initial approximation in both directions, like `function_interpolate` does. An initial approximation with ranks that are too large for its mode sizes no longer fails.
- `_build_two_core_eval_index` and `_build_one_core_eval_index` moved to `torchtt._cross`.
- Settings the cross methods cannot run with raise a `ValueError` before the iterations: `kick=0` with AMEn (failed inside the iteration with a reshape error) and `rmax` below 1 (DMRG returned a meaningless tensor, AMEn kept only the enrichment).

### Fixed
- The DMRG cross interpolation recorded its initial pivots with the mode index and the pivot number swapped, so the first sweep sampled at unrelated entries and an initial approximation (`start_tens`, `x_start`) was not used: starting from the exact answer still changed the approximation by 15% in the first sweep. A good initial approximation now converges in the first sweep with about half the evaluations.
- `dmrg_cross` raised a `TypeError` for a tensor with one mode. It is now evaluated in full.
- `function_interpolate(method='amen')` failed when the function returned another dtype than `dtype` (the DMRG method cast the values). Both methods cast now.
- The DMRG cross interpolation raised a `TypeError` for an `rmax` with one value per rank, which the AMEn version accepted.
- `function_interpolate` passed only the first argument tensor to the function when a list of tensors with one mode was given.

## [0.6.0] - 2026-11-09

### Added
- API documentation for `torchtt.functional`, explaining its use by `torchtt.nn.TTDensityLayer` and linking the existing tutorials (#49).
- `torchtt.matvec`, `torchtt.matmat` and `torchtt.hadamard` compute products with rank truncation (e.g. `(A @ x).round(eps, rmax)`) and choose the algorithm with the `method` argument: `'direct'`, `'dmrg'`, `'amen'` or `'swap'`. The same functions are available as `TT.matvec`, `TT.matmat` and `TT.hadamard` (#48).
- `torchtt.methods` with the frozen dataclasses `Direct`, `DMRG`, `AMEn` and `Swap`. Passing an instance instead of a name changes the parameters of a method, e.g. `method=torchtt.methods.DMRG(nswp=40)`.
- Documentation on which method to choose for a product (#47).
- Documentation of `torchtt.grad`: its relation to PyTorch autograd, which operations can be differentiated and the side effects of `grad()` (#47).
- The DMRG elementwise product also accepts TT matrices.
- The C++ implementation of `torchtt.solvers.amen_solve` supports `use_single_precision`: the local GMRES runs in single precision, while the residuals and the rank truncation use the precision of the input.

### Changed
- The C++ AMEn solver is 1.5–3.4x faster on CPU and GPU (Laplace problems, float64). Its local GMRES orthogonalizes with two passes of classical Gram-Schmidt and copies data to the host once per iteration instead of once per inner product. The local operator is applied as three matrix products without copying its operands. The sweep and the rank truncation need fewer device synchronizations, and SVDs on CUDA use the cuSOLVER method `gesvd` instead of the slower default `gesvdj`.
- Docs: the overview section "About the package" is renamed "Operations in the TT format" and no longer lists the examples. Instead, every example page links to Google Colab and to the notebook on GitHub (`nbsphinx_prolog` in `conf.py`).
- `torchtt.solvers.amen_solve(use_cpp=True)` runs the Python implementation for the calls the C++ solver does not support: complex tensors, `local_solver=2`, `trunc_norm='fro'`, `band_diagonal >= 0` and a list `rmax`. Before, the C++ solver ignored these options or raised an error.
- The Python AMEn solver uses `local_iterations` as the GMRES restart length, like the C++ solver (it used `local_iterations + 1`).

### Fixed
- `TT.sum()` now handles sums over all entries of a TT matrix.
- `torchtt.cat()` rejects mismatched nonconcatenated mode sizes, including singleton dimensions that could silently broadcast.
- `TT.norm()` now handles single-mode tensors and matrices.
- `CompressedTTLayer` preserves output mode order and applies rank limits to the corresponding bonds.
- AMEn handles zero right-hand sides in direct and iterative solves, including C++ interface normalization.
- `GaussianBasis.interpolating_points()` now returns rows for sample points and columns for basis functions, matching `BSplineBasis` and correcting interpolation with nonuniform Gaussian centers.
- Removed the unused, unfinished `torchtt.functional.pdf` module, which contained syntax errors (#50). The basis classes and `torchtt.nn.TTDensityLayer` remain available.
- `from torchtt import *` failed because `__all__` listed `cpp_available` and `fast_hadamard`, which do not exist (the functions are `cpp_enabled` and `fast_hadammard`).
- The Python DMRG products changed the cores of the initial guess passed to them.
- AMEn products returned wrong results for complex tensors; they now raise `IncompatibleTypes`.
- The rank of AMEn products could exceed `rmax` because of the rank enrichment.
- The C++ AMEn solver leaked memory in every iterative local solve.
- `x / scalar` divided the first core of `x` in place, so `x` changed as well; for cores that require gradients it raised an error.
- `x + scalar`, `x - scalar` and the reversed forms failed for TT objects on the GPU.
- The Python AMEn solver with a preconditioner did not truncate the solution, since the truncation applied the preconditioner a second time. The ranks were too large.
- The Python AMEn solver returned wrong results for complex systems with iterative local solves. The projections use the conjugated solution cores, and GMRES and BiCGSTAB use complex inner products and Givens rotations.
- The BiCGSTAB local solver failed on the GPU and always reported convergence.
- The BiCGSTAB local solver (`local_solver=2`) tested its first stopping criterion in absolute instead of relative terms. When the local right-hand side had a norm below 1, which is the usual case in AMEn, it stopped early and the solution of `amen_solve` could miss `eps` by orders of magnitude. A zero right-hand side now returns zero instead of NaN, and an initial guess that already solves the system no longer hangs.
- `trunc_norm='fro'` in `amen_solve` raised `UnboundLocalError`; it truncates the local solution in the Frobenius norm. Invalid values of `trunc_norm` and `local_solver` raise `InvalidArguments`.
- `torchtt.randn`, and therefore the initialization of `LinearLayerTT` and `CompressedTTLayer`, returned infinite or NaN cores, or the wrong variance, when the product of the ranks overflowed int64.
- Docs: broken code in the package overview, placeholders and wrong defaults in the docstrings of `amen_solve`, `amen_mv` and `amen_mm`, and `TT.to` documented that `device=None` moves the tensor to the CPU.

### Deprecated
- `TT.fast_matvec`, `torchtt.fast_mv`, `torchtt.fast_mm`, `torchtt.fast_hadammard`, `torchtt.amen_mv`, `torchtt.amen_mm` and `torchtt.dmrg_hadamard`. They still work and emit a `DeprecationWarning` that names the replacement.

## [0.5.0] - 2026-08-21

### Added
- Composable `Transform` API for `TTDensityLayer` in `torchtt.nn`: `AffineTransform`, `Rank1Shear`, `TriangularShear`, `TriangularPolyShear`, `SinhArcsinhWarp`, and `ComposedTransform` for chaining them.
- `BSplineBasis.eval_sparse()`: returns only the `deg + 1` values that are nonzero at each point together with their basis indices, so work and memory no longer grow with the number of basis functions.
- Gram matrices for the spline basis, including derivative pairings.
- Fokker-Planck PINN example (`examples/fokker_planck_pinn.py` / `.ipynb`).
- Tests for the TT density layer (`tests/test_tt_density_layer.py`), plus substantially wider basis and cross-approximation test coverage.

### Fixed
- Cross approximation (`dmrg_cross` and `function_interpolate`) discarded the `R` factor of the rank-enriching QR whenever the enriched block was *not* rank-deficient, silently returning a wrong interpolant. `R` is now always applied.
- The added-rank count in the left-to-right sweep of `dmrg_cross` was derived from the QR's `Q` rather than its `R`, padding `V` to the wrong width when the enriched block had fewer rows than columns.
- Further GPU fixes in cross approximation: `_maxvol` built its index tensor on the CPU, and several intermediates were cast without also being moved to `device`.
- `BSplineBasis` now invalidates its cached span bounds on `.to()`, `.cuda()`, `.float()` and friends, since a cast can collapse neighbouring knots.

### Changed
- **Breaking**: `TTDensityLayer(..., linear_transformation=...)` is replaced by `TTDensityLayer(..., transform=...)`, which takes a `Transform` instance.
- **Breaking**: the static `TTDensityLayer.input_requireemnt(N, R, linear_transformation)` becomes the instance method `TTDensityLayer.input_requirement()` (typo fixed).
- `examples/deep_tt_density/` (`generate_data.py`, `main.py`, `trainer.py`) is consolidated into a single `examples/deep_tt_density.py` / `.ipynb`.
- `_build_two_core_eval_index` moved from `torchtt.interpolate` to `torchtt._dmrg` and rewritten without `kron`.
- Documentation version now tracks the package version instead of being pinned to `2.0`.

## [0.4.0] - 2026-06-28

### Added
- Deep TT density estimation and deep TT pdf estimation
- AMEN cross and approximation, plus a new layer
- Compressed layer functionality
- Bayesian inference example and other new examples

### Fixed
- Cross approximation on GPU (resolved unravel_index issue)
- Various testing fixes and general file cleanup

### Changed
- Updated JOSS paper (`paper.md` and `paper.bib`)
- Updated documentation and GitHub workflows
- Renamed examples
