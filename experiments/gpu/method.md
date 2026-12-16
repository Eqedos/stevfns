# What the GPU can do for STEVFNs

The useful unit of work here is one complete operating scenario under a
fixed investment plan. A plan must serve all scenarios. Repeatedly solving
similar bounded problems exposes more parallel work than updating one
binary state with a gradient.

## Test problem

A single integer $k\in\{0,\dots,5\}$ adds the same capacity in every zone.
A week has 168 hours. At zone $i$, time $t$ and scenario $s$, choose
low-cost output $0\le a\le k$, backup $0\le b\le10$, stored energy
$0\le h\le15$ and outgoing transfer $0\le f\le1.5$. In a directed ring
each zone receives from its predecessor. The balance residual is

$$
d_{ist}-a_{ist}-b_{ist}+h_{ist}-0.992h_{is,t-1}
+f_{ist}-0.98f_{i-1,s,t}=0.
$$

Incoming stock at the start and outgoing stock at the end are zero. Cost
is $3.9Tk$ plus the mean over equally probable scenarios and zones of
$\sum_t(p_{ist}a_{ist}+5b_{ist}+0.02f_{ist})$. All candidates have enough
backup to serve demand. A different network may need feasibility cuts.
See [validate.py](validate.py) for the same construction with the public API.

## How the algorithm works

1. **Screen.** By default, run primal–dual hybrid gradient on all six fixed plans.
   The [fused shader](fused.wgsl) gives each plan and scenario its own
   workgroup. One invocation holds all zones at an hour, so transfers
   stay local. The group shares prices before the primal update and
   extrapolated stock before the dual update. Separate arrays let each
   phase finish reading its neighbours before the next overwrite. Zones
   are packed four per vector. The last real component connects to the
   first zone even when the final vector is partial. Each hour needs
   $32\lceil Z/4\rceil$ bytes of shared memory for $Z$ zones. At
   168 hours this uses 10,752 bytes for eight zones or 16,128 bytes for
   ten. All iterations
   run in one dispatch, followed by one readback.
   For longer horizons the tiled entry point shares the same update.
   One step depends on at most one hour on either side. To advance
   20 steps with eight zones, load 256 hours and write only the middle
   216. With ten zones, load 170 and write the middle 130. The next
   dispatch reads those results, including the previous tile's storage.
   A shorter final pass uses a smaller overlap. Only the actual first
   and last hours have zero boundary stock. The CPU finish always solves
   a complete scenario. The runner limits GPU storage by batching
   independent scenarios and reports (steps, repetitions, tiles) for
   each pass in `tile_schedule`.
   The [step shader](linked.wgsl) updates one plan, scenario, zone and hour per
   invocation. It reads the previous iterate, including neighbours in time
   and space, then writes to another buffer. Recomputing two nearby flows
   avoids a separate balance dispatch. There is no time-stepping loop inside
   the shader. Only iterations depend on the preceding iteration.
2. **Bound.** Each approximate resource price vector can lower-bound the
   cost of every plan whose only change is variable bounds. Use the original
   data for the calculation. The primal iterate itself can violate balances.
3. **Repair.** Clip transfers to their limits. For this specific load range
   the updated demand remains between zero and backup capacity. Work
   backwards to determine how much stock future demand can absorb, then
   forwards to construct feasible storage and generation. This gives an
   upper bound. The [parallel version](fast_bounds.py) evaluates both
   bounds in FP64 using one task per plan, scenario and zone. It computes
   adjusted demand and headroom together, then reuses the headroom buffer
   for the repaired inventory. New assets or different limits require their own repair.
4. **Eliminate.** Drop a candidate only if its lower bound exceeds the best
   feasible upper bound by more than the numerical tolerance. Keep ties.
   Repeat the same complete scenario checks on the surviving plans.
5. **Finish.** In the [forest solver](forest.py), a generator column
   touches one balance and a transfer or storage column touches two.
   First [postpone transfers](transfer.py) when stock and future line
   limits allow it. Delaying $q$ adds $q$ to source stock and removes
   $0.98q$ at the destination. The line then needs to carry only $0.992q$
   at the next hour. A backward pass finds room for deferred flow and a
   forward pass applies it. This preserves the original residuals, so
   infeasible guesses still require a full solve.
   Grow a tree from each proposed marginal generator using approximate
   interior flows. Solve for prices from roots to leaves and flows in
   reverse. Nonbasic flows take the bound indicated by their reduced
   cost. A dual simplex pivot detaches a subtree at a violated bound,
   shifts its prices until another column can enter, then restores the
   balances along the changed paths. A cycle, pivot limit or failure to
   verify every original constraint and the full primal-dual gap triggers
   the HiGHS fallback. The initial guesses never certify a plan.
   The [HiGHS fallback](polish.py) uses reduced costs to guess which variables should sit at a
   bound. Fix a variable only when the repaired schedule also places it
   there. Solve the smaller LP. Check all original constraints and compute
   the full primal-dual gap. Restore incorrectly fixed variables and retry,
   up to the full LP if needed.
6. **Split.** With $k$ fixed, each complete scenario is independent.
   [split.py](split.py) shares the sparse topology across CPU workers.
   [layout.py](layout.py) caches read-only coefficients by zone and hour
   counts, and variable bounds by capacity. First calls include filling
   the cache. Every solve reloads demand and prices and starts fresh bases.
   On long horizons with spare workers, [windows.py](windows.py) solves
   overlapping sections in parallel to propose flows and prices. Each
   section includes at least 512 core hours before rounding, with 120
   extra hours on either side where possible. The combined proposal must
   pass the full-horizon balance, bound and duality checks, including
   all storage links at joins. A rejected proposal can suggest a basis for
   a full solve. Local LP objectives never enter the investment decision.

For a fixed plan with constraints $Ax=d$ and $0\le x\le u(k)$, any price
vector $y$ yields

$$
L(k;y) = d^\top y+\sum_j u_j(k)\min(0,c_j-(A^\top y)_j).
$$

This follows by minimizing $c^\top x+y^\top(d-Ax)$ over the box.
The lower bound is affine in $k$ for this model. It is valid before
convergence. Take the strongest bound across price guesses for each
scenario, then average. Keep coupled zones together. The proof assumes
finite bounds. See [OR-Tools' mathematical description of PDLP](https://developers.google.com/optimization/lp/pdlp_math)
for the importance of corrected dual objectives. The code checks numerical
tolerances in double precision. It is not a formal interval-arithmetic proof.

## Optional CPU presolve

At uniform price 5, both storage and transfer have positive reduced cost.
Backup on its own serves every load in these profiles. The lower bound
therefore equals the backup-only cost at zero capacity. Its slope including
investment is the number of hours times the fee minus the saving from
running one extra unit at every hour, averaged over zones and scenarios.
A strictly positive slope proves that building nothing is optimal.
For levels no greater than the minimum load, that same price certifies
running every cheap unit at capacity with no storage or transfers.
At zero investment cost the largest capacity can reproduce any smaller
plan, so only its dispatch needs to be solved. The fixed-work hardware
comparison disables these shortcuts.

## Adaptive planning

With `--adaptive`, both paths first construct inventory schedules in FP64.
The [inventory pass](adaptive.py) stores spare generation locally and then
works backwards to leave just enough stock for later deficits. Spare output
can replace backup generation in other zones along lines with room. Each
line carries the sent amount after all previous losses. Limiting this search
to 32 links bounds the work on large rings. The final LP still includes
every line. The code checks every box and balance before using a cost.

Starting from a backup price of five where needed, the algorithm propagates
discounted future values backwards along storage and then tries two rounds
of neighbouring prices. Half a line's capacity is a guess for export when
estimating prices. All cuts still use the full bounds and actual costs.
It starts at sizes three and four, then constructs additional schedules for
any other size the cuts could not rule out. This also works when the
optimum lies outside the initial pair. The uniform price bound above covers
all sizes, including the exact dispatch up to the minimum load.

On the CPU the schedule itself proposes a starting basis. The GPU refines
only the surviving plans with PDHG, so the iteration setting applies to
the GPU alone in this mode. The GPU may save pivots but adds transfer and
launch costs. A proven no-build decision skips the device on both paths.
The same full FP64 certificate and HiGHS recovery apply throughout.

## Lessons for the main package

- **Precompute sparse layouts.** In a three-run laptop profile of two
  scenarios and 8,760 independent hours, the installed SciPy path took
  about 1.02 seconds, of which 0.14 seconds was the solver interface.
  With storage those figures were 2.10 and 0.61 seconds. A hand-built
  sparse equivalent including primal checks took 0.10 and 0.57 seconds
  respectively. Cache sparsity and time indices separately from changing
  prices, loads and bounds. Re-evaluate callbacks when input data changes.
- **Do less work first.** A specialized CPU dynamic program for one storage
  chain recovered schedules for all six plans in about 80 ms on 720 hours
  and 12 scenarios. Its sorted marginal-cost construction does not directly
  cover transfers between locations. Do not assume GPUs win every model.
- **Verify candidate reductions.** On 24 seed and fee combinations,
  allowing fixes based on raw GPU iterates led to 16 full LP fallbacks
  across 30 surviving plan solves. Using the repaired point removed all 16
  in that sample. Both versions were checked against enumerated LPs.
  The final split method matched all 48 test cases on both devices to
  within $10^{-6}$, including twelve cases with a deliberately tied optimum.
- **Keep the solver interchangeable.** Test a general sparse PDLP backend
  alongside structure-specific kernels. The [energy-system solver study](https://arxiv.org/abs/2605.04605)
  flags accuracy tradeoffs. Compare time to equal feasibility and optimality
  targets. For a different decomposition, see [GPU proximal message passing](https://arxiv.org/abs/2410.17203).
- **Scale integer decisions carefully.** Six plans can be evaluated directly.
  With many investments, use a master MILP with scenario cuts or batch
  related LP relaxations. See [batched first-order methods for MIP](https://arxiv.org/abs/2601.21990).
  Integer operations within scenarios need additional discrete search.
  A relaxed solution cannot certify an integer schedule by itself. For
  nonlinear convex recourse, use appropriate dual bounds and proximal
  operators. The LP formula above does not automatically extend to general
  nonconvex rules.

The benchmark is a research prototype for this bounded model. It does not
automatically lower arbitrary STEVFNs graphs into GPU kernels. Its speed
also reflects direct array assembly and specialized reductions.
