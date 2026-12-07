# Phase 9 Mutation Testing Survivor Classification (`mutmut`)

Scope: `classify_peg_state` and `PegInsertScorer` (`src/kinetiforge/envs/peg_insert.py`).
All `logic` survivors identified in the initial run were killed by adding exact boundary, metric-key, and `observe_step` assertions in `tests/validation/test_mutation_killers.py`.

## Final Survivor Classification (0 Remaining Logic Survivors)

| Mutant | Category | Justification |
| :--- | :--- | :--- |
| `PegInsertScorer.__init____mutmut_{1,3,5,6,7,8,9,10,11,12,13,14,15,16}` | `equivalent` | `__init__` sets placeholder defaults that are unconditionally overwritten by `reset()` before `observe_step()` or `finalize()` is ever called per the `Scorer` protocol. |
| `PegInsertScorer.reset__mutmut_{3,5}` | `equivalent` | `scenario.goal_spec["hole_pos"]` is a list of Python `float`s, so `np.asarray(..., dtype=None)` and `np.asarray(...)` produce identical `float64` arrays as `dtype=np.float64`. |
| `PegInsertScorer.finalize__mutmut_{32,33,45,46}` | `equivalent` | `axis_norm = ||axis||_2`, so `axis[2] / max(axis_norm, 1e-8)` is mathematically bounded in `[-1.0, 1.0]`; loosening or removing one side of `np.clip(..., -1.0, 1.0)` never alters the result for any real vector `axis`. |
| `PegInsertScorer.finalize__mutmut_{103,104,119}` | `equivalent` | `0.65 * depth_frac + 0.20 * align_term + (0.15 if success else 0.0)` is a convex sum of terms in `[0.0, 1.0]`, so its value is mathematically guaranteed to lie in `[0.0, 1.0]`; `np.clip(..., None, 1.0)`, `np.clip(..., 0.0, None)`, and `np.clip(..., 0.0, 2.0)` produce identical outputs. |

- **Logic survivors remaining:** `0`
- **Cosmetic survivors remaining:** `0`
- **Equivalent survivors remaining:** `23`
