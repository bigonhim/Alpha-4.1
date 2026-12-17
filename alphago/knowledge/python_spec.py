"""BRAIN Python Alpha contract (4.1, from the training material: "Brain Python Alphas" and "How to translate Fast
Expression Alpha into Python Alpha").

Used as the built-in reference when you paste none on the Python Alphas page, by the local code check
(engine/python_alpha.py) and by the FASTEXPR -> Python translation prompt.
"""

from __future__ import annotations

#: Only this BRAIN import may appear in the alpha's code (Brain / BrainCache / brain.models make the simulation fail).
ALLOWED_BRAIN_IMPORT = "brain.alphas"
#: Regions and field types Python alphas cannot use.
UNSUPPORTED_REGIONS = frozenset({"GLB"})
DEFAULT_LOOKBACK = 21
FUNDAMENTAL_LOOKBACK = 250            # sparse fundamentals need room for backfill

EXAMPLE = '''\
from brain.alphas import alpha
import numpy as np
import numpy.typing as npt


def pasteurize(a, u):
    a = a.copy()
    a[~u.astype(bool)] = np.nan
    return a


def neutralize(a):
    a0 = np.nan_to_num(a, nan=0, posinf=0, neginf=0)
    return a - np.mean(a0)


def scale(a):
    a0 = np.nan_to_num(a, nan=0, posinf=0, neginf=0)
    norm = np.linalg.norm(a0, ord=1)
    return a / norm if norm > 0 else a


@alpha(
    data=["returns"],
    store=[],
)
def mean_reversion(data, store) -> npt.NDArray[np.float32]:
    a = -np.nanmean(data.returns, axis=0).astype(np.float32)
    a = pasteurize(a, data.universe[-1])
    a = scale(neutralize(a))
    return a.astype(np.float32)
'''

STORE_EXAMPLE = '''\
@alpha(data=["returns"], store=[{"name": "buf", "dims": "xi", "extend": np.float64(0)}])
def rolling_reversion(data, store) -> npt.NDArray[np.float32]:
    raw = -np.nanmean(data.returns, axis=0)
    if store.buf is None:
        store.buf = raw[np.newaxis, :]
    else:
        store.buf = np.vstack([store.buf, raw])[-10:]
    return np.nanmean(store.buf, axis=0).astype(np.float32)
'''

RULES = """\
BRAIN Python Alpha contract (official):
- One self-contained module. Imports: numpy (and numpy.typing), and from BRAIN ONLY `from brain.alphas import alpha`.
  Never import Brain, BrainCache or brain.models in the alpha (the simulation fails). No local files.
- Every alpha is ONE function decorated with exactly one @alpha(data=[...], store=[...]); it takes exactly two
  parameters (data, store) and returns a 1-D numpy float32 array of shape [n_instruments]. Finish with
  .astype(np.float32) (np.nanmean etc. silently promote to float64 -> "Alpha vector is not float32").
- data=[...] lists MATRIX field names; each becomes data.<field>, a read-only 2-D array [rows, n_instruments],
  rows = lookback + 1 when the window is full; today is the last row (data.x[-1]). During warm-up there are fewer rows:
  reductions over [-d:] are safe, explicit back-indexing (x[-1-d]) must check x.shape[0].
- data.universe (int 1/0) is always there: never list "universe" in data. Use data.universe[-1] as today's mask.
- Data arrays are read-only: .copy() before changing them ("assignment destination is read-only").
- store=[...] keeps state between days, only for path-dependent logic (trade_when, keep, hump, running means, buffers).
  A typed entry {"name": n, "dims": "i" | "xi" | "ii", "extend": np.float64(0)} auto-extends along instruments; the
  extend value must be a NumPy scalar of the array's dtype (np.float64(0), np.float32(np.nan)); never bare np.nan, 0 or
  0.0. Detect the first call with store.<name> is None and assign back to store.<name> every step.
- Integer fields hold missing values as the dtype minimum (np.iinfo(np.int32).min): cast to float32 and set those to NaN.
- Per-share fields (close, open, high, low, eps, book value per share) jump on splits: adjust with adjfactor,
  adjusted = x / ((adjfactor - 1).cumsum() + 1); returns is already adjusted.
- Only MATRIX fields load: no VECTOR fields, no GLB region, no multi-simulation.
- Set the simulation lookback >= the largest window used; sparse fundamentals want lookback ~250 for backfill.
- Keep the idea simple: added complexity must buy a meaningful improvement (Sharpe 2.0 -> 2.05 is not worth it).
"""


def reference_text() -> str:
    return RULES + "\nEXAMPLE (stateless):\n" + EXAMPLE + "\nEXAMPLE (state across days):\n" + STORE_EXAMPLE
