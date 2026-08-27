"""import path shim for the sub-directoried repository.

the analysis scripts live in topic sub-directories (common/, rq1_emulator_accuracy/,
rq2_computational_cost/, rq3_history_matching/, figures/, tables/) but still import
one another by BARE module name (e.g. `import _s3_emulator_wrappers`) and are run
directly as `python <subdir>/<script>.py` from the repository root. this module
re-adds every code directory to sys.path so those flat imports keep resolving no
matter which sub-directory a script physically lives in.

CPython auto-imports `sitecustomize` at interpreter startup only if it is found on
sys.path -- i.e. only if the repository root is on PYTHONPATH. the pipeline therefore
requires:

    export PYTHONPATH="$PWD"        # run from the repository root

see REPRODUCIBILITY.md. without it, nothing imports and the scripts fail immediately.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.abspath(__file__))
_CODE_ROOTS = ("common", "rq1_emulator_accuracy", "rq2_computational_cost",
               "rq3_history_matching", "figures", "tables")

_dirs = [_ROOT,
         os.path.join(_ROOT, "CIS-seir"),
         os.path.join(_ROOT, "CIS-seir", "sim_study_EoE_fixed")]
for _r in _CODE_ROOTS:
    _base = os.path.join(_ROOT, _r)
    if os.path.isdir(_base):
        for _dp, _dn, _fn in os.walk(_base):
            _dn[:] = [d for d in _dn if d not in (".git", "__pycache__")]
            _dirs.append(_dp)

for _d in _dirs:
    if os.path.isdir(_d) and _d not in sys.path:
        sys.path.insert(0, _d)
