"""Turn the b12x kernels of local-inference-lab/flashinfer (flashinfer/experimental/b12x,
which imports itself as `b12x` through a compat shim) into a standalone package `b12xf`,
so it can sit beside the older b12x inside SGLang's FlashInfer without either shadowing
the other.

usage: python3 vendor_b12xf.py <copied b12x dir> <dir holding _flashinfer_*.py>
"""
import pathlib, re, shutil, sys

root = pathlib.Path(sys.argv[1])
site = pathlib.Path(sys.argv[2])
shutil.copy(site / "_flashinfer_device_constants.py", root / "_fi_device_constants.py")
shutil.copy(site / "_flashinfer_filelock.py", root / "_fi_filelock.py")
shutil.rmtree(root / "_compat", ignore_errors=True)
for d in root.rglob("__pycache__"):
    shutil.rmtree(d, ignore_errors=True)
for p in root.rglob("*.py"):
    s = o = p.read_text()
    s = s.replace("flashinfer.experimental.b12x", "b12xf")
    s = re.sub(r"\bfrom b12x(?=[.\s])", "from b12xf", s)
    s = re.sub(r"\bimport b12x(?=[.\s,])", "import b12xf", s)
    s = re.sub(r"([\"'])b12x\.", r"\1b12xf.", s)
    s = s.replace("import _flashinfer_filelock as filelock", "from b12xf import _fi_filelock as filelock")
    s = s.replace("from _flashinfer_device_constants import", "from b12xf._fi_device_constants import")
    if s != o:
        p.write_text(s)
# The fork's __init__ re-exports the compat shim; make _api the package body.
shutil.copy(root / "_api.py", root / "__init__.py")
src = root / "_lib" / "source_dependencies.py"
src.write_text(src.read_text().replace('"b12x" + name[len(prefix) :]', '"b12xf" + name[len(prefix) :]'))
for f, a, b in [("loader/_native.py", 'root / "b12x" / "loader"', 'root / "b12xf" / "loader"'),
                ("tools/tuning_ledger.py", '/ "b12x" / "compile"', '/ "b12xf" / "compile"')]:
    q = root / f
    q.write_text(q.read_text().replace(a, b))
print("b12xf ready")
