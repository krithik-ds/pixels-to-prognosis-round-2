from pathlib import Path
import json, zipfile
root = Path(__file__).resolve().parent
sources = {p.name:p.read_text() for p in sorted((root/'pxp').iterdir()) if p.suffix in ('.py','.txt','.yaml')}
for name, module, note, settings, run in [
 ('01_prepare','prepare','CPU only. Attach only the original Round 2 competition. Keep outputs private.', '', 'prepare.run()'),
 ('02_train','learn','T4 x2. Attach only V6 preparation output. Confirm the official compute accounting before enabling. Enter all chargeable prior hours, including failed attempts. Zero requires verified fresh eligibility. For recovery only, attach your own interrupted V6 output and set RESUME_DIR to its scratch_model directory.',"""RULES_CONFIRMED = False
USED_T4_HOURS = None
RESUME_DIR = None
if RULES_CONFIRMED is not True or USED_T4_HOURS is None:
    raise ValueError("Confirm rules and actual cumulative chargeable usage first")""", 'learn.run(START, USED_T4_HOURS, resume=RESUME_DIR)'),
 ('03_predict','predict','Attach original competition, V6 preparation and completed V6 training outputs. CPU by default. GPU inference requires confirmation that it is separately allowed.',"""ALLOW_SEPARATE_GPU_INFERENCE = False
EXPORT_TEST = True
import torch
if torch.cuda.device_count() and ALLOW_SEPARATE_GPU_INFERENCE is not True:
    raise ValueError("Use CPU or verify separate GPU inference allowance first")""",'predict.run(START, export=EXPORT_TEST)')]:
 code = f"""from pathlib import Path
import sys
package = Path('/kaggle/working/v6_source/pxp')
if 'pxp' in sys.modules:
    raise RuntimeError('Use a clean runtime')
package.mkdir(parents=True)
sources = {sources!r}
for filename, body in sources.items():
    (package/filename).write_text(body, encoding='utf-8')
sys.path.insert(0,str(package.parent))
from pxp import {module}
assert Path({module}.__file__).parent == package
"""
 cells=[dict(cell_type='markdown',metadata={},source=[f'# Pixels to Prognosis • V6 adaptive • {name}\n\n'+note])]
 for src in ['import time\nSTART = time.monotonic()\n'+settings,code,run]:
  compile(src,name,'exec')
  cells.append(dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=src.splitlines(True)))
 (root/(name+'.ipynb')).write_text(json.dumps(dict(nbformat=4,nbformat_minor=4,metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'}},cells=cells),indent=1))
with zipfile.ZipFile(root/'V6_adaptive.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(root.glob('*.ipynb'))+ [root/'pxp'/k for k in sources]+[root/k for k in ['build.py','README.md','test_v6.py','benchmark.py']]:
  z.write(p,p.relative_to(root))
