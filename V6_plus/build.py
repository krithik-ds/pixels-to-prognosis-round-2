import json
from pathlib import Path
root=Path(__file__).resolve().parent
nb=json.loads((root.parent/'V6_adaptive/03_predict.ipynb').read_text())
cells=nb['cells']
cells[0]['source']=['# V6 Plus • Validation and prediction\n','Use the original Round 2 competition, PXP-V6-Prepare and PXP-V6-Adaptive-Resume. Keep private. CPU default. Only enable GPU if separately allowed. Check the selected option before submitting.']
code=(root/'refine.py').read_text()+'\ninstall()\n'
cells.insert(-1,dict(cell_type='code',metadata={},outputs=[],execution_count=None,source=code.splitlines(True)))
for c in cells[1:]:
    compile(''.join(c['source']),'notebook','exec')
(root/'03_predict_plus.ipynb').write_text(json.dumps(nb,indent=1))
