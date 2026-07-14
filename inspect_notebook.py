import json
from pathlib import Path

for name in ['flood_prediction_.ipynb', 'flood prediction .ipynb']:
    path = Path(name)
    if not path.exists():
        continue
    print(f'=== {name} ===')
    nb = json.loads(path.read_text(encoding='utf-8'))
    for i, cell in enumerate(nb['cells']):
        if cell.get('cell_type') != 'code':
            continue
        src = ''.join(cell.get('source', []))
        if any(k in src.lower() for k in ['ipywidgets', 'distplot', 'fileupload', 'xgboost', 'train_test_split', 'seaborn', 'input(']):
            print(f'--- cell {i} ---')
            print(src[:2200])
            print()
