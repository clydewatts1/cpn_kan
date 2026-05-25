import json
import glob
from pathlib import Path

notebooks_info = {
    'kan_results_visualizer.ipynb': {
        'prefix': '',
        'func_str': 'np.sin(np.pi * (x0 + x1))',
        'func_code': 'def target_func(x0, x1):\n    return np.sin(np.pi * (x0 + x1))'
    },
    'kan_results_visualizer_f1_additive_2_1.ipynb': {
        'prefix': 'f1_additive_2_1_',
        'func_str': 'x0 + x1',
        'func_code': 'def target_func(x0, x1):\n    return x0 + x1'
    },
    'kan_results_visualizer_f2_multiply_2_1.ipynb': {
        'prefix': 'f2_multiply_2_1_',
        'func_str': 'x0 * x1',
        'func_code': 'def target_func(x0, x1):\n    return x0 * x1'
    },
    'kan_results_visualizer_f3_quadratic_2_1.ipynb': {
        'prefix': 'f3_quadratic_2_1_',
        'func_str': '(x0 ** 2) + (x1 ** 2)',
        'func_code': 'def target_func(x0, x1):\n    return (x0 ** 2) + (x1 ** 2)'
    },
    'kan_results_visualizer_f4_trig_add_2_1.ipynb': {
        'prefix': 'f4_trig_add_2_1_',
        'func_str': 'np.sin(np.pi * x0) + np.cos(np.pi * x1)',
        'func_code': 'def target_func(x0, x1):\n    return np.sin(np.pi * x0) + np.cos(np.pi * x1)'
    },
    'kan_results_visualizer_f5_trig_mult_2_1.ipynb': {
        'prefix': 'f5_trig_mult_2_1_',
        'func_str': 'np.sin(np.pi * x0) * np.cos(np.pi * x1)',
        'func_code': 'def target_func(x0, x1):\n    return np.sin(np.pi * x0) * np.cos(np.pi * x1)'
    },
    'kan_results_visualizer_f6_rational_2_1.ipynb': {
        'prefix': 'f6_rational_2_1_',
        'func_str': 'x0 / (x1 + 0.1)',
        'func_code': 'def target_func(x0, x1):\n    return x0 / (x1 + 0.1)'
    },
    'kan_results_visualizer_f7_exp_log_2_1.ipynb': {
        'prefix': 'f7_exp_log_2_1_',
        'func_str': 'np.exp(x0 * x1) - np.log((x0 ** 2) + (x1 ** 2) + 1)',
        'func_code': 'def target_func(x0, x1):\n    return np.exp(x0 * x1) - np.log((x0 ** 2) + (x1 ** 2) + 1)'
    },
    'kan_results_visualizer_f8_compositional_2_1.ipynb': {
        'prefix': 'f8_compositional_2_1_',
        'func_str': 'np.exp(np.sin(np.pi * x0) + (x1 ** 2))',
        'func_code': 'def target_func(x0, x1):\n    return np.exp(np.sin(np.pi * x0) + (x1 ** 2))'
    },
    'kan_results_visualizer_f9_high_freq_2_1.ipynb': {
        'prefix': 'f9_high_freq_2_1_',
        'func_str': 'np.sin(10 * np.pi * x0) + np.cos(10 * np.pi * x1)',
        'func_code': 'def target_func(x0, x1):\n    return np.sin(10 * np.pi * x0) + np.cos(10 * np.pi * x1)'
    },
    'kan_results_visualizer_f10_gaussian_ripple_2_1.ipynb': {
        'prefix': 'f10_gaussian_ripple_2_1_',
        'func_str': 'np.sin(4 * np.pi * (x0 * x1)) * np.exp(-5 * (x0 - 0.5)**2 - 5 * (x1 - 0.5)**2)',
        'func_code': 'def target_func(x0, x1):\n    wave = np.sin(4 * np.pi * (x0 * x1))\n    decay = np.exp(-5 * (x0 - 0.5)**2 - 5 * (x1 - 0.5)**2)\n    return wave * decay'
    }
}

import re

for filename, info in notebooks_info.items():
    p = Path(filename)
    if not p.exists():
        print(f"Skipping {filename} as it does not exist.")
        continue
    
    with open(p, 'r', encoding='utf-8') as f:
        nb = json.load(f)
        
    cells = nb.get('cells', [])
    if not cells:
        continue
        
    # The first cell is the markdown cell describing the notebook
    markdown_cell = cells[0]
    src = "".join(markdown_cell['source'])
    # Replace the target function line
    src = re.sub(r'\*\*Target function:\*\*.*?\n', f'**Target function:** `{info["func_str"]}`\n', src)
    markdown_cell['source'] = [line + '\n' for line in src.split('\n')[:-1]]
    
    # We will replace all other cells with two code cells
    code_cell_1 = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import numpy as np\n",
            "from kan_utils import KanVisualizer\n",
            "\n",
            info["func_code"] + "\n",
            "\n",
            f"vis = KanVisualizer(results_dir='../results', prefix='{info['prefix']}', target_func=target_func)"
        ]
    }
    
    code_cell_2 = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "vis.generate_all_plots()"
        ]
    }
    
    nb['cells'] = [markdown_cell, code_cell_1, code_cell_2]
    
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write('\n')

print("Finished refactoring notebooks.")
