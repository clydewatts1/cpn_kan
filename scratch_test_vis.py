import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')

# Add notebooks dir to path so we can import kan_utils
sys.path.append(r'c:\KANCPN\cpn_kan\notebooks\comparison_weight_init')

from kan_utils import KanVisualizer

def main():
    results_dir = r'c:\KANCPN\cpn_kan\results'
    # Pick a prefix we know exists from earlier context, e.g. 'f1_additive_identity_01_lut_init_scale_1.0_'
    # Let's see if we can find one dynamically
    p = Path(results_dir)
    config_files = list(p.glob('*training_config.json'))
    if not config_files:
        print("No configs found in", results_dir)
        return
        
    prefix = config_files[0].name.replace('training_config.json', '')
    print(f"Testing visualizer on prefix: {prefix}")
    
    # We don't have target_func easily available here, but that's fine, plot_surface_2d will skip gracefully
    vis = KanVisualizer(results_dir=results_dir, prefix=prefix)
    vis.generate_all_plots()
    print("Successfully generated all plots!")

if __name__ == '__main__':
    main()
