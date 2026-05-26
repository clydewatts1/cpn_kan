import json
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from pathlib import Path

try:
    from scipy.optimize import curve_fit
    scipy_available = True
except ImportError:
    scipy_available = False

def basis_function(i, k, x, knots):
    """Evaluate B_{i,k}(x) via Cox-de Boor recursion."""
    if k == 1:
        if knots[i] <= x < knots[i + 1]:
            return 1.0
        # Clamp right endpoint to final interval
        if x == knots[-1] and i == len(knots) - 2:
            return 1.0
        return 0.0
    result = 0.0
    ld = knots[i + k - 1] - knots[i]
    if abs(ld) > 1e-10:
        result += ((x - knots[i]) / ld) * basis_function(i, k - 1, x, knots)
    rd = knots[i + k] - knots[i + 1]
    if abs(rd) > 1e-10:
        result += ((knots[i + k] - x) / rd) * basis_function(i + 1, k - 1, x, knots)
    return result

def evaluate_spline(x_vals, weight_vec, knot_vec, order):
    """Evaluate the full spline at each point in x_vals."""
    knots = np.array(knot_vec)
    out = []
    for x in x_vals:
        val = sum(weight_vec[i] * basis_function(i, order, x, knots)
                  for i in range(len(weight_vec)))
        out.append(val)
    return np.array(out)

def evaluate_lut(x_vals, lut_values, min_x, max_x, num_bins):
    """Evaluate the LUT at each point in x_vals using nearest-index lookup."""
    x_arr = np.array(x_vals)
    fractions = (x_arr - min_x) / (max_x - min_x + 1e-15)
    fractions = np.clip(fractions, 0.0, 1.0)
    indices = (fractions * (num_bins - 1)).astype(int)
    return np.array([lut_values[idx] for idx in indices])

class KanVisualizer:
    def __init__(self, results_dir='../results', prefix='', target_func=None):
        self.results_dir = Path(results_dir).resolve()
        self.prefix = prefix
        self.target_func = target_func
        
        plt.rcParams.update({
            'figure.dpi': 120,
            'font.size': 11,
            'axes.titlesize': 13,
            'axes.labelsize': 11,
            'legend.fontsize': 10,
            'lines.linewidth': 1.8,
        })
        
        self.load_data()

    def load_data(self):
        self.mse_df = pd.read_csv(self.results_dir / f'{self.prefix}mse_history.csv')
        self.weights = json.loads((self.results_dir / f'{self.prefix}final_weights.json').read_text())
        self.config = json.loads((self.results_dir / f'{self.prefix}training_config.json').read_text())
        
        self.extension_cycles = self.mse_df.index[self.mse_df['grid_size'].diff() > 0].tolist()
        self.extension_grids = self.mse_df.loc[self.extension_cycles, 'grid_size'].tolist()
        self.has_test = self.mse_df['test_mse'].notna().any()
        
        self.is_lut = 'num_bins' in self.weights
        if self.is_lut:
            self.num_bins = self.weights['num_bins']
            self.order = None
        else:
            self.order = self.weights['order']
            
        prefix_char = 'l' if self.is_lut else 'w'
        self.edge_meta = {
            f'{prefix_char}00': ('Layer 1 · x₀ → h₀', 'steelblue'),
            f'{prefix_char}01': ('Layer 1 · x₀ → h₁', 'deepskyblue'),
            f'{prefix_char}10': ('Layer 1 · x₁ → h₀', 'coral'),
            f'{prefix_char}11': ('Layer 1 · x₁ → h₁', 'tomato'),
            f'{prefix_char}20': ('Layer 2 · h₀ → out', 'mediumseagreen'),
            f'{prefix_char}21': ('Layer 2 · h₁ → out', 'seagreen'),
        }

        self.x_plot = np.linspace(0.0, 1.0, 300)
        self.curves = {}
        for name, edge in self.weights['edges'].items():
            if self.is_lut:
                self.curves[name] = evaluate_lut(self.x_plot, edge['lut'], edge['min_x'], edge['max_x'], self.num_bins)
            else:
                self.curves[name] = evaluate_spline(self.x_plot, edge['weights'], edge['grid'], self.order)
            
        print('=== Training Config ===')
        for k, v in self.config.items():
            print(f'  {k}: {v}')
            
        print(f'\n=== MSE History: {len(self.mse_df)} cycles ===')
        print(self.mse_df.head(3).to_string(index=False))
        
        if self.is_lut:
            print(f'\n=== Weights: {len(self.weights["edges"])} edges, num_bins={self.num_bins} ===')
            for edge_name, edge in self.weights['edges'].items():
                print(f'  {edge_name}: {len(edge["lut"])} bins, range=[{edge["min_x"]}, {edge["max_x"]}]')
        else:
            print(f'\n=== Weights: {len(self.weights["edges"])} edges, grid_size={self.weights["grid_size"]}, order={self.weights["order"]} ===')
            for edge_name, edge in self.weights['edges'].items():
                print(f'  {edge_name}: {len(edge["weights"])} basis weights, {len(edge["grid"])} knots')

    def plot_loss_curves(self):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.plot(self.mse_df['cycle'], self.mse_df['train_mse'], label='Train MSE', color='steelblue')
        if self.has_test:
            ax.plot(self.mse_df['cycle'], self.mse_df['test_mse'],  label='Test MSE',  color='tomato', linestyle='--')
        for cyc, gs in zip(self.extension_cycles, self.extension_grids):
            ax.axvline(cyc, color='grey', linestyle=':', linewidth=1.2, alpha=0.8)
            ax.text(cyc + 0.3, ax.get_ylim()[1] * 0.97, f'grid→{gs}', fontsize=8, color='grey', va='top')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('Mean Squared Error')
        ax.set_title('KAN-CPN Training Loss History')
        ax.legend()
        ax.set_xlim(0, self.mse_df['cycle'].max())
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_loss_curves.png', bbox_inches='tight')
        plt.show()

    def plot_loss_log(self):
        fig, ax = plt.subplots(figsize=(11, 5))
        ax.semilogy(self.mse_df['cycle'], self.mse_df['train_mse'], label='Train MSE', color='steelblue')
        if self.has_test:
            ax.semilogy(self.mse_df['cycle'], self.mse_df['test_mse'], label='Test MSE', color='tomato', linestyle='--')
        for cyc, gs in zip(self.extension_cycles, self.extension_grids):
            ax.axvline(cyc, color='grey', linestyle=':', linewidth=1.2, alpha=0.8)
            ax.text(cyc + 0.3, ax.get_ylim()[1] * 0.7, f'grid→{gs}', fontsize=8, color='grey', va='top')
        ax.set_xlabel('Cycle')
        ax.set_ylabel('MSE (log scale)')
        ax.set_title('KAN-CPN Training Loss History (Log Scale)')
        ax.legend()
        ax.set_xlim(0, self.mse_df['cycle'].max())
        ax.grid(alpha=0.3, which='both')
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_loss_log.png', bbox_inches='tight')
        plt.show()

    def plot_generalisation_gap(self):
        if not self.has_test:
            print('No test data — gap plot skipped.')
            return
        gap = self.mse_df['test_mse'] - self.mse_df['train_mse']
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.fill_between(self.mse_df['cycle'], gap, 0, where=(gap >= 0), color='tomato', alpha=0.4, label='Test > Train (overfit risk)')
        ax.fill_between(self.mse_df['cycle'], gap, 0, where=(gap < 0),  color='seagreen', alpha=0.4, label='Test < Train (generalising)')
        ax.plot(self.mse_df['cycle'], gap, color='black', linewidth=1)
        ax.axhline(0, color='black', linewidth=0.8)
        for cyc in self.extension_cycles:
            ax.axvline(cyc, color='grey', linestyle=':', linewidth=1.0, alpha=0.7)
        ax.set_xlabel('Cycle')
        ax.set_ylabel('Test MSE − Train MSE')
        ax.set_title('Generalisation Gap per Cycle')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_generalisation_gap.png', bbox_inches='tight')
        plt.show()

    def plot_grid_timeline(self):
        fig, ax = plt.subplots(figsize=(11, 3))
        ax.step(self.mse_df['cycle'], self.mse_df['grid_size'], where='post', color='darkorchid', linewidth=2, label='Active grid size')
        for cyc, gs in zip(self.extension_cycles, self.extension_grids):
            ax.annotate(f'→ {gs}', xy=(cyc, gs), xytext=(cyc + 1, gs + 0.3), fontsize=9, color='darkorchid', arrowprops=dict(arrowstyle='->', color='darkorchid', lw=1))
        ax.set_xlabel('Cycle')
        ax.set_ylabel('Grid Size')
        ax.set_title('Adaptive Grid Extension Timeline')
        ax.set_yticks(sorted(self.mse_df['grid_size'].unique()))
        ax.legend()
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_grid_timeline.png', bbox_inches='tight')
        plt.show()

    def plot_spline_curves(self):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        title_prefix = 'Learned LUT' if self.is_lut else 'Learned B-Spline'
        fig.suptitle(f'{title_prefix} Activation Functions — All 6 Edges', fontsize=14, fontweight='bold')
        for ax, (name, (title, color)) in zip(axes.flat, self.edge_meta.items()):
            edge = self.weights['edges'][name]
            y = self.curves[name]
            ax.plot(self.x_plot, y, color=color, linewidth=2)
            if not self.is_lut:
                interior_knots = [k for k in edge['grid'] if 0.0 <= k <= 1.0]
                ax.plot(interior_knots, [y.min() - 0.01] * len(interior_knots), '|', color='grey', markersize=6, alpha=0.6, label='Knots')
                knots = edge['grid']
                greville = [sum(knots[i+1:i+self.order+1]) / self.order for i in range(len(edge['weights']))]
                greville_y = evaluate_spline(greville, edge['weights'], knots, self.order)
                ax.scatter(greville, greville_y, color=color, s=25, zorder=5, alpha=0.8)
            ax.set_title(f'{name}  ·  {title}')
            ax.set_xlabel('x')
            ax.set_ylabel('φ(x)')
            ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_spline_curves.png', bbox_inches='tight')
        plt.show()
        
    def _r2_score(self, y_true, y_fit):
        ss_res = np.sum((y_true - y_fit) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1.0 - ss_res / (ss_tot + 1e-12)

    def _format_params(self, label, params):
        if params is None: return 'fit unavailable'
        if label == 'linear': return f'y = {params[0]:.3f}x + {params[1]:.3f}'
        if label == 'quadratic': return f'y = {params[0]:.3f}x^2 + {params[1]:.3f}x + {params[2]:.3f}'
        if label == 'cubic': return f'y = {params[0]:.3f}x^3 + {params[1]:.3f}x^2 + {params[2]:.3f}x + {params[3]:.3f}'
        if label == 'sine': return f'y = {params[0]:.3f}*sin({params[1]:.3f}x + {params[2]:.3f})'
        if label == 'cosine': return f'y = {params[0]:.3f}*cos({params[1]:.3f}x + {params[2]:.3f})'
        if label == 'sqrt': return f'y = {params[0]:.3f}*sqrt(x) + {params[1]:.3f}'
        if label == 'log': return f'y = {params[0]:.3f}*log(x + 0.01) + {params[1]:.3f}'
        if label == 'sigmoid': return f'y = {params[0]:.3f}/(1+exp(-{params[1]:.3f}(x-{params[2]:.3f})))'
        if label == 'constant': return f'y = {params[0]:.3f}'
        return 'fit unavailable'

    def symbolic_characterisation(self):
        if not scipy_available:
            print("SciPy not available, skipping symbolic characterisation.")
            return

        x_sym = np.linspace(0.0, 1.0, 400)
        if self.is_lut:
            sampled = {edge_name: evaluate_lut(x_sym, edge_data['lut'], edge_data['min_x'], edge_data['max_x'], self.num_bins) for edge_name, edge_data in self.weights['edges'].items()}
        else:
            sampled = {edge_name: evaluate_spline(x_sym, edge_data['weights'], edge_data['grid'], self.order) for edge_name, edge_data in self.weights['edges'].items()}
        
        candidates = [
            ('linear',      lambda x, a, b:       a*x + b,              [1.0, 0.0]),
            ('quadratic',   lambda x, a, b, c:    a*x**2 + b*x + c,     [1.0, 0.0, 0.0]),
            ('cubic',       lambda x, a, b, c, d: a*x**3 + b*x**2 + c*x + d, [1.0, 0.0, 0.0, 0.0]),
            ('sine',        lambda x, a, b, c:    a*np.sin(b*x + c),     [0.5, 3.14, 0.0]),
            ('cosine',      lambda x, a, b, c:    a*np.cos(b*x + c),     [0.5, 3.14, 0.0]),
            ('sqrt',        lambda x, a, b:       a*np.sqrt(np.clip(x, 0, None)) + b, [1.0, 0.0]),
            ('log',         lambda x, a, b:       a*np.log(x + 0.01) + b, [1.0, 0.0]),
            ('sigmoid',     lambda x, a, b, c:    a / (1 + np.exp(-b*(x - c))), [1.0, 5.0, 0.5]),
            ('constant',    lambda x, a:          np.full_like(x, a),    [0.5]),
        ]

        prefix_char = 'l' if self.is_lut else 'w'
        edge_order = [f'{prefix_char}00', f'{prefix_char}01', f'{prefix_char}10', f'{prefix_char}11', f'{prefix_char}20', f'{prefix_char}21']
        edge_paths = {
            f'{prefix_char}00': 'x0 -> h0',
            f'{prefix_char}01': 'x0 -> h1',
            f'{prefix_char}10': 'x1 -> h0',
            f'{prefix_char}11': 'x1 -> h1',
            f'{prefix_char}20': 'h0 -> out',
            f'{prefix_char}21': 'h1 -> out'
        }

        analysis = {}
        for edge_name in edge_order:
            y = sampled[edge_name]
            edge_vals = np.array(self.weights['edges'][edge_name]['lut'] if self.is_lut else self.weights['edges'][edge_name]['weights'])
            fits = {}
            for label, fn, p0 in candidates:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    try:
                        popt, _ = curve_fit(fn, x_sym, y, p0=p0, maxfev=20000)
                        y_fit = fn(x_sym, *popt)
                        r2 = self._r2_score(y, y_fit)
                        fits[label] = {'r2': float(r2), 'params': popt, 'y_fit': y_fit, 'fn': fn}
                    except Exception:
                        fits[label] = {'r2': 0.0, 'params': None, 'y_fit': None, 'fn': fn}
            
            best_label = max(fits, key=lambda name: fits[name]['r2'])
            best_r2 = fits[best_label]['r2']
            if best_r2 < 0.90: best_label = 'unknown'
            
            linear_r2 = fits['linear']['r2']
            is_inc = np.all(np.diff(y) >= -1e-4)
            is_dec = np.all(np.diff(y) <= 1e-4)
            smoothness = float(np.std(np.diff(edge_vals)))
            l2_norm = float(np.linalg.norm(edge_vals))
            symmetry = float(1.0 - np.mean(np.abs(y - y[::-1])) / (y.max() - y.min() + 1e-10))
            
            analysis[edge_name] = {
                'best_label': best_label, 'best_fit': fits.get(best_label, {'r2': 0.0, 'params': None, 'y_fit': None}),
                'best_r2': float(best_r2), 'linear_r2': float(linear_r2), 'monotone_inc': bool(is_inc),
                'monotone_dec': bool(is_dec), 'smoothness': smoothness, 'l2_norm': l2_norm, 'symmetry': symmetry, 'fits': fits
            }

        def shape_text(meta):
            base = 'monotone increasing' if meta['monotone_inc'] else 'monotone decreasing' if meta['monotone_dec'] else 'non-monotone'
            if meta['symmetry'] > 0.90: base += ', symmetric'
            if meta['linear_r2'] > 0.95: base += ', near-linear'
            return base

        def smoothness_label(v):
            return 'smooth' if v < 0.01 else 'moderate' if v < 0.05 else 'oscillating'

        print('=' * 63)
        title_type = 'LUT' if self.is_lut else 'Spline'
        print(f'  KAN-CPN Symbolic Characterisation — Learned {title_type} Activations')
        if self.is_lut:
            print(f"  Network: 2-2-1  |  num_bins={self.num_bins}")
        else:
            print(f"  Network: 2-2-1  |  gridSize={self.weights['grid_size']}  |  order={self.weights['order']}")
        print('=' * 63 + '\n')
        
        for layer_edges, title in [ (edge_order[:4], 'LAYER 1 — Input -> Hidden edges'), (edge_order[4:], 'LAYER 2 — Hidden -> Output edges') ]:
            print(f'  {title}\n  ' + '-' * 60)
            for edge_name in layer_edges:
                meta = analysis[edge_name]
                best_label = meta['best_label']
                print(f"  {edge_name}  {edge_paths[edge_name]}")
                if best_label == 'unknown':
                    print(f"       Best match   : unknown  (R²={meta['best_r2']:.3f})")
                else:
                    print(f"       Best match   : {best_label}  (R²={meta['best_r2']:.3f})")
                    if title.startswith('LAYER 2'):
                        print(f"       Parameters   : {self._format_params(best_label, meta['best_fit']['params'])}")
                print(f"       Shape        : {shape_text(meta)}")
                print(f"       Smoothness   : {meta['smoothness']:.4f} ({smoothness_label(meta['smoothness'])})")
                print(f"       Importance   : L2={meta['l2_norm']:.3f}\n")
                
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharex=True)
        title_prefix = 'Learned LUT' if self.is_lut else 'Learned Spline'
        fig.suptitle(f'Symbolic Characterisation of {title_prefix} Activations', fontsize=14, fontweight='bold')
        for ax, edge_name in zip(axes.flat, edge_order):
            title, color = self.edge_meta[edge_name]
            y = sampled[edge_name]
            meta = analysis[edge_name]
            ax.plot(x_sym, y, color=color, linewidth=2, label=title_prefix)
            if meta['best_label'] != 'unknown' and meta['best_fit']['y_fit'] is not None:
                ax.plot(x_sym, meta['best_fit']['y_fit'], 'k--', linewidth=1.5, label='Best symbolic fit')
            r2 = meta['best_r2']
            badge_color = 'forestgreen' if r2 > 0.95 else 'darkorange' if r2 >= 0.85 else 'firebrick'
            ax.set_title(f"{edge_name} · {meta['best_label']} (R²={r2:.3f})")
            ax.text(0.02, 0.90, f"R²={r2:.3f}", transform=ax.transAxes, fontsize=8, color='white', bbox=dict(boxstyle='round,pad=0.25', fc=badge_color, ec='none', alpha=0.9))
            ax.text(0.02, 0.05, self._format_params(meta['best_label'], meta['best_fit'].get('params')), transform=ax.transAxes, fontsize=7.5, color='black', bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='grey', alpha=0.8))
            ax.set_xlabel('x')
            ax.set_ylabel('φ(x)')
            ax.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_symbolic_characterisation.png', bbox_inches='tight')
        plt.show()

    def plot_spline_overlay(self):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        prefix = 'l' if self.is_lut else 'w'
        styles = {
            f'{prefix}00': ('steelblue',  '-',  'x₀→h₀'),
            f'{prefix}01': ('steelblue',  '--', 'x₀→h₁'),
            f'{prefix}10': ('coral',      '-',  'x₁→h₀'),
            f'{prefix}11': ('coral',      '--', 'x₁→h₁')
        }
        for name, (col, ls, lbl) in styles.items():
            axes[0].plot(self.x_plot, self.curves[name], color=col, linestyle=ls, label=lbl)
        axes[0].set_title('Layer 1 — Input → Hidden Edges')
        axes[0].set_xlabel('x')
        axes[0].set_ylabel('φ(x)')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        styles2 = {
            f'{prefix}20': ('mediumseagreen', '-',  'h₀→out'),
            f'{prefix}21': ('seagreen',       '--', 'h₁→out')
        }
        for name, (col, ls, lbl) in styles2.items():
            axes[1].plot(self.x_plot, self.curves[name], color=col, linestyle=ls, label=lbl)
        axes[1].set_title('Layer 2 — Hidden → Output Edges')
        axes[1].set_xlabel('x')
        axes[1].set_ylabel('φ(x)')
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        title_prefix = 'Learned LUT' if self.is_lut else 'Learned Spline'
        plt.suptitle(f'{title_prefix} Activations Overlaid by Layer', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_spline_overlay.png', bbox_inches='tight')
        plt.show()

    def plot_weight_bars(self):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
        title_prefix = 'Learned LUT Bins' if self.is_lut else 'Learned Basis Weight Vectors'
        fig.suptitle(f'{title_prefix} — All 6 Edges', fontsize=14, fontweight='bold')
        for ax, (name, (title, color)) in zip(axes.flat, self.edge_meta.items()):
            w_vals = self.weights['edges'][name]['lut'] if self.is_lut else self.weights['edges'][name]['weights']
            indices = range(len(w_vals))
            ax.bar(indices, w_vals, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
            ax.set_title(f'{name}  ·  {title}')
            ax.set_xlabel('Bin index i' if self.is_lut else 'Basis index i')
            ax.set_ylabel('Value' if self.is_lut else 'wᵢ')
            ax.grid(axis='y', alpha=0.3)
            if self.is_lut:
                ax.set_xticks(list(indices)[::len(w_vals)//5])
            else:
                ax.set_xticks(list(indices)[::4])
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_weight_bars.png', bbox_inches='tight')
        plt.show()

    def plot_layer1_edge_weights(self):
        prefix = 'l' if self.is_lut else 'w'
        first_edge_key = list(self.weights['edges'].keys())[0]
        weights_per_edge = len(self.weights['edges'][first_edge_key]['lut'] if self.is_lut else self.weights['edges'][first_edge_key]['weights'])
        layer1_edge_order = [f'{prefix}00', f'{prefix}01', f'{prefix}10', f'{prefix}11']
        layer1_edge_labels = {f'{prefix}00': 'X0 -> H0', f'{prefix}01': 'X0 -> H1', f'{prefix}10': 'X1 -> H0', f'{prefix}11': 'X1 -> H1'}
        layer1_edge_colors = {f'{prefix}00': 'steelblue', f'{prefix}01': 'deepskyblue', f'{prefix}10': 'coral', f'{prefix}11': 'tomato'}
        flattened_layer1_weights = []
        for edge_name in layer1_edge_order:
            flattened_layer1_weights.extend(self.weights['edges'][edge_name]['lut'] if self.is_lut else self.weights['edges'][edge_name]['weights'])
        flattened_layer1_weights = np.array(flattened_layer1_weights)
        
        fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True, sharey=False)
        title_prefix = 'Dedicated Layer 1 LUT Values' if self.is_lut else 'Dedicated Layer 1 B-Spline Transition Weights'
        fig.suptitle(title_prefix, fontsize=14, fontweight='bold')
        for ax, edge_name, start_idx in zip(axes.flat, layer1_edge_order, range(0, len(flattened_layer1_weights), weights_per_edge)):
            edge_slice = flattened_layer1_weights[start_idx:start_idx + weights_per_edge]
            control_idx = np.arange(weights_per_edge)
            marker_val = None if self.is_lut else 'o'
            markersize_val = 0 if self.is_lut else 4.5
            ax.plot(control_idx, edge_slice, color=layer1_edge_colors[edge_name], marker=marker_val, markersize=markersize_val, linewidth=2)
            label_suffix = f"({weights_per_edge} Bins)" if self.is_lut else f"({weights_per_edge} Control Weights)"
            ax.set_title(f"Transition {layer1_edge_labels[edge_name]} {label_suffix}")
            ax.set_xlabel('Bin index' if self.is_lut else 'Control weight index')
            ax.set_ylabel('Value' if self.is_lut else 'Weight value')
            if not self.is_lut:
                ax.set_xticks(control_idx)
            ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_layer1_edge_weights.png', bbox_inches='tight')
        plt.show()

    def plot_weight_heatmap(self):
        edge_names = list(self.weights['edges'].keys())
        weight_matrix = np.array([self.weights['edges'][n]['lut'] if self.is_lut else self.weights['edges'][n]['weights'] for n in edge_names])
        fig, ax = plt.subplots(figsize=(10, 5))
        im = ax.imshow(weight_matrix, aspect='auto', cmap='RdYlGn', interpolation='nearest')
        fig.colorbar(im, ax=ax, label='Value' if self.is_lut else 'Weight value')
        ax.set_yticks(range(len(edge_names))); ax.set_yticklabels(edge_names)
        ax.set_xlabel('Bin index i' if self.is_lut else 'Basis index i')
        title_suffix = 'LUT Heat Map — All 6 Edges' if self.is_lut else 'Weight Heat Map — All 6 Edges'
        ax.set_title(f'Learned {title_suffix}')
        if not self.is_lut:
            for r in range(weight_matrix.shape[0]):
                for c in range(weight_matrix.shape[1]):
                    ax.text(c, r, f'{weight_matrix[r, c]:.2f}', ha='center', va='center', fontsize=5.5, color='black')
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_weight_heatmap.png', bbox_inches='tight')
        plt.show()

    def plot_architecture(self):
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_xlim(-0.5, 3.5); ax.set_ylim(-0.5, 3.5); ax.axis('off')
        ax.set_title('KAN-CPN Network Architecture (2-2-1)', fontsize=13, fontweight='bold', pad=15)
        node_pos = {'x0': (0.0, 2.8), 'x1': (0.0, 0.7), 'h0': (1.5, 2.8), 'h1': (1.5, 0.7), 'out': (3.0, 1.75)}
        node_color = {'x0': 'steelblue', 'x1': 'steelblue', 'h0': 'coral', 'h1': 'coral', 'out': 'seagreen'}
        node_label = {'x0': 'x₀\n(input 0)', 'x1': 'x₁\n(input 1)', 'h0': 'h₀\n(hidden)', 'h1': 'h₁\n(hidden)', 'out': 'out\n(output)'}
        for name, (px, py) in node_pos.items():
            circle = plt.Circle((px, py), 0.25, color=node_color[name], zorder=5, alpha=0.9)
            ax.add_patch(circle)
            ax.text(px, py, node_label[name], ha='center', va='center', fontsize=8, color='white', fontweight='bold', zorder=6)
        prefix = 'l' if self.is_lut else 'w'
        edges_def = [
            ('x0', 'h0', f'{prefix}00', (0.05, 0.15)),
            ('x0', 'h1', f'{prefix}01', (0.05, -0.15)),
            ('x1', 'h0', f'{prefix}10', (0.05, 0.15)),
            ('x1', 'h1', f'{prefix}11', (0.05, -0.15)),
            ('h0', 'out', f'{prefix}20', (0.05, 0.15)),
            ('h1', 'out', f'{prefix}21', (0.05, -0.15))
        ]
        layer_colors = {
            f'{prefix}00': 'steelblue',
            f'{prefix}01': 'deepskyblue',
            f'{prefix}10': 'coral',
            f'{prefix}11': 'tomato',
            f'{prefix}20': 'mediumseagreen',
            f'{prefix}21': 'seagreen'
        }
        for frm, to, wkey, (dx, dy) in edges_def:
            x0, y0 = node_pos[frm]; x1, y1 = node_pos[to]
            ax.annotate('', xy=(x1 - 0.25, y1), xytext=(x0 + 0.25, y0), arrowprops=dict(arrowstyle='->', color=layer_colors[wkey], lw=1.8, connectionstyle='arc3,rad=0.05'))
            wx = self.weights['edges'][wkey]['lut'] if self.is_lut else self.weights['edges'][wkey]['weights']
            mx, mn = max(wx), min(wx)
            ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, f'{wkey}\n[{mn:.2f}…{mx:.2f}]', ha='center', va='center', fontsize=7, color=layer_colors[wkey], bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7, ec='none'))
        for lbl, x in [('Inputs', 0.0), ('Hidden', 1.5), ('Output', 3.0)]:
            ax.text(x, 3.35, lbl, ha='center', fontsize=10, color='grey', style='italic')
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_architecture.png', bbox_inches='tight')
        plt.show()

    def print_phase_summary(self):
        phase_boundaries = [0] + self.extension_cycles + [len(self.mse_df)]
        rows = []
        for idx in range(len(phase_boundaries) - 1):
            start_c = phase_boundaries[idx]
            end_c   = phase_boundaries[idx + 1] - 1
            phase_df = self.mse_df.iloc[start_c : end_c + 1]
            gs = phase_df['grid_size'].mode()[0]
            num_basis = self.num_bins if self.is_lut else gs + self.order
            rows.append({
                'Phase': idx + 1, 'Grid size': gs, 'Num basis': num_basis, 'Cycles': len(phase_df),
                'Start train MSE': f"{phase_df['train_mse'].iloc[0]:.6f}", 'End train MSE': f"{phase_df['train_mse'].iloc[-1]:.6f}",
                'End test MSE': f"{phase_df['test_mse'].iloc[-1]:.6f}" if self.has_test else 'N/A',
                'MSE reduction %': f"{100*(phase_df['train_mse'].iloc[0] - phase_df['train_mse'].iloc[-1]) / phase_df['train_mse'].iloc[0]:.1f}%",
            })
        summary_df = pd.DataFrame(rows)
        print(summary_df.to_string(index=False))
        try:
            from IPython.display import display
            display(summary_df.style.set_caption('Training Phase Summary').hide(axis='index'))
        except ImportError:
            pass

    def _kan_predict(self, x0, x1):
        if self.is_lut:
            def lf(x_val, edge_name):
                edge = self.weights['edges'][edge_name]
                return evaluate_lut([x_val], edge['lut'], edge['min_x'], edge['max_x'], self.num_bins)[0]
            h0 = lf(x0, 'l00') + lf(x1, 'l10')
            h1 = lf(x0, 'l01') + lf(x1, 'l11')
            return lf(h0, 'l20') + lf(h1, 'l21')
        else:
            def sf(x_val, edge_name):
                edge = self.weights['edges'][edge_name]
                return evaluate_spline([x_val], edge['weights'], edge['grid'], self.order)[0]
            h0 = sf(x0, 'w00') + sf(x1, 'w10')
            h1 = sf(x0, 'w01') + sf(x1, 'w11')
            return sf(h0, 'w20') + sf(h1, 'w21')

    def plot_pred_vs_true(self):
        train_pred_path = self.results_dir / f'{self.prefix}train_predictions.csv'
        test_pred_path = self.results_dir / f'{self.prefix}test_predictions.csv'
        
        if train_pred_path.exists():
            print(f'Loading pre-calculated training predictions from {train_pred_path.name}')
            train_df = pd.read_csv(train_pred_path)
            y_true_train = train_df['y_actual'].values
            y_pred_train = train_df['y_predicted'].values
        else:
            data_path = Path('..') / self.config['dataset']
            if not data_path.exists():
                print(f'Training data not found at {data_path} — skipping reconstruction plot.')
                return
            print(f'Calculating training predictions from raw data {data_path.name}...')
            data_df = pd.read_csv(data_path, header=None)
            x0_col, x1_col, y_col = data_df.iloc[:, 0], data_df.iloc[:, 1], data_df.iloc[:, 2]
            y_pred_train = [self._kan_predict(x0, x1) for x0, x1 in zip(x0_col, x1_col)]
            y_true_train = y_col.values
            
        residuals_train = np.array(y_pred_train) - y_true_train
        print(f'Reconstructed MSE on training set: {np.mean(residuals_train**2):.6f}')
        
        has_test = False
        if test_pred_path.exists():
            print(f'Loading pre-calculated testing predictions from {test_pred_path.name}')
            test_df = pd.read_csv(test_pred_path)
            y_true_test = test_df['y_actual'].values
            y_pred_test = test_df['y_predicted'].values
            residuals_test = np.array(y_pred_test) - y_true_test
            print(f'Reconstructed MSE on testing set: {np.mean(residuals_test**2):.6f}')
            has_test = True

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        
        # Scatter Plot (Predicted vs True)
        axes[0].scatter(y_true_train, y_pred_train, s=6, alpha=0.4, color='steelblue', label='Train')
        if has_test:
            axes[0].scatter(y_true_test, y_pred_test, s=10, alpha=0.6, color='tomato', marker='x', label='Test')
            
        min_val = min(y_true_train.min(), y_pred_train.min())
        max_val = max(y_true_train.max(), y_pred_train.max())
        if has_test:
            min_val = min(min_val, y_true_test.min(), y_pred_test.min())
            max_val = max(max_val, y_true_test.max(), y_pred_test.max())
            
        lims = [min_val, max_val]
        axes[0].plot(lims, lims, 'r--', linewidth=1, label='y=x (perfect)')
        axes[0].set_xlabel('True value')
        axes[0].set_ylabel('KAN prediction')
        axes[0].set_title('Predicted vs True')
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        # Residuals Histogram
        axes[1].hist(residuals_train, bins=40, color='steelblue', edgecolor='white', alpha=0.7, label='Train')
        if has_test:
            axes[1].hist(residuals_test, bins=40, color='tomato', edgecolor='darkred', alpha=0.5, label='Test', histtype='stepfilled')
            
        axes[1].axvline(0, color='red', linestyle='--')
        axes[1].set_xlabel('Residual (pred − true)')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Residual Distribution')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_pred_vs_true.png', bbox_inches='tight')
        plt.show()

    def plot_predictions_by_feature(self):
        train_pred_path = self.results_dir / f'{self.prefix}train_predictions.csv'
        test_pred_path = self.results_dir / f'{self.prefix}test_predictions.csv'
        
        if not train_pred_path.exists():
            print("train_predictions.csv not found, skipping feature prediction plots.")
            return
            
        train_df = pd.read_csv(train_pred_path)
        
        has_test_pred = test_pred_path.exists()
        if has_test_pred:
            test_df = pd.read_csv(test_pred_path)
            
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Plot for x0
        axes[0].scatter(train_df['x0'], train_df['y_actual'], s=8, color='steelblue', alpha=0.3, label='Train Actual')
        axes[0].scatter(train_df['x0'], train_df['y_predicted'], s=8, color='deepskyblue', alpha=0.3, label='Train Predicted', marker='x')
        if has_test_pred:
            axes[0].scatter(test_df['x0'], test_df['y_actual'], s=12, color='tomato', alpha=0.5, label='Test Actual', marker='o')
            axes[0].scatter(test_df['x0'], test_df['y_predicted'], s=12, color='darkorange', alpha=0.6, label='Test Predicted', marker='x')
        axes[0].set_xlabel('Input x₀')
        axes[0].set_ylabel('Target y')
        axes[0].set_title('Predictions vs x₀')
        axes[0].legend()
        axes[0].grid(alpha=0.3)
        
        # Plot for x1
        axes[1].scatter(train_df['x1'], train_df['y_actual'], s=8, color='steelblue', alpha=0.3, label='Train Actual')
        axes[1].scatter(train_df['x1'], train_df['y_predicted'], s=8, color='deepskyblue', alpha=0.3, label='Train Predicted', marker='x')
        if has_test_pred:
            axes[1].scatter(test_df['x1'], test_df['y_actual'], s=12, color='tomato', alpha=0.5, label='Test Actual', marker='o')
            axes[1].scatter(test_df['x1'], test_df['y_predicted'], s=12, color='darkorange', alpha=0.6, label='Test Predicted', marker='x')
        axes[1].set_xlabel('Input x₁')
        axes[1].set_ylabel('Target y')
        axes[1].set_title('Predictions vs x₁')
        axes[1].legend()
        axes[1].grid(alpha=0.3)
        
        plt.suptitle('KAN Predictions and Actuals across Input Space', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_predictions_by_feature.png', bbox_inches='tight')
        plt.show()

    def plot_pred_vs_true_train(self):
        train_pred_path = self.results_dir / f'{self.prefix}train_predictions.csv'
        if not train_pred_path.exists():
            return
        train_df = pd.read_csv(train_pred_path)
        y_true = train_df['y_actual'].values
        y_pred = train_df['y_predicted'].values
        residuals = y_pred - y_true

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].scatter(y_true, y_pred, s=6, alpha=0.4, color='steelblue')
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        axes[0].plot(lims, lims, 'r--', linewidth=1, label='y=x (perfect)')
        axes[0].set_xlabel('True value')
        axes[0].set_ylabel('KAN prediction')
        axes[0].set_title('Predicted vs True (Train Set Only)')
        axes[0].grid(alpha=0.3)

        axes[1].hist(residuals, bins=40, color='steelblue', edgecolor='white', alpha=0.8)
        axes[1].axvline(0, color='red', linestyle='--')
        axes[1].set_xlabel('Residual (pred − true)')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Residual Distribution (Train Set Only)')
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_pred_vs_true_train.png', bbox_inches='tight')
        plt.show()

    def plot_pred_vs_true_test(self):
        test_pred_path = self.results_dir / f'{self.prefix}test_predictions.csv'
        if not test_pred_path.exists():
            print("test_predictions.csv not found, skipping test-only plot.")
            return
        test_df = pd.read_csv(test_pred_path)
        y_true = test_df['y_actual'].values
        y_pred = test_df['y_predicted'].values
        residuals = y_pred - y_true

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        axes[0].scatter(y_true, y_pred, s=8, alpha=0.5, color='tomato')
        lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
        axes[0].plot(lims, lims, 'r--', linewidth=1, label='y=x (perfect)')
        axes[0].set_xlabel('True value')
        axes[0].set_ylabel('KAN prediction')
        axes[0].set_title('Predicted vs True (Test Set Only)')
        axes[0].grid(alpha=0.3)

        axes[1].hist(residuals, bins=40, color='tomato', edgecolor='white', alpha=0.8)
        axes[1].axvline(0, color='red', linestyle='--')
        axes[1].set_xlabel('Residual (pred − true)')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Residual Distribution (Test Set Only)')
        axes[1].grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_pred_vs_true_test.png', bbox_inches='tight')
        plt.show()

    def plot_bland_altman(self):
        train_pred_path = self.results_dir / f'{self.prefix}train_predictions.csv'
        test_pred_path = self.results_dir / f'{self.prefix}test_predictions.csv'
        
        if not train_pred_path.exists():
            print("train_predictions.csv not found, skipping Bland-Altman plot.")
            return
            
        train_df = pd.read_csv(train_pred_path)
        y_true_train = train_df['y_actual'].values
        y_pred_train = train_df['y_predicted'].values
        
        mean_train = (y_true_train + y_pred_train) / 2.0
        diff_train = y_pred_train - y_true_train
        bias_train = np.mean(diff_train)
        std_train = np.std(diff_train)
        
        has_test = test_pred_path.exists()
        if has_test:
            test_df = pd.read_csv(test_pred_path)
            y_true_test = test_df['y_actual'].values
            y_pred_test = test_df['y_predicted'].values
            mean_test = (y_true_test + y_pred_test) / 2.0
            diff_test = y_pred_test - y_true_test

        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Scatter points
        ax.scatter(mean_train, diff_train, s=8, color='steelblue', alpha=0.4, label='Train')
        if has_test:
            ax.scatter(mean_test, diff_test, s=12, color='tomato', alpha=0.6, marker='x', label='Test')
            
        # Draw mean diff and limits of agreement for Train
        ax.axhline(bias_train, color='darkblue', linestyle='-', linewidth=1.5)
        ax.axhline(bias_train + 1.96 * std_train, color='red', linestyle='--', linewidth=1.2)
        ax.axhline(bias_train - 1.96 * std_train, color='red', linestyle='--', linewidth=1.2)
        
        # Annotations for limits of agreement (placed inside the plot area, aligned right)
        xlim = ax.get_xlim()
        text_x = xlim[0] + (xlim[1] - xlim[0]) * 0.98
        ax.text(text_x, bias_train, f'Mean Bias: {bias_train:.4f}', va='bottom', ha='right', color='darkblue', fontsize=9, fontweight='bold')
        ax.text(text_x, bias_train + 1.96 * std_train, f'+1.96 SD: {bias_train + 1.96 * std_train:.4f}', va='bottom', ha='right', color='red', fontsize=9, fontweight='bold')
        ax.text(text_x, bias_train - 1.96 * std_train, f'-1.96 SD: {bias_train - 1.96 * std_train:.4f}', va='bottom', ha='right', color='red', fontsize=9, fontweight='bold')
        
        ax.set_xlabel('Mean of Actual and Predicted ( (y_actual + y_pred)/2 )')
        ax.set_ylabel('Difference ( y_pred − y_actual )')
        ax.set_title('Bland-Altman Plot')
        ax.legend()
        ax.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_bland_altman.png', bbox_inches='tight')
        plt.show()

    def plot_surface_2d(self):
        if self.target_func is None:
            print("Target function not provided. Skipping 2D Prediction Surface plot.")
            return
        N = 60
        x0_range = np.linspace(0.0, 1.0, N)
        x1_range = np.linspace(0.0, 1.0, N)
        X0, X1 = np.meshgrid(x0_range, x1_range)
        Z_pred = np.array([[self._kan_predict(x0, x1) for x0 in x0_range] for x1 in x1_range])
        Z_err = np.abs(Z_pred - self.target_func(X0, X1))

        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        kw = dict(origin='lower', extent=[0, 1, 0, 1], aspect='auto')
        im0 = axes[0].imshow(Z_pred, cmap='RdYlGn', **kw)
        axes[0].set_title('KAN Prediction Surface')
        fig.colorbar(im0, ax=axes[0], label='Prediction value')
        im1 = axes[1].imshow(Z_err, cmap='hot_r', **kw)
        axes[1].set_title('Absolute Error |pred − true| (unnormalised)')
        fig.colorbar(im1, ax=axes[1], label='Error magnitude')
        for ax in axes: ax.set_xlabel('x₀'); ax.set_ylabel('x₁')
        plt.suptitle('2D Prediction Surface (Normalised Domain)', fontsize=13, fontweight='bold')
        plt.tight_layout()
        plt.savefig(self.results_dir / f'{self.prefix}plot_surface_2d.png', bbox_inches='tight')
        plt.show()

    def generate_all_plots(self):
        self.plot_loss_curves()
        self.plot_loss_log()
        self.plot_generalisation_gap()
        self.plot_grid_timeline()
        self.plot_spline_curves()
        self.symbolic_characterisation()
        self.plot_spline_overlay()
        self.plot_weight_bars()
        self.plot_layer1_edge_weights()
        self.plot_weight_heatmap()
        self.plot_architecture()
        self.print_phase_summary()
        self.plot_pred_vs_true()
        self.plot_pred_vs_true_train()
        self.plot_pred_vs_true_test()
        self.plot_predictions_by_feature()
        self.plot_surface_2d()
        self.plot_bland_altman()
