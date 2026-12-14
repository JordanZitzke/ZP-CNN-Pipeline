#!/usr/bin/env python3
"""
generate_unified_figures.py
----------------------------
Gera figuras unificadas: boxplots (10 runs) + ensemble (diamante).

Estilo: ABNT > Storytelling com Dados
  - Fonte serifada (Times New Roman)
  - Rótulos em português
  - Sem bordas superior e direita
  - Estatísticas fora da área de dados
  - Legenda posicionada sem sobreposição

Uso:
  python generate_unified_figures.py \
      --resumo_1ch resumo_1ch.csv \
      --resumo_2ch_hidro resumo_2ch_hidro.csv \
      --resumo_2ch_hbond resumo_2ch_hbond.csv \
      --resumo_3ch_plip resumo_3ch_plip.csv \
      --resumo_dense4 resumo_dense4.csv \
      --ensemble_1ch ensemble_1ch.csv \
      --ensemble_2ch_hidro ensemble_2ch_hidro.csv \
      --ensemble_2ch_hbond ensemble_2ch_hbond.csv \
      --ensemble_3ch_plip ensemble_3ch_plip.csv \
      --ensemble_dense4 ensemble_dense4_2nd.csv \
      --outdir figuras/
"""

import argparse
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


# ============================================================================
# ESTILO
# ============================================================================
def setup_style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman', 'DejaVu Serif'],
        'font.size': 11,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'axes.linewidth': 0.6,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'axes.grid': False,
    })

GRAY = '#9CA3AF'
ACCENT = '#1E3A5F'
LIGHT = '#E5E7EB'
ENSEMBLE_COLOR = '#D97706'

# Limites fixos para padronização entre todas as figuras
PCC_YLIM = (0.70, 0.82)
RMSE_YLIM = (1.30, 1.56)


def calc_ensemble_metrics(csv_path):
    df = pd.read_csv(csv_path)
    y_true = df['pKa_experimental'].values
    y_pred = df['pKa_ensemble_mean'].values
    pcc = stats.pearsonr(y_true, y_pred)[0]
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    return pcc, rmse


# ============================================================================
# INDIVIDUAL: boxplot + ensemble
# ============================================================================
def generate_unified_individual(pcc_runs, rmse_runs, ens_pcc, ens_rmse, model_name, outpath):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5.5))

    for ax, runs, ens_val, ylabel, title in [
        (ax1, pcc_runs, ens_pcc, 'PCC — Conjunto de teste', 'Correlação de Pearson (PCC)'),
        (ax2, rmse_runs, ens_rmse, 'RMSE — Conjunto de teste', 'Raiz do Erro Quadrático Médio (RMSE)'),
    ]:
        # Boxplot
        bp = ax.boxplot([runs], patch_artist=True, widths=0.3, positions=[1],
                         medianprops=dict(color='black', linewidth=1.3),
                         whiskerprops=dict(color=GRAY, linewidth=0.8),
                         capprops=dict(color=GRAY, linewidth=0.8),
                         flierprops=dict(marker='o', markerfacecolor='none',
                                         markeredgecolor=GRAY, markersize=5))
        bp['boxes'][0].set_facecolor(ACCENT)
        bp['boxes'][0].set_alpha(0.25)
        bp['boxes'][0].set_edgecolor(GRAY)

        # Pontos individuais
        x_jitter = np.ones(len(runs)) * 1 + np.random.normal(0, 0.03, len(runs))
        ax.scatter(x_jitter, runs, c=ACCENT, s=25, alpha=0.5,
                   edgecolors='white', linewidths=0.5, zorder=4, label='Runs individuais')

        # Ensemble marker
        ax.scatter([1], [ens_val], c=ENSEMBLE_COLOR, s=140, marker='D',
                   edgecolors='white', linewidths=1.5, zorder=6, label='Ensemble')

        # Eixos
        ax.set_xticklabels([model_name], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.yaxis.grid(True, alpha=0.15, linewidth=0.5)
        ax.set_axisbelow(True)

        # Limites fixos padronizados + ticks explícitos
        if 'PCC' in ylabel:
            ax.set_ylim(PCC_YLIM)
            ax.set_yticks(np.arange(PCC_YLIM[0], PCC_YLIM[1] + 0.01, 0.02))
        else:
            ax.set_ylim(RMSE_YLIM)
            ax.set_yticks(np.arange(RMSE_YLIM[0], RMSE_YLIM[1] + 0.01, 0.05))
        # Formato com 3 casas decimais
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
        # Legenda no canto inferior esquerdo (longe dos dados)
        ax.legend(fontsize=8, frameon=False, loc='lower left')

        # Stats como texto abaixo do eixo x, fora da área do gráfico
        mean_val = runs.mean()
        std_val = runs.std(ddof=1)
        stats_text = f'Média: {mean_val:.4f}   DP: {std_val:.4f}   Ensemble: {ens_val:.4f}'
        ax.text(0.5, -0.15, stats_text, transform=ax.transAxes, fontsize=9,
                ha='center', va='top', color='#374151')

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


# ============================================================================
# COMBINADO: todos os modelos
# ============================================================================
def generate_unified_all(all_models, outpath):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    names = list(all_models.keys())
    pcc_data = [all_models[n]['pcc_runs'] for n in names]
    rmse_data = [all_models[n]['rmse_runs'] for n in names]
    ens_pcc = [all_models[n]['ens_pcc'] for n in names]
    ens_rmse = [all_models[n]['ens_rmse'] for n in names]

    for ax, data_list, ens_vals, ylabel, title in [
        (ax1, pcc_data, ens_pcc, 'PCC — Conjunto de teste', 'Correlação de Pearson (PCC)'),
        (ax2, rmse_data, ens_rmse, 'RMSE — Conjunto de teste', 'Raiz do Erro Quadrático Médio (RMSE)'),
    ]:
        bp = ax.boxplot(data_list, labels=names, patch_artist=True, widths=0.4,
                         medianprops=dict(color='black', linewidth=1.3),
                         whiskerprops=dict(color=GRAY, linewidth=0.8),
                         capprops=dict(color=GRAY, linewidth=0.8),
                         flierprops=dict(marker='o', markerfacecolor='none',
                                         markeredgecolor=GRAY, markersize=4))

        for i, patch in enumerate(bp['boxes']):
            if i == len(names) - 1:
                patch.set_facecolor(ACCENT)
                patch.set_alpha(0.3)
            else:
                patch.set_facecolor(LIGHT)
                patch.set_alpha(0.7)
            patch.set_edgecolor(GRAY)
            patch.set_linewidth(0.8)

        for i, data in enumerate(data_list):
            x = np.ones(len(data)) * (i + 1) + np.random.normal(0, 0.04, len(data))
            color = ACCENT if i == len(names) - 1 else GRAY
            ax.scatter(x, data, c=color, s=12, alpha=0.4, edgecolors='none', zorder=4)

        ax.scatter(range(1, len(names) + 1), ens_vals, c=ENSEMBLE_COLOR, s=90,
                   marker='D', edgecolors='white', linewidths=1.0, zorder=6,
                   label='Ensemble')

        # Limites fixos padronizados + ticks explícitos
        if 'PCC' in ylabel:
            ax.set_ylim(PCC_YLIM)
            ax.set_yticks(np.arange(PCC_YLIM[0], PCC_YLIM[1] + 0.01, 0.02))
        else:
            ax.set_ylim(RMSE_YLIM)
            ax.set_yticks(np.arange(RMSE_YLIM[0], RMSE_YLIM[1] + 0.01, 0.05))
        # Formato com 3 casas decimais
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_title(title, fontsize=11, fontweight='bold')
        ax.tick_params(axis='x', labelsize=7.5, rotation=0)

        # Legenda fora da área de dados
        ax.legend(fontsize=9, frameon=False, loc='upper left' if 'RMSE' in title else 'lower left')

        ax.yaxis.grid(True, alpha=0.15, linewidth=0.5)
        ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


# ============================================================================
# GRID 2×3: cada modelo individual
# ============================================================================
def generate_unified_grid(all_models, outpath):
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    for i, (name, data) in enumerate(all_models.items()):
        ax = axes[i]

        bp = ax.boxplot([data['pcc_runs']], patch_artist=True, widths=0.3, positions=[1],
                         medianprops=dict(color='black', linewidth=1.3),
                         whiskerprops=dict(color=GRAY, linewidth=0.8),
                         capprops=dict(color=GRAY, linewidth=0.8),
                         flierprops=dict(marker='o', markerfacecolor='none',
                                         markeredgecolor=GRAY, markersize=4))
        bp['boxes'][0].set_facecolor(ACCENT)
        bp['boxes'][0].set_alpha(0.25)
        bp['boxes'][0].set_edgecolor(GRAY)

        x_jitter = np.ones(len(data['pcc_runs'])) + np.random.normal(0, 0.03, len(data['pcc_runs']))
        ax.scatter(x_jitter, data['pcc_runs'], c=ACCENT, s=18, alpha=0.5,
                   edgecolors='white', linewidths=0.3, zorder=4)

        ax.scatter([1], [data['ens_pcc']], c=ENSEMBLE_COLOR, s=100, marker='D',
                   edgecolors='white', linewidths=1.2, zorder=6)

        # Limites fixos padronizados + ticks explícitos
        ax.set_ylim(PCC_YLIM)
        ax.set_yticks(np.arange(PCC_YLIM[0], PCC_YLIM[1] + 0.01, 0.02))
        # Formato com 3 casas decimais
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter('%.2f'))

        mean_val = data['pcc_runs'].mean()
        std_val = data['pcc_runs'].std(ddof=1)

        ax.set_xticklabels([name], fontsize=8)
        ax.set_ylabel('PCC', fontsize=9)
        ax.yaxis.grid(True, alpha=0.15, linewidth=0.5)
        ax.set_axisbelow(True)

        # Stats abaixo do nome do modelo
        stats_text = f'Média: {mean_val:.4f}  DP: {std_val:.4f}  Ens: {data["ens_pcc"]:.4f}'
        ax.text(0.5, -0.18, stats_text, transform=ax.transAxes, fontsize=7.5,
                ha='center', va='top', color='#374151')

    # Legenda compartilhada
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor=ACCENT, markersize=6, label='Runs individuais'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor=ENSEMBLE_COLOR, markersize=8, label='Ensemble'),
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, fontsize=10,
               frameon=False, bbox_to_anchor=(0.5, 1.02))

    # Painéis sobrando (sem o Modelo Físico-Químico, a grade 2×3 tem 5 modelos)
    for ax in axes[len(all_models):]:
        ax.axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Figuras unificadas boxplot + ensemble")

    parser.add_argument("--resumo_1ch", required=True)
    parser.add_argument("--resumo_2ch_hidro", required=True)
    parser.add_argument("--resumo_2ch_hbond", required=True)
    parser.add_argument("--resumo_3ch_plip", required=True)
    parser.add_argument("--resumo_3ch_physchem", required=False, default=None,
                        help="Opcional: Modelo Físico-Químico (excluído da análise, Seção 4.3.3)")
    parser.add_argument("--resumo_dense4", required=True)

    parser.add_argument("--ensemble_1ch", required=True)
    parser.add_argument("--ensemble_2ch_hidro", required=True)
    parser.add_argument("--ensemble_2ch_hbond", required=True)
    parser.add_argument("--ensemble_3ch_plip", required=True)
    parser.add_argument("--ensemble_3ch_physchem", required=False, default=None,
                        help="Opcional: Modelo Físico-Químico (excluído da análise, Seção 4.3.3)")
    parser.add_argument("--ensemble_dense4", required=True)

    parser.add_argument("--outdir", default="figuras/")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    setup_style()

    print("=" * 60)
    print("  FIGURAS UNIFICADAS — BOXPLOT + ENSEMBLE")
    print("=" * 60)

    configs = [
        ('Modelo Baseline',    'unified_1ch',          args.resumo_1ch,          args.ensemble_1ch),
        ('Modelo Hidrofóbico', 'unified_2ch_hidro',    args.resumo_2ch_hidro,    args.ensemble_2ch_hidro),
        ('Modelo Hbond',      'unified_2ch_hbond',    args.resumo_2ch_hbond,    args.ensemble_2ch_hbond),
        ('Modelo Merge',        'unified_3ch_plip',     args.resumo_3ch_plip,     args.ensemble_3ch_plip),
        ('Modelo Físico-Químico',    'unified_3ch_physchem', args.resumo_3ch_physchem, args.ensemble_3ch_physchem),
        ('Modelo MergeDense',            'unified_dense4',       args.resumo_dense4,       args.ensemble_dense4),
    ]

    # Sem os CSVs do Físico-Químico, as figuras saem com as 5 configurações analisadas
    configs = [c for c in configs if c[2] and c[3]]

    all_models = {}

    # 1. Individual
    print("\n  Figuras individuais:")
    for display_name, file_name, resumo_path, ensemble_path in configs:
        df = pd.read_csv(resumo_path)
        pcc_runs = df['pcc_test'].astype(float).values
        rmse_runs = df['rmse_test'].astype(float).values
        ens_pcc, ens_rmse = calc_ensemble_metrics(ensemble_path)

        all_models[display_name] = {
            'pcc_runs': pcc_runs,
            'rmse_runs': rmse_runs,
            'ens_pcc': ens_pcc,
            'ens_rmse': ens_rmse,
        }

        outpath = os.path.join(args.outdir, f'{file_name}.png')
        generate_unified_individual(pcc_runs, rmse_runs, ens_pcc, ens_rmse, display_name, outpath)
        print(f"    ✓ {file_name}.png — Média={pcc_runs.mean():.4f}, Ensemble={ens_pcc:.4f}")

    # 2. Combinado
    print("\n  Figura combinada:")
    outpath = os.path.join(args.outdir, 'unified_all.png')
    generate_unified_all(all_models, outpath)
    print(f"    ✓ unified_all.png")

    # 3. Grid 2×3
    print("\n  Grid 2×3:")
    outpath = os.path.join(args.outdir, 'unified_grid.png')
    generate_unified_grid(all_models, outpath)
    print(f"    ✓ unified_grid.png")

    print(f"\n{'=' * 60}")
    print(f"  CONCLUÍDO — arquivos em '{args.outdir}'")
    print(f"{'=' * 60}")
