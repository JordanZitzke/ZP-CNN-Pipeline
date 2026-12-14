#!/usr/bin/env python3
"""
generate_dissertation_figures.py
---------------------------------
Gera todas as figuras da seção de resultados da dissertação.

Figuras geradas:
  1. scatter_*.png         — Scatter plot individual de cada ensemble (6 figuras)
  2. scatter_grid_all.png  — Grid 2×3 com todos os scatters
  3. fig_boxplot_plip.png  — Boxplot dos modelos PLIP (seção 5.2)
  4. fig_dissertation_bars.png — Barras individual vs ensemble (seção 5.5)
  5. fig_boxplot_all_final.png — Boxplot de todos + linha ensemble (seção 5.5)

Estilo: Storytelling com Dados + ABNT
  - Sem bordas superior e direita
  - Cor de destaque apenas no elemento principal
  - Rótulos em português
  - Fonte serifada

Uso:
  Coloque na mesma pasta:
    - Os 5 CSVs de ensemble (ensemble_1ch.csv, etc.), gerados por predict_ensemble.py
    - Os 5 CSVs de resumo (resumo.csv de cada pasta de resultados dos scripts run_*.sh)
  Os CSVs do Modelo Físico-Químico são opcionais (--*_3ch_physchem).

  python generate_dispersion_figures.py \
      --ensemble_1ch ensemble_1ch.csv \
      --ensemble_2ch_hidro ensemble_2ch_hidro.csv \
      --ensemble_2ch_hbond ensemble_2ch_hbond.csv \
      --ensemble_3ch_plip ensemble_3ch_plip.csv \
      --ensemble_dense4 ensemble_dense4_2nd.csv \
      --resumo_1ch resumo_1ch.csv \
      --resumo_2ch_hidro resumo_2ch_hidro.csv \
      --resumo_2ch_hbond resumo_2ch_hbond.csv \
      --resumo_3ch_plip resumo_3ch_plip.csv \
      --resumo_dense4 resumo_dense4_2nd.csv \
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
# ESTILO GLOBAL: Storytelling com Dados + ABNT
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
BLUE = '#5B9BD5'
RED = '#E74C3C'


# ============================================================================
# SCATTER PLOTS — Individuais + Grid
# ============================================================================
def generate_scatter(y_true, y_pred, title_suffix, pcc, rmse, outpath):
    """Scatter plot individual no estilo da dissertação."""
    fig, ax = plt.subplots(figsize=(6, 6))

    ax.scatter(y_true, y_pred, c=BLUE, s=25, alpha=0.6,
               edgecolors='white', linewidths=0.3, label='Complexos', zorder=3)

    lims = [1, 13]
    ax.plot(lims, lims, '--', color=RED, linewidth=1.2, alpha=0.8, label='Predição Perfeita')

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')
    ax.set_xlabel('Afinidade Real (pKa)', fontsize=12)
    ax.set_ylabel('Afinidade Predita (pKa)', fontsize=12)
    ax.set_title('Conjunto de Teste CASF v2016', fontsize=13, fontweight='bold')

    textstr = f'PCC = {pcc:.3f}\nRMSE = {rmse:.3f}'
    props = dict(boxstyle='round,pad=0.4', facecolor='#E8F4FD', edgecolor=BLUE, alpha=0.9)
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props)

    ax.legend(fontsize=9, loc='lower right', frameon=False)
    ax.yaxis.grid(True, alpha=0.15, linewidth=0.5)
    ax.xaxis.grid(True, alpha=0.15, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


def generate_scatter_grid(all_data, outpath):
    """Grid 2×3 com todos os scatter plots."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for ax in axes[len(all_data):]:  # sem o Físico-Químico, sobra um painel
        ax.axis('off')

    for i, (name, y_true, y_pred, pcc, rmse) in enumerate(all_data):
        ax = axes[i]
        ax.scatter(y_true, y_pred, c=BLUE, s=15, alpha=0.5,
                   edgecolors='white', linewidths=0.2, zorder=3)

        lims = [1, 13]
        ax.plot(lims, lims, '--', color=RED, linewidth=1, alpha=0.7)

        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')
        ax.set_xlabel('Afinidade Real (pKa)', fontsize=9)
        ax.set_ylabel('Afinidade Predita (pKa)', fontsize=9)
        ax.set_title(name, fontsize=10, fontweight='bold')

        textstr = f'PCC = {pcc:.3f}\nRMSE = {rmse:.3f}'
        props = dict(boxstyle='round,pad=0.3', facecolor='#E8F4FD', edgecolor=BLUE, alpha=0.9)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=9,
                verticalalignment='top', bbox=props)

        ax.yaxis.grid(True, alpha=0.15, linewidth=0.5)
        ax.xaxis.grid(True, alpha=0.15, linewidth=0.5)
        ax.set_axisbelow(True)

    fig.suptitle('Conjunto de Teste CASF v2016 — Todos os Ensembles',
                 fontsize=13, fontweight='bold', y=1.01)
    plt.tight_layout()
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


# ============================================================================
# BOXPLOTS
# ============================================================================
def style_boxplot(ax, data_list, labels, highlight_idx=None):
    """Boxplot estilo Storytelling com Dados."""
    # Linha corrigida (tick_labels -> labels)
    bp = ax.boxplot(data_list, labels=labels, patch_artist=True, widths=0.45,
                     medianprops=dict(color='black', linewidth=1.3),
                     whiskerprops=dict(color=GRAY, linewidth=0.8),
                     capprops=dict(color=GRAY, linewidth=0.8),
                     flierprops=dict(marker='o', markerfacecolor='none',
                                     markeredgecolor=GRAY, markersize=5))
    for i, patch in enumerate(bp['boxes']):
        if highlight_idx is not None and i == highlight_idx:
            patch.set_facecolor(ACCENT)
            patch.set_alpha(0.4)
        else:
            patch.set_facecolor(LIGHT)
            patch.set_alpha(0.7)
        patch.set_edgecolor(GRAY)
        patch.set_linewidth(0.8)

    for i, data in enumerate(data_list):
        x = np.ones(len(data)) * (i + 1) + np.random.normal(0, 0.05, len(data))
        color = ACCENT if (highlight_idx is not None and i == highlight_idx) else GRAY
        ax.scatter(x, data, c=color, s=15, alpha=0.5, edgecolors='none', zorder=4)

    ax.yaxis.grid(True, alpha=0.2, linewidth=0.5, linestyle='-')
    ax.set_axisbelow(True)
    return bp


def generate_boxplot_plip(pcc_data, outpath):
    """Boxplot da seção 5.2 — modelos PLIP."""
    fig, ax = plt.subplots(figsize=(8, 5))

    labels = ['1ch\n(baseline)', '2ch\n(hidrofóbico)', '2ch\n(H-bond)', '3ch\n(PLIP)']
    style_boxplot(ax, pcc_data, labels, highlight_idx=3)

    sigmas = [d.std(ddof=1) for d in pcc_data]
    for i, s in enumerate(sigmas):
        ax.text(i + 1, pcc_data[i].min() - 0.008, f'σ = {s:.3f}',
                ha='center', fontsize=8, color=GRAY, style='italic')

    ax.set_ylabel('PCC — Conjunto de teste', fontsize=11)
    ax.set_xlabel('Configuração do modelo', fontsize=11)

    plt.tight_layout()
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


def generate_bars_ensemble(ind_means, ens_vals, pcc_data, model_names, outpath):
    """Barras individual vs ensemble — seção 5.5."""
    fig, ax = plt.subplots(figsize=(10, 5))

    x = np.arange(len(model_names))
    w = 0.32

    ax.bar(x - w/2, ind_means, w, color=LIGHT, edgecolor=GRAY,
           linewidth=0.8, label='Média individual (10 runs)')
    ax.bar(x + w/2, ens_vals, w, color=ACCENT, edgecolor=ACCENT,
           alpha=0.7, linewidth=0.8, label='Ensemble')

    for i in range(len(model_names)):
        se = pcc_data[i].std(ddof=1) / np.sqrt(10)
        ax.errorbar(i - w/2, ind_means[i], yerr=1.96*se,
                    fmt='none', color='black', capsize=3, linewidth=0.8)

    for i, v in enumerate(ens_vals):
        ax.text(i + w/2, v + 0.002, f'{v:.3f}', ha='center', fontsize=8,
                fontweight='bold', color=ACCENT)

    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=10)
    ax.set_ylabel('PCC — Conjunto de teste', fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc='lower right')
    ax.yaxis.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


def generate_boxplot_all(pcc_data, model_labels, ensemble_best, outpath):
    """Boxplot de todos os modelos + linha do ensemble — seção 5.5."""
    fig, ax = plt.subplots(figsize=(12, 5.5))

    style_boxplot(ax, pcc_data, model_labels, highlight_idx=len(pcc_data)-1)

    ax.axhline(ensemble_best, color=ACCENT, linewidth=2, linestyle='-', alpha=0.8,
               label=f'Ensemble dense4 (PCC = {ensemble_best:.3f})')

    # Annotation arrow
    last_idx = len(pcc_data)
    mean_last = pcc_data[-1].mean()
    ax.annotate('', xy=(last_idx + 0.6, ensemble_best),
                xytext=(last_idx + 0.6, mean_last),
                arrowprops=dict(arrowstyle='<->', color=ACCENT, lw=1.2))
    ax.text(last_idx + 0.75, (ensemble_best + mean_last) / 2,
            f'Δ = +{ensemble_best - mean_last:.3f}',
            fontsize=8, color=ACCENT, va='center')

    ax.set_ylabel('PCC — Conjunto de teste', fontsize=11)
    ax.set_xlabel('Configuração do modelo', fontsize=11)
    ax.legend(fontsize=9, frameon=False, loc='lower left')
    ax.yaxis.grid(True, alpha=0.2, linewidth=0.5)
    ax.set_axisbelow(True)

    plt.tight_layout()
    fig.savefig(outpath)
    fig.savefig(outpath.replace('.png', '.pdf'))
    plt.close()


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gera figuras da seção de resultados da dissertação")

    # Ensemble CSVs
    parser.add_argument("--ensemble_1ch", required=True)
    parser.add_argument("--ensemble_2ch_hidro", required=True)
    parser.add_argument("--ensemble_2ch_hbond", required=True)
    parser.add_argument("--ensemble_3ch_plip", required=True)
    parser.add_argument("--ensemble_3ch_physchem", required=False, default=None,
                        help="Opcional: Modelo Físico-Químico (excluído da análise, Seção 4.3.3)")
    parser.add_argument("--ensemble_dense4", required=True)

    # Resumo CSVs
    parser.add_argument("--resumo_1ch", required=True)
    parser.add_argument("--resumo_2ch_hidro", required=True)
    parser.add_argument("--resumo_2ch_hbond", required=True)
    parser.add_argument("--resumo_3ch_plip", required=True)
    parser.add_argument("--resumo_3ch_physchem", required=False, default=None,
                        help="Opcional: Modelo Físico-Químico (excluído da análise, Seção 4.3.3)")
    parser.add_argument("--resumo_dense4", required=True)

    parser.add_argument("--outdir", default="figuras/")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    setup_style()

    print("=" * 60)
    print("  GERAÇÃO DE FIGURAS — SEÇÃO DE RESULTADOS")
    print("=" * 60)

    # Load ensemble data
    ensemble_files = {
        '1ch (baseline)': args.ensemble_1ch,
        '2ch (hidrofóbico)': args.ensemble_2ch_hidro,
        '2ch (H-bond)': args.ensemble_2ch_hbond,
        '3ch (PLIP)': args.ensemble_3ch_plip,
        '3ch (PhysChem)': args.ensemble_3ch_physchem,
        'dense4': args.ensemble_dense4,
    }

    scatter_names = {
        '1ch (baseline)': 'scatter_1ch',
        '2ch (hidrofóbico)': 'scatter_2ch_hidro',
        '2ch (H-bond)': 'scatter_2ch_hbond',
        '3ch (PLIP)': 'scatter_3ch_plip',
        '3ch (PhysChem)': 'scatter_3ch_physchem',
        'dense4': 'scatter_dense4',
    }

    # Load resumo data
    resumo_files = {
        '1ch': args.resumo_1ch,
        '2ch Hidro': args.resumo_2ch_hidro,
        '2ch H-bond': args.resumo_2ch_hbond,
        '3ch PLIP': args.resumo_3ch_plip,
        '3ch PhysChem': args.resumo_3ch_physchem,
        'dense4': args.resumo_dense4,
    }

    # Sem os CSVs do Físico-Químico, as figuras saem com as 5 configurações analisadas
    ensemble_files = {k: v for k, v in ensemble_files.items() if v}
    resumo_files = {k: v for k, v in resumo_files.items() if v}

    pcc_runs = {}
    for name, path in resumo_files.items():
        df = pd.read_csv(path)
        pcc_runs[name] = df['pcc_test'].astype(float).values

    # ---- 1. Scatter plots individuais ----
    print("\n  Scatter plots individuais:")
    all_scatter_data = []

    for model_name, csv_path in ensemble_files.items():
        df = pd.read_csv(csv_path)
        y_true = df['pKa_experimental'].values
        y_pred = df['pKa_ensemble_mean'].values
        pcc = stats.pearsonr(y_true, y_pred)[0]
        rmse = np.sqrt(np.mean((y_true - y_pred)**2))

        fname = scatter_names[model_name]
        outpath = os.path.join(args.outdir, f'{fname}.png')
        generate_scatter(y_true, y_pred, model_name, pcc, rmse, outpath)
        print(f"    ✓ {fname}.png — PCC={pcc:.3f}, RMSE={rmse:.3f}, N={len(y_true)}")

        all_scatter_data.append((model_name, y_true, y_pred, pcc, rmse))

    # ---- 2. Grid 2×3 ----
    print("\n  Grid 2×3:")
    outpath = os.path.join(args.outdir, 'scatter_grid_all.png')
    generate_scatter_grid(all_scatter_data, outpath)
    print(f"    ✓ scatter_grid_all.png")

    # ---- 3. Boxplot PLIP (seção 5.2) ----
    print("\n  Boxplots:")
    plip_data = [pcc_runs['1ch'], pcc_runs['2ch Hidro'],
                 pcc_runs['2ch H-bond'], pcc_runs['3ch PLIP']]
    outpath = os.path.join(args.outdir, 'fig_boxplot_plip.png')
    generate_boxplot_plip(plip_data, outpath)
    print(f"    ✓ fig_boxplot_plip.png")

    # ---- 4. Barras individual vs ensemble (seção 5.5) ----
    bar_names = ['1ch', '2ch\nHidro', '2ch\nH-bond', '3ch\nPLIP', '3ch\nPhysChem', 'dense4']
    bar_keys = ['1ch', '2ch Hidro', '2ch H-bond', '3ch PLIP', '3ch PhysChem', 'dense4']
    keep = [i for i, k in enumerate(bar_keys) if k in pcc_runs]
    bar_names = [bar_names[i] for i in keep]
    bar_keys = [bar_keys[i] for i in keep]
    ind_means = [pcc_runs[k].mean() for k in bar_keys]
    ens_vals = [d[3] for d in all_scatter_data]  # PCC from scatter data (mesma ordem)
    bar_pcc_data = [pcc_runs[k] for k in bar_keys]

    outpath = os.path.join(args.outdir, 'fig_dissertation_bars.png')
    generate_bars_ensemble(ind_means, ens_vals, bar_pcc_data, bar_names, outpath)
    print(f"    ✓ fig_dissertation_bars.png")

    # ---- 5. Boxplot todos + ensemble line (seção 5.5) ----
    all_labels = ['1ch\n(baseline)', '2ch\n(hidrofóbico)', '2ch\n(H-bond)',
                  '3ch\n(PLIP)', '3ch\n(PhysChem)', 'dense4']
    all_labels = [all_labels[i] for i in keep]
    all_pcc_data = [pcc_runs[k] for k in bar_keys]
    ensemble_best = all_scatter_data[-1][3]  # dense4 (MergeDense) ensemble PCC

    outpath = os.path.join(args.outdir, 'fig_boxplot_all_final.png')
    generate_boxplot_all(all_pcc_data, all_labels, ensemble_best, outpath)
    print(f"    ✓ fig_boxplot_all_final.png")

    # ---- Summary ----
    print(f"\n{'=' * 60}")
    print(f"  CONCLUÍDO — {len(os.listdir(args.outdir))} arquivos em '{args.outdir}'")
    print(f"{'=' * 60}")
    print(f"\n  Copie a pasta para o projeto LaTeX:")
    print(f"    cp -r {args.outdir}* ~/projeto/imagens/")
