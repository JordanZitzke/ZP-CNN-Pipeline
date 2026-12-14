#!/usr/bin/env python3
"""
casf_scoring_power.py
---------------------
Avaliação formal do Scoring Power seguindo o protocolo CASF-2016.
Reimplementação em Python 3 do scoring_power.py oficial do CASF.

Recebe:
  1. CoreSet.dat (do pacote CASF-2016)
  2. Arquivo de scores no formato CASF (#code  score)
     OU um ensemble_predictions.csv do nosso pipeline

Calcula (identicamente ao script oficial):
  - Regressão linear: logKa = a × Score + b
  - Correlação de Pearson (R)
  - Desvio padrão do ajuste (SD) = sqrt(MSE × N / (N-1))
  - Número de amostras favoráveis (N)

Adicionalmente calcula:
  - RMSE direto (não via regressão)
  - Comparação com resultados publicados no CASF-2016

Uso:
  # A partir do ensemble_predictions.csv:
  python casf_scoring_power.py \
      -c CoreSet.dat \
      -e ensemble_predictions.csv \
      -o ZP-CNN_Ensemble

  # A partir de arquivo formato CASF:
  python casf_scoring_power.py \
      -c CoreSet.dat \
      -s scores_casf_format.dat \
      -o ZP-CNN_Ensemble
"""

import argparse
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
import sys
import os


# ============================================================================
# RESULTADOS PUBLICADOS DO CASF-2016 (Su et al., 2019, JCIM)
# Para comparação direta
# ============================================================================
CASF_PUBLISHED = {
    'X-Score::HM':        {'R': 0.644, 'SD': 1.83},
    'ChemScore@GOLD':     {'R': 0.592, 'SD': 1.93},
    'ASP@GOLD':           {'R': 0.556, 'SD': 1.98},
    'GlideScore-SP':      {'R': 0.613, 'SD': 1.89},
    'AutoDock Vina':       {'R': 0.604, 'SD': 1.91},
    'RF-Score v3':        {'R': 0.719, 'SD': 1.67},
    'OnionNet (artigo)':  {'R': 0.816, 'SD': 1.39},
    'Pafnucy':            {'R': 0.700, 'SD': 1.71},
}


def convert_ensemble_to_casf(ensemble_csv, output_path):
    """
    Converte ensemble_predictions.csv para formato CASF (#code  score).
    """
    df = pd.read_csv(ensemble_csv)

    # Identifica colunas
    id_col = 'complex_id' if 'complex_id' in df.columns else df.columns[0]
    score_col = 'pKa_ensemble_mean' if 'pKa_ensemble_mean' in df.columns else df.columns[2]

    with open(output_path, 'w') as f:
        f.write("#code  score\n")
        for _, row in df.iterrows():
            f.write(f"{row[id_col]}  {row[score_col]:.4f}\n")

    print(f"  Convertido: {ensemble_csv} → {output_path}")
    print(f"  Complexos: {len(df)}, Coluna de score: {score_col}")
    return output_path


def load_coreset(coreset_path):
    """
    Carrega CoreSet.dat do CASF-2016.
    """
    rows = []
    with open(coreset_path) as f:
        for line in f:
            if line.startswith('#code'):
                continue
            if line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) >= 4:
                rows.append({'#code': parts[0], 'logKa': float(parts[3])})
    return pd.DataFrame(rows)


def load_scores(score_path):
    """
    Carrega arquivo de scores no formato CASF.
    """
    return pd.read_csv(score_path, sep=r'[,\t ]+', engine='python')


def evaluate_scoring_power(coreset_df, scores_df, output_prefix):
    """
    Calcula métricas de scoring power seguindo o protocolo CASF-2016.
    """
    # Merge
    merged = pd.merge(coreset_df, scores_df, on='#code')

    # Filtra scores positivos (protocolo CASF para prefer='positive')
    favorable = merged[merged['score'] > 0].copy()
    excluded = len(merged) - len(favorable)

    # Regressão linear: logKa = a × score + b
    regr = LinearRegression()
    regr.fit(favorable[['score']], favorable[['logKa']])
    predicted = regr.predict(favorable[['score']])

    # Métricas CASF oficiais
    N = len(favorable)
    R = stats.pearsonr(favorable['logKa'].values, favorable['score'].values)[0]
    mse = mean_squared_error(favorable[['logKa']], predicted)
    SD = np.sqrt(mse * N / (N - 1))

    # Métricas adicionais
    rmse_direct = np.sqrt(np.mean((favorable['logKa'].values - favorable['score'].values) ** 2))
    mae = np.mean(np.abs(favorable['logKa'].values - favorable['score'].values))

    # Coeficientes da regressão
    a = float(regr.coef_[0][0])
    b = float(regr.intercept_[0])

    # Salva scores processados (formato CASF)
    favorable.to_csv(f'{output_prefix}_processed_score',
                     columns=['#code', 'logKa', 'score'], sep='\t', index=False)

    return {
        'N': N,
        'R': R,
        'SD': SD,
        'RMSE': rmse_direct,
        'MAE': mae,
        'a': a,
        'b': b,
        'excluded': excluded,
        'merged': merged,
        'favorable': favorable,
    }


def print_results(results, output_prefix):
    """
    Imprime resultados no formato do CASF oficial + comparação.
    """
    print(f"\n{'='*65}")
    print(f"  CASF-2016 SCORING POWER — {output_prefix}")
    print(f"{'='*65}")

    print(f"\n  Equação de regressão: logKa = {results['a']:.2f} × Score + {results['b']:.2f}")
    print(f"  Amostras favoráveis (N) = {results['N']}")
    if results['excluded'] > 0:
        print(f"  Amostras excluídas (score ≤ 0) = {results['excluded']}")
    print(f"\n  Métricas oficiais CASF:")
    print(f"    Correlação de Pearson (R) = {results['R']:.3f}")
    print(f"    Desvio padrão do ajuste (SD) = {results['SD']:.2f}")
    print(f"\n  Métricas adicionais:")
    print(f"    RMSE direto = {results['RMSE']:.4f}")
    print(f"    MAE = {results['MAE']:.4f}")

    # Comparação com publicados
    print(f"\n{'='*65}")
    print(f"  COMPARAÇÃO COM RESULTADOS PUBLICADOS (CASF-2016)")
    print(f"{'='*65}")
    print(f"\n  {'Método':<25} {'R':>8} {'SD':>8}")
    print(f"  {'-'*25} {'-'*8} {'-'*8}")

    # Adiciona nosso resultado na lista
    all_results = dict(CASF_PUBLISHED)
    all_results[output_prefix] = {'R': results['R'], 'SD': results['SD']}

    # Ordena por R (decrescente)
    sorted_methods = sorted(all_results.items(), key=lambda x: -x[1]['R'])

    for method, metrics in sorted_methods:
        marker = " ◄" if method == output_prefix else ""
        print(f"  {method:<25} {metrics['R']:>8.3f} {metrics['SD']:>8.2f}{marker}")

    # Ranking
    rank = [m[0] for m in sorted_methods].index(output_prefix) + 1
    total = len(sorted_methods)
    print(f"\n  Ranking: {rank}º de {total} métodos")
    print(f"{'='*65}")


def generate_scatter_plot(results, output_prefix):
    """
    Gera scatter plot no formato CASF (experimental vs predito).
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fav = results['favorable']

        fig, ax = plt.subplots(figsize=(7, 7))
        ax.scatter(fav['score'], fav['logKa'], c='#2563EB', s=20, alpha=0.6,
                   edgecolors='white', linewidths=0.3)

        # Linha de regressão
        x_range = np.linspace(fav['score'].min(), fav['score'].max(), 100)
        y_pred = results['a'] * x_range + results['b']
        ax.plot(x_range, y_pred, 'r-', linewidth=1.5, alpha=0.8,
                label=f'logKa = {results["a"]:.2f}×Score + {results["b"]:.2f}')

        # Linha y=x (predição perfeita)
        lims = [min(fav['score'].min(), fav['logKa'].min()) - 0.5,
                max(fav['score'].max(), fav['logKa'].max()) + 0.5]
        ax.plot(lims, lims, 'k--', linewidth=0.8, alpha=0.3, label='y = x')

        ax.set_xlabel('Score predito (pKa)', fontsize=12)
        ax.set_ylabel('logKa experimental', fontsize=12)
        ax.set_title(f'CASF-2016 Scoring Power — {output_prefix}\n'
                     f'N={results["N"]}  R={results["R"]:.3f}  SD={results["SD"]:.2f}',
                     fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_aspect('equal')
        ax.grid(alpha=0.2)

        plt.tight_layout()
        fig.savefig(f'{output_prefix}_scoring_power.png', dpi=300, bbox_inches='tight')
        fig.savefig(f'{output_prefix}_scoring_power.pdf', bbox_inches='tight')
        plt.close()
        print(f"\n  Scatter plot: {output_prefix}_scoring_power.png")
    except Exception as e:
        print(f"\n  Scatter plot não gerado: {e}")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CASF-2016 Scoring Power Evaluation (Python 3)")
    parser.add_argument("-c", "--coreset", required=True,
                        help="CoreSet.dat do pacote CASF-2016")
    parser.add_argument("-s", "--score", default=None,
                        help="Arquivo de scores no formato CASF (#code  score)")
    parser.add_argument("-e", "--ensemble", default=None,
                        help="ensemble_predictions.csv do nosso pipeline")
    parser.add_argument("-o", "--output", default="ZP-CNN",
                        help="Prefixo de saída")
    args = parser.parse_args()

    if not args.score and not args.ensemble:
        print("ERRO: forneça -s (formato CASF) ou -e (ensemble CSV)")
        sys.exit(1)

    print("=" * 65)
    print("  CASF-2016 SCORING POWER EVALUATION")
    print("=" * 65)

    # Carrega CoreSet.dat
    print(f"\n  CoreSet: {args.coreset}")
    coreset = load_coreset(args.coreset)
    print(f"  Complexos no CoreSet: {len(coreset)}")

    # Carrega ou converte scores
    if args.ensemble:
        score_path = f"{args.output}_scores.dat"
        convert_ensemble_to_casf(args.ensemble, score_path)
    else:
        score_path = args.score

    scores = load_scores(score_path)
    print(f"  Scores carregados: {len(scores)}")

    # Avalia
    results = evaluate_scoring_power(coreset, scores, args.output)
    print_results(results, args.output)
    generate_scatter_plot(results, args.output)

    print(f"\n  Arquivos gerados:")
    print(f"    {args.output}_processed_score (formato CASF)")
    print(f"    {args.output}_scoring_power.png")
    print(f"    {args.output}_scoring_power.pdf")
