#!/usr/bin/env python
"""
predict_ensemble.py
-------------------
Ensemble de N modelos treinados independentemente.

Carrega todos os modelos de um diretório de resultados (subpastas 1/, 2/, ..., 10/),
prediz no conjunto de teste com cada um, e calcula a média das predições.

Uso:
  CUDA_VISIBLE_DEVICES=-1 python predict_ensemble.py \
      -results_dir resultados_3ch_dense4/ \
      -fn_test test_3ch.csv \
      -n_channels 3 \
      -model_prefix model_3ch_dense4 \
      -scaler_prefix scaler_3ch_dense4

Saída:
  - Métricas individuais de cada modelo
  - Métricas do ensemble
  - CSV com predições individuais e ensemble
  - Scatter plot predito vs experimental
"""

import os
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import joblib
from scipy import stats
from sklearn import preprocessing

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf


# ============================================================================
# MÉTRICAS
# ============================================================================

def PCC_RMSE(y_true, y_pred):
    """Loss customizada — necessária para carregar o modelo."""
    alpha = 0.8
    fsp = y_pred - tf.keras.backend.mean(y_pred)
    fst = y_true - tf.keras.backend.mean(y_true)
    devP = tf.keras.backend.std(y_pred)
    devT = tf.keras.backend.std(y_true)
    r = tf.keras.backend.sqrt(tf.keras.backend.mean(tf.keras.backend.square(y_pred - y_true), axis=-1))
    _is_nan = getattr(tf.math, 'is_nan', getattr(tf, 'is_nan', None))
    _is_inf = getattr(tf.math, 'is_inf', getattr(tf, 'is_inf', None))
    p = 1.0 - tf.keras.backend.mean(fsp * fst) / (devP * devT + tf.keras.backend.epsilon())
    p = tf.where(_is_nan(p), 0.5, p)
    p = tf.where(_is_inf(p), 0.5, p)
    return alpha * p + (1 - alpha) * r

def RMSE(y_true, y_pred):
    return tf.keras.backend.sqrt(tf.keras.backend.mean(tf.keras.backend.square(y_pred - y_true), axis=-1))

def PCC(y_true, y_pred):
    fsp = y_pred - tf.keras.backend.mean(y_pred)
    fst = y_true - tf.keras.backend.mean(y_true)
    devP = tf.keras.backend.std(y_pred)
    devT = tf.keras.backend.std(y_true)
    _is_nan = getattr(tf.math, 'is_nan', getattr(tf, 'is_nan', None))
    _is_inf = getattr(tf.math, 'is_inf', getattr(tf, 'is_inf', None))
    val = tf.keras.backend.mean(fsp * fst) / (devP * devT + tf.keras.backend.epsilon())
    val = tf.where(_is_nan(val), 0.0, val)
    val = tf.where(_is_inf(val), 0.0, val)
    return val

def calc_pcc(y_true, y_pred):
    return stats.pearsonr(y_true.ravel(), y_pred.ravel())[0]

def calc_rmse(y_true, y_pred):
    return np.sqrt(np.mean((y_true.ravel() - y_pred.ravel())**2))


# ============================================================================
# DADOS
# ============================================================================

def load_and_prepare(csv_path, scaler, n_channels, ch2_prefix='ch2_', ch3_prefix='ch3_'):
    df = pd.read_csv(csv_path, index_col=0, header=0).dropna()

    if n_channels == 1:
        ch1_cols = [c for c in df.columns if c.startswith('ch1_') or
                    (not c.startswith('ch') and c != 'pKa' and c != 'affinity')]
        X_raw = df[ch1_cols].values
        X_scaled = scaler.transform(X_raw)
        n = X_raw.shape[0]
        X = X_scaled.reshape(n, 64, 60, 1)
    elif n_channels == 2:
        ch1_cols = [c for c in df.columns if c.startswith('ch1_')]
        ch2_cols = [c for c in df.columns if c.startswith(ch2_prefix)]
        X_comb = np.concatenate([df[ch1_cols].values, df[ch2_cols].values], axis=1)
        X_scaled = scaler.transform(X_comb)
        n = X_comb.shape[0]
        X = np.zeros((n, 64, 60, 2))
        X[:, :, :, 0] = X_scaled[:, :3840].reshape(n, 64, 60)
        X[:, :, :, 1] = X_scaled[:, 3840:].reshape(n, 64, 60)
    elif n_channels == 3:
        ch1_cols = [c for c in df.columns if c.startswith('ch1_')]
        ch2_cols = [c for c in df.columns if c.startswith(ch2_prefix)]
        ch3_cols = [c for c in df.columns if c.startswith(ch3_prefix)]
        X_comb = np.concatenate([df[ch1_cols].values, df[ch2_cols].values,
                                  df[ch3_cols].values], axis=1)
        X_scaled = scaler.transform(X_comb)
        n = X_comb.shape[0]
        X = np.zeros((n, 64, 60, 3))
        X[:, :, :, 0] = X_scaled[:, :3840].reshape(n, 64, 60)
        X[:, :, :, 1] = X_scaled[:, 3840:7680].reshape(n, 64, 60)
        X[:, :, :, 2] = X_scaled[:, 7680:].reshape(n, 64, 60)

    y_col = 'pKa' if 'pKa' in df.columns else 'affinity'
    y = df[y_col].values
    return X, y, df.index.tolist()


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ensemble prediction")
    parser.add_argument("-results_dir", required=True,
                        help="Diretório com subpastas 1/, 2/, ..., N/")
    parser.add_argument("-fn_test", required=True,
                        help="CSV do conjunto de teste")
    parser.add_argument("-n_channels", type=int, default=3,
                        help="Número de canais (1, 2 ou 3)")
    parser.add_argument("-model_prefix", type=str, default="model_3ch_dense4",
                        help="Prefixo do arquivo .h5 (sem extensão)")
    parser.add_argument("-scaler_prefix", type=str, default="scaler_3ch_dense4",
                        help="Prefixo do arquivo .pkl (sem extensão)")
    parser.add_argument("-out", type=str, default="ensemble_predictions.csv",
                        help="CSV de saída com predições")
    parser.add_argument("-ch2_prefix", type=str, default="ch2_",
                        help="Prefixo das colunas do canal 2 (default: ch2_, physchem: chEN_)")
    parser.add_argument("-ch3_prefix", type=str, default="ch3_",
                        help="Prefixo das colunas do canal 3 (default: ch3_, physchem: chPOL_)")
    args = parser.parse_args()

    print("=" * 70)
    print("  ENSEMBLE PREDICTION")
    print("=" * 70)

    # Descobre subpastas
    subdirs = sorted(glob.glob(os.path.join(args.results_dir, "*/")),
                     key=lambda x: int(os.path.basename(x.rstrip('/')))
                     if os.path.basename(x.rstrip('/')).isdigit() else 999)

    # Filtra apenas as que têm modelo e scaler
    valid_models = []
    for sd in subdirs:
        model_path = os.path.join(sd, f"{args.model_prefix}.h5")
        scaler_path = os.path.join(sd, f"{args.scaler_prefix}.pkl")
        if os.path.exists(model_path) and os.path.exists(scaler_path):
            valid_models.append((sd, model_path, scaler_path))

    print(f"  Modelos encontrados: {len(valid_models)}")
    print(f"  Teste: {args.fn_test}")
    print(f"  Canais: {args.n_channels}")
    print("=" * 70)

    if not valid_models:
        print("ERRO: Nenhum modelo encontrado!")
        sys.exit(1)

    # Predição com cada modelo
    custom_objects = {'PCC_RMSE': PCC_RMSE, 'RMSE': RMSE, 'PCC': PCC}
    all_predictions = []
    individual_metrics = []

    for i, (sd, model_path, scaler_path) in enumerate(valid_models):
        run_id = os.path.basename(sd.rstrip('/'))
        print(f"\n  Run {run_id}: carregando {os.path.basename(model_path)}...", end=" ")

        scaler = joblib.load(scaler_path)
        model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)

        X_test, y_test, complex_ids = load_and_prepare(args.fn_test, scaler, args.n_channels,
                                                        args.ch2_prefix, args.ch3_prefix)
        y_pred = model.predict(X_test, verbose=0).ravel()

        pcc_val = calc_pcc(y_test, y_pred)
        rmse_val = calc_rmse(y_test, y_pred)

        all_predictions.append(y_pred)
        individual_metrics.append({
            'run': run_id,
            'pcc': pcc_val,
            'rmse': rmse_val
        })

        print(f"PCC={pcc_val:.4f}  RMSE={rmse_val:.4f}")

        # Limpa memória
        del model
        tf.keras.backend.clear_session()

    # Ensemble: média das predições
    predictions_matrix = np.array(all_predictions)  # (N_models, N_samples)
    ensemble_pred = predictions_matrix.mean(axis=0)

    ensemble_pcc = calc_pcc(y_test, ensemble_pred)
    ensemble_rmse = calc_rmse(y_test, ensemble_pred)

    # Também calcula mediana (mais robusto a outliers)
    ensemble_median = np.median(predictions_matrix, axis=0)
    median_pcc = calc_pcc(y_test, ensemble_median)
    median_rmse = calc_rmse(y_test, ensemble_median)

    # Resultados
    print(f"\n{'=' * 70}")
    print(f"  RESULTADOS")
    print(f"{'=' * 70}")

    print(f"\n  Modelos individuais:")
    print(f"    {'Run':<6} {'PCC':>8} {'RMSE':>8}")
    print(f"    {'-'*6} {'-'*8} {'-'*8}")
    for m in individual_metrics:
        print(f"    {m['run']:<6} {m['pcc']:>8.4f} {m['rmse']:>8.4f}")

    pccs = [m['pcc'] for m in individual_metrics]
    rmses = [m['rmse'] for m in individual_metrics]
    print(f"\n    Média individual:  PCC={np.mean(pccs):.4f}±{np.std(pccs, ddof=1):.4f}  RMSE={np.mean(rmses):.4f}±{np.std(rmses, ddof=1):.4f}")

    print(f"\n  ENSEMBLE ({len(valid_models)} modelos):")
    print(f"    Média:    PCC={ensemble_pcc:.4f}  RMSE={ensemble_rmse:.4f}")
    print(f"    Mediana:  PCC={median_pcc:.4f}  RMSE={median_rmse:.4f}")

    # Ganho
    gain_pcc = ensemble_pcc - np.mean(pccs)
    gain_rmse = ensemble_rmse - np.mean(rmses)
    print(f"\n  Ganho do ensemble sobre média individual:")
    print(f"    ΔPCC  = {gain_pcc:+.4f}")
    print(f"    ΔRMSE = {gain_rmse:+.4f}")

    # Comparação com melhor individual
    best_idx = np.argmax(pccs)
    print(f"\n  Melhor individual: Run {individual_metrics[best_idx]['run']} (PCC={pccs[best_idx]:.4f})")
    print(f"  Ensemble vs melhor: ΔPCC = {ensemble_pcc - pccs[best_idx]:+.4f}")

    print(f"\n{'=' * 70}")

    # Salva predições
    df_out = pd.DataFrame({
        'complex_id': complex_ids,
        'pKa_experimental': y_test,
        'pKa_ensemble_mean': ensemble_pred,
        'pKa_ensemble_median': ensemble_median,
    })
    for i, m in enumerate(individual_metrics):
        df_out[f'pKa_run_{m["run"]}'] = all_predictions[i]

    df_out.to_csv(args.out, index=False, float_format="%.4f")
    print(f"  Predições salvas: {args.out}")

    # Scatter plot
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))

        # Ensemble vs experimental
        ax1.scatter(y_test, ensemble_pred, c='#059669', s=20, alpha=0.6, edgecolors='white', linewidths=0.3)
        lims = [min(y_test.min(), ensemble_pred.min()) - 0.5,
                max(y_test.max(), ensemble_pred.max()) + 0.5]
        ax1.plot(lims, lims, 'k--', linewidth=0.8, alpha=0.5)
        ax1.set_xlabel('pKa experimental')
        ax1.set_ylabel('pKa predito (ensemble)')
        ax1.set_title(f'Ensemble ({len(valid_models)} modelos)\nPCC={ensemble_pcc:.4f}  RMSE={ensemble_rmse:.4f}',
                       fontweight='bold')
        ax1.set_xlim(lims)
        ax1.set_ylim(lims)

        # Comparação: individual vs ensemble
        ax2.bar(['Média\nindividual', 'Ensemble\n(média)', 'Ensemble\n(mediana)', 'Melhor\nindividual'],
                [np.mean(pccs), ensemble_pcc, median_pcc, max(pccs)],
                color=['#6B7280', '#059669', '#2563EB', '#F59E0B'],
                alpha=0.7, edgecolor='white')
        ax2.set_ylabel('PCC (R) — Test set')
        ax2.set_title('Comparação ensemble vs individual', fontweight='bold')

        for i, v in enumerate([np.mean(pccs), ensemble_pcc, median_pcc, max(pccs)]):
            ax2.text(i, v + 0.002, f'{v:.4f}', ha='center', fontsize=10, fontweight='bold')

        plt.tight_layout()
        scatter_path = args.out.replace('.csv', '_scatter.png')
        fig.savefig(scatter_path, dpi=300, bbox_inches='tight')
        fig.savefig(scatter_path.replace('.png', '.pdf'), bbox_inches='tight')
        plt.close()
        print(f"  Scatter plot: {scatter_path}")
    except Exception as e:
        print(f"  Scatter plot não gerado: {e}")

    print(f"\nConcluído!")
