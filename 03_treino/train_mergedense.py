#!/usr/bin/env python
"""
train_mergedense.py
-------------------
Treinamento do Modelo MergeDense (Seção 4.4.3 da dissertação).

Mesmos canais de entrada do Modelo Merge (ch1 + ch2 + ch3), com uma camada
densa extra de 300 neurônios: 3 conv (32, 64, 128) + 4 densas (400, 300, 200, 100).

Tudo mais permanece idêntico ao train_3channel.py, para comparação controlada.
"""

import sys
import time
from sklearn import preprocessing
import tensorflow as tf
import pandas as pd
import numpy as np
import joblib
import argparse
from argparse import RawDescriptionHelpFormatter
import os
from scipy import stats

_is_nan = getattr(tf.math, 'is_nan', getattr(tf, 'is_nan', None))
_is_inf = getattr(tf.math, 'is_inf', getattr(tf, 'is_inf', None))


class TeeLogger:
    def __init__(self, filepath):
        self.terminal = sys.stdout
        self.log = open(filepath, 'w', buffering=1)
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def close(self):
        self.log.close()


class NaNSafeCallback(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.last_good_weights = None
        self.nan_detected = False
    def on_epoch_begin(self, epoch, logs=None):
        self.last_good_weights = self.model.get_weights()
        self.nan_detected = False
    def on_batch_end(self, batch, logs=None):
        loss = logs.get('loss', 0)
        if loss is not None and (np.isnan(loss) or np.isinf(loss)):
            self.nan_detected = True
            self.model.stop_training = True
    def on_epoch_end(self, epoch, logs=None):
        if self.nan_detected and self.last_good_weights is not None:
            self.model.set_weights(self.last_good_weights)


def rmse(y_true, y_pred):
    dev = np.square(y_true.ravel() - y_pred.ravel())
    return np.sqrt(np.sum(dev) / y_true.shape[0])

def pcc(y_true, y_pred):
    return stats.pearsonr(y_true.ravel(), y_pred.ravel())[0]

def pcc_rmse(y_true, y_pred):
    global alpha
    dev = np.square(y_true.ravel() - y_pred.ravel())
    r = np.sqrt(np.sum(dev) / y_true.shape[0])
    p = stats.pearsonr(y_true.ravel(), y_pred.ravel())[0]
    return (1 - p) * alpha + r * (1 - alpha)


def PCC_RMSE(y_true, y_pred):
    global alpha
    fsp = y_pred - tf.keras.backend.mean(y_pred)
    fst = y_true - tf.keras.backend.mean(y_true)
    devP = tf.keras.backend.std(y_pred)
    devT = tf.keras.backend.std(y_true)
    r = tf.keras.backend.sqrt(tf.keras.backend.mean(tf.keras.backend.square(y_pred - y_true), axis=-1))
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
    val = tf.keras.backend.mean(fsp * fst) / (devP * devT + tf.keras.backend.epsilon())
    val = tf.where(_is_nan(val), 0.0, val)
    val = tf.where(_is_inf(val), 0.0, val)
    return val


def load_3ch(csv_path):
    df = pd.read_csv(csv_path, index_col=0, header=0).dropna()
    ch1_cols = [c for c in df.columns if c.startswith('ch1_')]
    ch2_cols = [c for c in df.columns if c.startswith('ch2_')]
    ch3_cols = [c for c in df.columns if c.startswith('ch3_')]
    return df, df[ch1_cols].values, df[ch2_cols].values, df[ch3_cols].values

def prepare_input(X_ch1, X_ch2, X_ch3, scaler=None, fit=False):
    n = X_ch1.shape[0]
    X_comb = np.concatenate([X_ch1, X_ch2, X_ch3], axis=1)
    if scaler is None:
        scaler = preprocessing.StandardScaler()
        fit = True
    X_sc = scaler.fit_transform(X_comb) if fit else scaler.transform(X_comb)
    X = np.zeros((n, 64, 60, 3))
    X[:, :, :, 0] = X_sc[:, :3840].reshape(n, 64, 60)
    X[:, :, :, 1] = X_sc[:, 3840:7680].reshape(n, 64, 60)
    X[:, :, :, 2] = X_sc[:, 7680:].reshape(n, 64, 60)
    return X, scaler


# ============================================================================
# VARIAÇÕES ARQUITETURAIS
# ============================================================================

ARCH_DESCRIPTIONS = {
    'dense4': '3 conv (32,64,128) + 4 dense (400,300,200,100) — +1 densa (MergeDense)',
}

def create_model(arch='dense4', input_size=(64, 60, 3), lr=0.001, dropout=0.0):
    model = tf.keras.Sequential()

    # Camadas convolucionais (idênticas ao OnionNet original)
    conv_filters = [32, 64, 128]

    for i, filters in enumerate(conv_filters):
        if i == 0:
            model.add(tf.keras.layers.Conv2D(filters, 4, 1, padding="valid",
                                              input_shape=input_size))
        else:
            model.add(tf.keras.layers.Conv2D(filters, 4, 1, padding="valid"))
        model.add(tf.keras.layers.Activation("relu"))

    model.add(tf.keras.layers.Flatten())

    # Camadas densas: 400-200-100 do original + uma camada de 300 neurônios
    dense_units = [400, 300, 200, 100]

    for units in dense_units:
        model.add(tf.keras.layers.Dense(units, kernel_regularizer=tf.keras.regularizers.l2(0.01)))
        model.add(tf.keras.layers.Activation("relu"))
        model.add(tf.keras.layers.BatchNormalization())
        model.add(tf.keras.layers.Dropout(dropout))

    # Output
    model.add(tf.keras.layers.Dense(1, kernel_regularizer=tf.keras.regularizers.l2(0.01)))
    model.add(tf.keras.layers.Activation("relu"))

    sgd = tf.keras.optimizers.SGD(lr=lr, momentum=0.9, decay=1e-6, clipnorm=1.0)
    model.compile(optimizer=sgd, loss=PCC_RMSE, metrics=['mse', RMSE, PCC])
    return model


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OnionNet 3ch — Modelo MergeDense",
                                     formatter_class=RawDescriptionHelpFormatter)
    parser.add_argument("-fn_train", type=str, required=True)
    parser.add_argument("-fn_validate", type=str, required=True)
    parser.add_argument("-fn_test", type=str, required=True)
    parser.add_argument("-arch", type=str, default="dense4",
                        choices=['dense4'],
                        help="Variação arquitetural")
    parser.add_argument("-y_col", type=str, default="pKa")
    parser.add_argument("-model", type=str, default="model_3ch.h5")
    parser.add_argument("-scaler", type=str, default="scaler_3ch.pkl")
    parser.add_argument("-log", type=str, default="training_log_3ch.csv")
    parser.add_argument("-terminal_log", type=str, default="terminal_output.txt")
    parser.add_argument("-lr_init", type=float, default=0.001)
    parser.add_argument("-epochs", type=int, default=300)
    parser.add_argument("-batch", type=int, default=128)
    parser.add_argument("-patience", type=int, default=40)
    parser.add_argument("-delta_loss", type=float, default=0.01)
    parser.add_argument("-dropout", type=float, default=0.0)
    parser.add_argument("-alpha", type=float, default=0.8)
    args = parser.parse_args()

    logger = TeeLogger(args.terminal_log)
    sys.stdout = logger

    global alpha
    alpha = args.alpha

    print("=" * 70)
    print(f"  ONIONNET 3ch — VARIAÇÃO ARQUITETURAL: {args.arch.upper()}")
    print(f"  {ARCH_DESCRIPTIONS[args.arch]}")
    print("=" * 70)
    print(f"  α={alpha}  lr={args.lr_init}  dropout={args.dropout}  "
          f"batch={args.batch}  patience={args.patience}")
    print("=" * 70)

    # Dados
    print("\n[1/4] Carregando dados...")
    df_tr, X_tr1, X_tr2, X_tr3 = load_3ch(args.fn_train)
    y_train = df_tr[args.y_col].values
    df_vl, X_vl1, X_vl2, X_vl3 = load_3ch(args.fn_validate)
    y_val = df_vl[args.y_col].values
    df_ts, X_ts1, X_ts2, X_ts3 = load_3ch(args.fn_test)
    y_test = df_ts[args.y_col].values
    print(f"  Train: {len(y_train)}  Val: {len(y_val)}  Test: {len(y_test)}")

    # Scaler
    print("[2/4] Normalizando...")
    _, scaler = prepare_input(np.vstack([X_tr1, X_vl1]),
                               np.vstack([X_tr2, X_vl2]),
                               np.vstack([X_tr3, X_vl3]), fit=True)
    X_train, _ = prepare_input(X_tr1, X_tr2, X_tr3, scaler)
    X_val, _ = prepare_input(X_vl1, X_vl2, X_vl3, scaler)
    X_test, _ = prepare_input(X_ts1, X_ts2, X_ts3, scaler)
    y_train, y_val, y_test = y_train.reshape(-1,1), y_val.reshape(-1,1), y_test.reshape(-1,1)
    joblib.dump(scaler, args.scaler)

    # Modelo
    print(f"[3/4] Criando modelo ({args.arch})...")
    model = create_model(arch=args.arch, lr=args.lr_init, dropout=args.dropout)
    print(f"  Input shape: (64, 60, 3)")
    print(f"  Parâmetros: {model.count_params():,}")
    model.summary(print_fn=lambda x: print(f"  {x}"))

    # Treinamento
    print("\n[4/4] Treinando...\n")

    nan_cb = NaNSafeCallback()
    stopping = [[0, 999.9]]
    history = []
    nan_recoveries = 0
    t0 = time.time()

    print(f"{'Ep':>4} │ {'L_tr':>7} {'R_tr':>7} {'P_tr':>6} │ "
          f"{'L_vl':>7} {'R_vl':>7} {'P_vl':>6} │ "
          f"{'R_ts':>7} {'P_ts':>6} │ Status")
    print("─" * 78)

    for epoch in range(1, args.epochs + 1):
        nan_cb.nan_detected = False
        model.stop_training = False

        model.fit(X_train, y_train, validation_data=(X_val, y_val),
                  batch_size=args.batch, epochs=1, verbose=0, callbacks=[nan_cb])

        if nan_cb.nan_detected:
            nan_recoveries += 1
            print(f"{epoch:>4} │ {'--- NaN detectado, pesos restaurados ---':^55} │ rec#{nan_recoveries}")
            continue

        yp_tr = model.predict(X_train, verbose=0).ravel()
        if np.any(np.isnan(yp_tr)):
            nan_recoveries += 1
            if nan_cb.last_good_weights:
                model.set_weights(nan_cb.last_good_weights)
            print(f"{epoch:>4} │ {'--- NaN em predict, pesos restaurados ---':^55} │ rec#{nan_recoveries}")
            continue

        l_tr = pcc_rmse(y_train.ravel(), yp_tr)
        r_tr = rmse(y_train.ravel(), yp_tr)
        p_tr = pcc(y_train.ravel(), yp_tr)

        yp_vl = model.predict(X_val, verbose=0).ravel()
        l_vl = pcc_rmse(y_val.ravel(), yp_vl)
        r_vl = rmse(y_val.ravel(), yp_vl)
        p_vl = pcc(y_val.ravel(), yp_vl)

        yp_ts = model.predict(X_test, verbose=0).ravel()
        r_ts = rmse(y_test.ravel(), yp_ts)
        p_ts = pcc(y_test.ravel(), yp_ts)
        l_ts = pcc_rmse(y_test.ravel(), yp_ts)

        history.append([epoch, l_tr, p_tr, r_tr, l_vl, p_vl, r_vl, l_ts, p_ts, r_ts])
        pd.DataFrame(history,
                     columns=['epoch','loss_train','pcc_train','rmse_train',
                              'loss_val','pcc_val','rmse_val',
                              'loss_test','pcc_test','rmse_test']
        ).to_csv(args.log, index=False, float_format="%.4f")

        status = ""
        if stopping[-1][1] - l_vl >= args.delta_loss:
            model.save(args.model)
            stopping.append([epoch, l_vl])
            status = "✓ SALVO"
        else:
            gap = epoch - stopping[-1][0]
            status = f"  ({gap}/{args.patience})"
            if gap >= args.patience:
                status = "STOP"

        print(f"{epoch:>4} │ {l_tr:>7.4f} {r_tr:>7.4f} {p_tr:>6.4f} │ "
              f"{l_vl:>7.4f} {r_vl:>7.4f} {p_vl:>6.4f} │ "
              f"{r_ts:>7.4f} {p_ts:>6.4f} │ {status}")

        if status == "STOP":
            break

    elapsed = time.time() - t0
    best_ep = stopping[-1][0]
    best_loss = stopping[-1][1]

    print(f"\n{'=' * 70}")
    print(f"  CONCLUÍDO em {elapsed/60:.1f} min")
    print(f"  Arquitetura: {args.arch} — {ARCH_DESCRIPTIONS[args.arch]}")
    print(f"  Melhor epoch: {best_ep}  loss_val: {best_loss:.4f}")
    print(f"  NaN recuperados: {nan_recoveries}")
    print(f"  Arquivos: {args.model} | {args.scaler} | {args.log} | {args.terminal_log}")
    print(f"{'=' * 70}")

    sys.stdout = logger.terminal
    logger.close()
    sys.exit(0 if best_ep > 0 else 1)
