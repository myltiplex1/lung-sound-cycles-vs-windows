"""Trains the YAMNet classifier and the mel spectrogram network.

usage: python code/2_train_tensorflow.py [--split disjoint|official]
Run with --help for the other options. Finished runs are skipped, so an interrupted job can be started again.
"""
import os
import random

import librosa
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from tensorflow.keras import callbacks, layers, models

import common as C

N_INPUT = int(C.INPUT_S * C.SR)
MEL_SHAPE = (C.N_MELS, N_INPUT // C.HOP + 1, 1)


def load_yamnet():
    return hub.load("https://tfhub.dev/google/yamnet/1")


def make_extractor():
    yamnet = load_yamnet()

    def extract(segments):
        features = np.zeros((len(segments), 2048), np.float32)
        mel = np.zeros((len(segments),) + MEL_SHAPE, np.float16)
        for i, s in enumerate(segments):
            frames = yamnet(s if len(s) >= 15600 else C.fix_length(s, 15600))[1].numpy()
            features[i] = np.concatenate([frames.mean(0), frames.max(0)])
            m = librosa.feature.melspectrogram(y=C.fix_length(s, N_INPUT), sr=C.SR, n_fft=C.N_FFT, hop_length=C.HOP,
                                               n_mels=C.N_MELS, fmin=C.FMIN, fmax=C.FMAX, power=2.0)
            mel[i, ..., 0] = np.log(m + 1e-6)
        return {"yamnet": features, "mel": mel}
    return extract


def compiled(inputs, x):
    m = models.Model(inputs, layers.Dense(4, activation="softmax")(x))
    m.compile(tf.keras.optimizers.Adam(C.LEARNING_RATE), "sparse_categorical_crossentropy")
    return m


def build_classifier(size):
    inputs = layers.Input((size,))
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.Dropout(0.4)(layers.BatchNormalization()(x))
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    return compiled(inputs, x)


def build_network():
    def conv(x, filters):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        return layers.ReLU()(layers.BatchNormalization()(x))

    inputs = layers.Input(MEL_SHAPE)
    x = layers.MaxPool2D(2)(conv(inputs, 32))
    x = layers.MaxPool2D(2)(conv(conv(x, 64), 64))
    x = layers.MaxPool2D(2)(conv(conv(x, 128), 128))
    x = layers.GlobalAveragePooling2D()(conv(conv(x, 256), 256))
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(layers.BatchNormalization()(x))
    return compiled(inputs, x)


class StopOnScore(callbacks.Callback):
    """Stops when the validation ICBHI Score no longer improves and keeps the best weights."""

    def __init__(self, x, y):
        super().__init__()
        self.x, self.y, self.best, self.wait, self.weights = x, y, -1.0, 0, None

    def on_epoch_end(self, epoch, logs=None):
        score = C.icbhi_score(self.y, self.model.predict(self.x, verbose=0, batch_size=256))
        if score > self.best + 1e-4:
            self.best, self.wait, self.weights = score, 0, self.model.get_weights()
        else:
            self.wait += 1
            if self.wait >= C.PATIENCE:
                self.model.stop_training = True

    def on_train_end(self, logs=None):
        self.model.set_weights(self.weights)


def mask_and_shift(x, y):
    """Masks one block of mel bands and one block of time steps, then shifts the spectrogram in time."""
    x = tf.cast(x, tf.float32)
    bands, steps = tf.shape(x)[0], tf.shape(x)[1]
    height = tf.random.uniform([], 0, 9, tf.int32)
    low = tf.random.uniform([], 0, bands - height + 1, tf.int32)
    width = tf.random.uniform([], 0, 41, tf.int32)
    first = tf.random.uniform([], 0, steps - width + 1, tf.int32)
    in_bands = tf.logical_and(tf.range(bands) >= low, tf.range(bands) < low + height)
    in_steps = tf.logical_and(tf.range(steps) >= first, tf.range(steps) < first + width)
    masked = tf.logical_or(in_bands[:, None], in_steps[None, :])[..., None]
    x = tf.where(masked, tf.zeros_like(x), x)
    return tf.roll(x, tf.random.uniform([], 0, steps, tf.int32), axis=1), y


def fit(model, x, y, x_val, y_val, epochs, spectrograms=False):
    stop = StopOnScore(x_val, y_val)
    how = dict(validation_data=(x_val, y_val), epochs=epochs, class_weight=dict(enumerate(map(float, C.class_weights(y)))), verbose=0,
               callbacks=[stop, callbacks.ReduceLROnPlateau(patience=C.LR_PATIENCE, factor=0.5, min_lr=1e-6, monitor="val_loss")])
    if spectrograms:
        data = (tf.data.Dataset.from_tensor_slices((x, y)).shuffle(len(y), reshuffle_each_iteration=True)
                .map(mask_and_shift, num_parallel_calls=tf.data.AUTOTUNE).batch(C.BATCH).prefetch(2))
        model.fit(data, shuffle=False, **how)
    else:
        model.fit(x, y, batch_size=C.BATCH, **how)
    return stop.best


def main():
    args = C.arguments(__doc__)
    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)
    study = C.Study(args)
    get, training = study.features(["yamnet", "mel"], make_extractor())
    for kind, seed in study.runs():
        path = study.prediction_file("tensorflow", kind, seed)
        if os.path.exists(path):
            continue
        random.seed(seed)
        np.random.seed(seed)
        tf.keras.utils.set_random_seed(seed)
        tr, va = study.index(kind, "train"), study.index(kind, "val")
        y, y_val = np.concatenate([study.y[tr]] * (1 + study.copies)), study.y[va]
        out = {}

        classifier = build_classifier(2048)
        score = {"yamnet": fit(classifier, training("yamnet", tr), y, get("yamnet", va), y_val, 2 if args.quick else C.EPOCHS_CLASSIFIER)}
        for name, index, running in study.prediction_sets():
            out[f"yamnet|{name}"] = classifier.predict(get("yamnet", index, running), verbose=0, batch_size=512)

        x = training("mel", tr).astype(np.float32)
        mean, sd = x.mean(axis=(0, 2, 3), keepdims=True)[0], x.std(axis=(0, 2, 3), keepdims=True)[0] + 1e-6
        scale = lambda m: ((m.astype(np.float32) - mean) / sd).astype(np.float32)
        network = build_network()
        score["mel_network"] = fit(network, (x - mean) / sd, y, scale(get("mel", va)), y_val,
                                   2 if args.quick else C.EPOCHS_NETWORK, spectrograms=True)
        for name, index, running in study.prediction_sets():
            out[f"mel_network|{name}"] = network.predict(scale(get("mel", index, running)), verbose=0, batch_size=128)

        np.savez_compressed(path, **out)
        print(f"trained on {kind}, seed {seed}, validation scores", {k: round(float(v), 3) for k, v in score.items()}, flush=True)
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()
