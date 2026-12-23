"""20 döngülük sensör geçmişi için küçük bir Keras modeli."""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.preprocessing import StandardScaler


class WindowScaler(TransformerMixin, BaseEstimator):
    def fit(self, x, y=None):
        # Son adımlarda her gerçek döngü tam bir kez yer alır.
        self.scaler_ = StandardScaler().fit(x[:, -1, :])
        return self

    def transform(self, x):
        flat = x.reshape(-1, x.shape[-1])
        return self.scaler_.transform(flat).reshape(x.shape)


class LSTMRegressor(RegressorMixin, BaseEstimator):
    """Sabit eğitim süresi sayesinde dış doğrulama grubu erken durdurmada kullanılmaz."""

    def __init__(self, epochs=20, batch_size=128, seed=42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed

    def _network(self):
        import keras

        return keras.Sequential(
            [
                keras.Input(shape=self.input_shape_),
                keras.layers.LSTM(32),
                keras.layers.Dense(16, activation="relu"),
                keras.layers.Dense(1, activation="softplus"),
            ]
        )

    def fit(self, x, y):
        import keras
        import tensorflow as tf

        keras.backend.clear_session()
        keras.utils.set_random_seed(self.seed)
        tf.config.experimental.enable_op_determinism()
        self.input_shape_ = x.shape[1:]
        network = self._network()
        network.compile(optimizer=keras.optimizers.Adam(0.003), loss="mse")
        # Eğitimde hedefi yüz döngü birimine çevir, tahminde tekrar döngüye dön.
        target = np.asarray(y, dtype=np.float32) / 100
        network.fit(x, target, epochs=self.epochs, batch_size=self.batch_size, verbose=0)
        self.weights_ = network.get_weights()
        return self

    def predict(self, x):
        # joblib yalnızca ağırlıkları ve giriş boyutunu saklar.
        network = self._network()
        network.set_weights(self.weights_)
        values = network.predict(x, batch_size=self.batch_size, verbose=0)
        return np.asarray(values).ravel() * 100
