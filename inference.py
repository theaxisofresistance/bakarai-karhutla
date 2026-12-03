from pathlib import Path
import json
import zipfile
import tempfile

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from huggingface_hub import hf_hub_download
import tensorflow as tf

tf.config.run_functions_eagerly(True)

@keras.utils.register_keras_serializable(package='BakarAI')
class GraphAttention(layers.Layer):
    def __init__(self, neighbors, mask, hidden=32, **kwargs):
        super().__init__(**kwargs)
        self.neighbors = np.asarray(neighbors, dtype=np.int32)
        self.mask = np.asarray(mask, dtype=bool)
        self.hidden = hidden
        self.project = layers.Dense(hidden)
        self.center_score = layers.Dense(1, use_bias=False)
        self.neighbor_score = layers.Dense(1, use_bias=False)

    def build(self, input_shape):
        self.project.build(input_shape)
        hidden_shape = tuple(input_shape[:-1]) + (self.hidden,)
        self.center_score.build(hidden_shape)
        self.neighbor_score.build(hidden_shape)
        super().build(input_shape)

    def call(self, x):
        # x: [batch, bulan, grid, fitur]
        h = self.project(x)
        nearby = tf.gather(h, self.neighbors, axis=2)

        # Hitung bobot attention untuk setiap tetangga.
        center = self.center_score(h)
        neighbor = tf.gather(self.neighbor_score(h), self.neighbors, axis=2)
        scores = tf.nn.leaky_relu(center[..., None] + neighbor, alpha=0.2)
        scores = tf.squeeze(scores, axis=-1)
        scores = tf.where(self.mask, scores, tf.cast(-1e9, scores.dtype))
        weights = tf.nn.softmax(scores, axis=-1)
        return tf.nn.elu(tf.reduce_sum(weights[..., None] * nearby, axis=3))

    def get_config(self):
        return {**super().get_config(), 'neighbors': self.neighbors.tolist(),
                'mask': self.mask.tolist(), 'hidden': self.hidden}



FEATURES = ['fire_count_nh', 'frp_sum_nh', 't2m', 'tp', 'u10', 'v10',
            'wind_speed', 'peat_fraction', 'oil_palm_fraction',
            'wood_fibre_fraction', 'road_density_km_per_km2', 'cell_area_km2']


def fix_config(obj):
    # Buang opsi kosong yang belum dikenal Keras versi lama.
    if isinstance(obj, dict):
        params = obj.get('config')
        if isinstance(params, dict):
            keys = {'GlorotUniform': ['input_axes', 'output_axes'],
                    'Dense': ['quantization_config']}
            for key in keys.get(obj.get('class_name'), []):
                if params.get(key) is None:
                    params.pop(key, None)
            if obj.get('class_name') == 'GRU':
                params['use_cudnn'] = False
        for value in obj.values():
            fix_config(value)
    elif isinstance(obj, list):
        for value in obj:
            fix_config(value)


def load_model(path):
    # Salinan sementara; model asli tidak diubah.
    with tempfile.TemporaryDirectory() as tmp:
        fixed = Path(tmp) / 'model.keras'
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(fixed, 'w') as dest:
            config = json.loads(source.read('config.json'))
            fix_config(config)
            for name in source.namelist():
                dest.writestr(name, json.dumps(config) if name == 'config.json'
                              else source.read(name))
        model = keras.models.load_model(fixed, compile=False)
    return model


def load_assets(folder):
    folder = Path(folder)
    with np.load(folder / 'preprocessing.npz', allow_pickle=False) as f:
        prep = dict(f)
    grid = pd.read_csv(folder / 'grid_metadata.csv', dtype={'cell_id': str})
    if not np.array_equal(grid.cell_id, prep['cell_ids'].astype(str)):
        raise ValueError('Urutan grid tidak sama dengan training.')
    model = load_model(folder / 'bakarai_stgnn.keras')
    gat = next((layer for layer in model.layers if isinstance(layer, GraphAttention)), None)
    if gat is None:
        raise ValueError('Layer Graph Attention tidak ditemukan.')
    if not np.array_equal(gat.neighbors, prep['neighbors']) or not np.array_equal(gat.mask, prep['mask']):
        raise ValueError('Graph dan preprocessing tidak cocok.')
    return model, prep, grid, gat


def read_panel(path=None):
    if not path:
        path = hf_hub_download(repo_id='jq5522/aml_indo_fires',
                               filename='panel_core_2012_2025.parquet', repo_type='dataset')
    df = pd.read_parquet(path)
    df['cell_id'] = df.cell_id.astype(str)
    df['time'] = pd.to_datetime(df.time).dt.to_period('M').dt.to_timestamp()
    if df.duplicated(['time', 'cell_id']).any():
        raise ValueError('Ada data grid dan bulan yang duplikat.')
    return df


def prepare_input(df, prep, grid, target):
    names = FEATURES + ['month_sin', 'month_cos'] + [f'{c}_missing' for c in FEATURES]
    if names != prep['feature_names'].astype(str).tolist():
        raise ValueError('Daftar fitur berbeda dari training.')
    window = int(prep['window'])
    months = pd.date_range(end=target - pd.offsets.MonthBegin(1), periods=window, freq='MS')
    recent = df[df.time.isin(months) & df.cell_id.isin(grid.cell_id)].copy()
    if not months.isin(recent.time).all():
        raise ValueError('Riwayat bulan belum lengkap.')
    coords = recent.merge(grid[['cell_id', 'lon_centre', 'lat_centre']], on='cell_id', suffixes=('', '_train'))
    for col in ['lon_centre', 'lat_centre']:
        if not np.allclose(coords[col], coords[col + '_train'], atol=1e-5):
            raise ValueError('Koordinat grid berbeda dari training.')
    index = pd.MultiIndex.from_product([months, grid.cell_id], names=['time', 'cell_id'])
    data = recent.set_index(['time', 'cell_id']).reindex(index)[FEATURES]
    data = data.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)
    for col in ['fire_count_nh', 'frp_sum_nh', 'road_density_km_per_km2']:
        data[col] = np.log1p(data[col].clip(lower=0))
    month = index.get_level_values('time').month
    data['month_sin'] = np.sin(2 * np.pi * (month - 1) / 12)
    data['month_cos'] = np.cos(2 * np.pi * (month - 1) / 12)
    values = data.to_numpy('float32').reshape(window, len(grid), -1)
    missing = ~np.isfinite(values)
    values = np.where(missing, prep['median'], values)
    normalized = (values - prep['mean']) / prep['std']
    missing = missing[..., :len(FEATURES)]
    X = np.concatenate([normalized, missing], axis=-1).astype('float32')[None]
    return X, missing.mean(axis=(0, 2))


def predict(model, X, grid, prep, target, missing):
    X = tf.convert_to_tensor(X, dtype=tf.float32)

    if tuple(X.shape[1:]) != tuple(model.input_shape[1:]):
        raise ValueError('Ukuran input tidak cocok dengan model.')

    with tf.device('/CPU:0'):
        raw = model(X, training=False).numpy()[0]

    prob = tf.sigmoid(raw[:, 0]).numpy()

    result = grid.copy()
    result['forecast_month'] = target.strftime('%Y-%m-%d')
    result['probability'] = prob
    result['expected_hotspots'] = prob * (1 + raw[:, 1] + 1e-6)
    result['priority'] = prob >= float(prep['threshold'])
    result['missing_fraction'] = missing

    return result


def recursive_forecast(model, df, grid, prep, target, horizon=1):
    """Feed expected counts back as raw fire counts; persist other covariates.

    Only observations strictly before target are used, including for historical
    forecasts. Return the generated history so any step can be explained using
    its actual input window without retaining all normalized tensors.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError('Horizon harus berupa bilangan bulat positif.')
    target = pd.Timestamp(target).to_period('M').to_timestamp()
    start = target - pd.DateOffset(months=int(prep['window']))
    history = df.loc[(df.time >= start) & (df.time < target)
                     & df.cell_id.isin(grid.cell_id)].copy()
    results = []
    for step in range(horizon):
        month = target + pd.DateOffset(months=step)
        X, missing = prepare_input(history, prep, grid, month)
        result = predict(model, X, grid, prep, month, missing)
        result['forecast_step'] = step + 1
        results.append(result)

        # Preserve raw units: prepare_input applies log1p and scaling once.
        previous = history[history.time == month - pd.offsets.MonthBegin(1)]
        next_rows = previous.set_index('cell_id').reindex(grid.cell_id).copy()
        next_rows['time'] = month
        next_rows['fire_count_nh'] = result.expected_hotspots.to_numpy()
        # Supply training coordinates even for grids missing in the last month.
        for col in ['lon_centre', 'lat_centre']:
            next_rows[col] = grid[col].to_numpy()
        history = pd.concat([history, next_rows.reset_index()], ignore_index=True)
    return pd.concat(results, ignore_index=True), history


def explain(model, X, node, names, steps=16):
    x = tf.convert_to_tensor(X)
    total = tf.zeros_like(x)
    for i in range(steps + 1):
        point = x * (i / steps)
        with tf.GradientTape() as tape:
            tape.watch(point)
            score = model(point, training=False)[0, node, 0]
        grad = tape.gradient(score, point)
        total += grad * (0.5 if i in (0, steps) else 1.0)
    ig = (x * total / steps).numpy()[0]
    table = pd.DataFrame({'feature': names, 'contribution': ig.sum(axis=(0, 1)),
                          'absolute_importance': np.abs(ig).sum(axis=(0, 1))})
    return table.sort_values('absolute_importance', ascending=False), ig


def spatial_relations(gat, X, forecast, node, ig=None):
    x = tf.convert_to_tensor(X)
    h = gat.project(x)
    center = gat.center_score(h)
    nearby = tf.gather(gat.neighbor_score(h), gat.neighbors, axis=2)
    scores = tf.squeeze(tf.nn.leaky_relu(center[..., None] + nearby, alpha=0.2), axis=-1)
    scores = tf.where(gat.mask, scores, tf.cast(-1e9, scores.dtype))
    weights = tf.nn.softmax(scores, axis=-1).numpy()[0]
    slots = gat.mask[node]
    ids = gat.neighbors[node, slots]
    result = forecast.iloc[ids][['cell_id', 'lon_centre', 'lat_centre', 'probability']].copy()
    result['target_cell'] = forecast.iloc[node].cell_id
    result['attention'] = weights[:, node, :][:, slots].mean(axis=0)
    result['is_self'] = ids == node
    if ig is not None:
        result['ig_contribution'] = ig[:, ids, :].sum(axis=(0, 2))
    return result.sort_values('attention', ascending=False)


def geojson(data):
    items = []
    for row in json.loads(data.to_json(orient='records')):
        x, y = row['lon_centre'], row['lat_centre']
        d = .125
        ring = [[x-d,y-d], [x+d,y-d], [x+d,y+d], [x-d,y+d], [x-d,y-d]]
        items.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                      'properties': row})
    return {'type': 'FeatureCollection', 'features': items}
