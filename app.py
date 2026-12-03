from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from inference import load_assets, read_panel, prepare_input, recursive_forecast, explain, spatial_relations, geojson

st.set_page_config(page_title='BakarAI', page_icon='🌿', layout='wide')
st.title('BakarAI')
st.caption('Prediksi hotspot bulanan di Sumatra dan Kalimantan')

@st.cache_resource
def assets(folder):
    return load_assets(folder)

@st.cache_data
def panel(path):
    return read_panel(path)


def show_map(data, column, label):
    if data.empty:
        st.info('Tidak ada grid yang sesuai dengan pilihan ini.')
        return
    shape = geojson(data)
    fig = px.choropleth_map(data, geojson=shape, locations='cell_id',
                            featureidkey='properties.cell_id', color=column,
                            color_continuous_scale='YlOrRd',
                            range_color=(0, 1) if column == 'probability' else None,
                            center={'lat': 0, 'lon': 109}, zoom=4,
                            map_style='carto-positron', labels={column: label},
                            hover_data=['cell_id', 'probability', 'expected_hotspots'])
    fig.update_layout(height=510, margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)


def downloads(data, name, spatial=True):
    a, b = st.columns(2)
    a.download_button('Unduh CSV', data.to_csv(index=False), name + '.csv', 'text/csv', key=name+'_csv')
    if spatial:
        b.download_button('Unduh GeoJSON', json.dumps(geojson(data)), name + '.geojson',
                          'application/geo+json', key=name+'_geo')

with st.sidebar:
    st.header('Data dan model')
    folder = st.text_input('Folder hasil training', str(Path(__file__).parent)+"/model")
    path = st.text_input('Path data Parquet (opsional)', help='Kosongkan untuk memakai dataset asli dari Hugging Face.')
    if st.button('Muat ulang data dan model'):
        st.cache_resource.clear()
        st.cache_data.clear()
        st.session_state.pop('forecast', None)
        st.rerun()

try:
    model, prep, grid, gat = assets(folder)
    df = panel(path)
except Exception as error:
    st.error(f'Belum bisa membuka model atau data: {error}')
    st.info('Pastikan folder berisi bakarai_stgnn.keras, preprocessing.npz dan grid_metadata.csv.')
    st.stop()

latest = df.time.max() + pd.offsets.MonthBegin(1)
with st.sidebar:
    month = st.date_input('Bulan prediksi', value=latest.date(), max_value=latest.date(),
                          min_value=(df.time.min() + pd.DateOffset(months=int(prep['window']))).date())
    target = pd.Timestamp(month).to_period('M').to_timestamp()
    horizon = st.number_input('Horizon prediksi (bulan)', min_value=1, max_value=24, value=1,
                              help='Lebih dari satu bulan menggunakan recursive forecasting.')
    st.caption(f'Data tersedia hingga {df.time.max():%m/%Y}. Prediksi menggunakan {int(prep["window"])} bulan sebelumnya.')
    if horizon > 1:
        st.caption('Recursive forecasting: estimasi hotspot menjadi input bulan berikutnya. '
                   'Cuaca, FRP, dan fitur lain memakai nilai terakhir sebelum bulan awal. '
                   'Ketidakpastian dapat meningkat pada horizon yang lebih panjang.')
    run = st.button('Buat prediksi', type='primary', use_container_width=True)

run_key = (folder, path, str(target), horizon)
if run:
    st.session_state.pop('forecast', None)
    try:
        with st.spinner('Menghitung prediksi hotspot...'):
            result, history = recursive_forecast(model, df, grid, prep, target, horizon)
        st.session_state['forecast'] = (run_key, history, result)
        st.session_state.pop('explanation', None)
    except Exception as error:
        st.error(f'Prediksi gagal: {error}')

saved = st.session_state.get('forecast')
if saved is None or saved[0] != run_key:
    st.info('Pilih bulan di panel sebelah kiri, lalu klik Buat prediksi.')
    st.stop()
_, history, all_forecasts = saved
if horizon > 1:
    st.subheader('Tren recursive forecasting')
    trend = all_forecasts.groupby('forecast_month', as_index=False).agg(
        expected_hotspots=('expected_hotspots', 'sum'))
    st.plotly_chart(px.line(trend, x='forecast_month', y='expected_hotspots', markers=True,
                            labels={'forecast_month': 'Bulan', 'expected_hotspots': 'Estimasi total hotspot'}),
                    use_container_width=True)
    st.download_button('Unduh seluruh bulan (CSV)', all_forecasts.to_csv(index=False),
                       'recursive_forecast.csv', 'text/csv')
    selected_month = st.selectbox('Bulan hasil', all_forecasts.forecast_month.unique(),
                                   format_func=lambda value: pd.Timestamp(value).strftime('%m/%Y'))
else:
    selected_month = all_forecasts.forecast_month.iloc[0]
forecast = all_forecasts[all_forecasts.forecast_month == selected_month].reset_index(drop=True)
X, _ = prepare_input(history, prep, grid, pd.Timestamp(selected_month))
key = (run_key, selected_month)
st.subheader(f'Prediksi {pd.Timestamp(selected_month):%m/%Y}')
a, b, c = st.columns(3)
a.metric('Grid prioritas', f'{forecast.priority.sum():,}')
b.metric('Estimasi total hotspot', f'{forecast.expected_hotspots.sum():,.1f}')
c.metric('Probabilitas tertinggi', f'{forecast.probability.max():.1%}')
st.caption('Hotspot satelit adalah indikator kebakaran, bukan konfirmasi kejadian. Batas prioritas berasal dari validasi model.')
if forecast.missing_fraction.max() > 0:
    st.warning(f'Rata-rata fitur input yang hilang: {forecast.missing_fraction.mean():.1%}. Nilai kosong diisi seperti saat training.')

page = st.sidebar.radio('Lihat hasil', ['Probabilitas hotspot', 'Jumlah hotspot', 'Lahan gambut',
                                      'Konsesi', 'Faktor risiko', 'Hubungan antarwilayah'])

if page == 'Probabilitas hotspot':
    st.header('Di mana hotspot mungkin muncul?')
    show_map(forecast, 'probability', 'Probabilitas')
    st.dataframe(forecast.nlargest(20, 'probability'), hide_index=True)
    downloads(forecast, 'forecast')
elif page == 'Jumlah hotspot':
    st.header('Perkiraan jumlah hotspot')
    st.write('Angka pecahan adalah nilai harapan model, bukan jumlah kejadian yang sudah terjadi.')
    show_map(forecast, 'expected_hotspots', 'Estimasi hotspot')
    st.dataframe(forecast.nlargest(20, 'expected_hotspots'), hide_index=True)
    downloads(forecast, 'hotspot_count')
elif page == 'Lahan gambut':
    st.header('Risiko di wilayah gambut')
    data = forecast[forecast.peat_fraction > 0].copy()
    data['peat_area_km2'] = data.peat_fraction * data.cell_area_km2
    st.write('Peta menampilkan grid yang mengandung gambut. Probabilitas berlaku untuk seluruh grid, bukan khusus area gambut.')
    show_map(data, 'probability', 'Probabilitas')
    st.dataframe(data.sort_values('probability', ascending=False), hide_index=True)
    downloads(data, 'peat_risk')
elif page == 'Konsesi':
    st.header('Risiko di wilayah konsesi')
    kind = st.selectbox('Jenis konsesi', ['Semua', 'Sawit', 'Serat kayu'])
    mask = (forecast.oil_palm_fraction > 0) | (forecast.wood_fibre_fraction > 0)
    if kind == 'Sawit':
        mask = forecast.oil_palm_fraction > 0
    elif kind == 'Serat kayu':
        mask = forecast.wood_fibre_fraction > 0
    data = forecast[mask].copy()
    for col in ['oil_palm', 'wood_fibre']:
        data[col + '_area_km2'] = data[col + '_fraction'] * data.cell_area_km2
    st.write('Cakupan konsesi mengikuti data sumber. Prediksi ini tidak menentukan lokasi api di dalam konsesi atau tanggung jawab perusahaan.')
    show_map(data, 'probability', 'Probabilitas')
    st.dataframe(data.sort_values('probability', ascending=False), hide_index=True)
    downloads(data, 'concession_risk')
else:
    ranked = forecast.sort_values('probability', ascending=False)
    cell = st.selectbox('Pilih grid', ranked.cell_id.tolist(), key='selected_grid')
    node = int(forecast.index[forecast.cell_id == cell][0])
    st.write(f'Probabilitas hotspot pada grid {cell}: **{forecast.iloc[node].probability:.1%}**')
    explanation = st.session_state.get('explanation')
    if page == 'Faktor risiko':
        st.header('Apa yang memengaruhi prediksi?')
        st.write('Integrated Gradients mengukur kontribusi fitur terhadap logit hotspot, dibandingkan dengan baseline rata-rata training. Nilainya bukan bukti penyebab kebakaran.')
        steps = st.selectbox('Jumlah langkah aproksimasi', [8, 16, 32], index=1)
        if st.button('Hitung kontribusi fitur'):
            with st.spinner('Menghitung gradien model...'):
                table, ig = explain(model, X, node, prep['feature_names'].astype(str), steps)
            st.session_state['explanation'] = (key, cell, table, ig, steps)
            explanation = st.session_state['explanation']
        if explanation and explanation[:2] == (key, cell) and explanation[4] == steps:
            table = explanation[2]
            fig = px.bar(table.head(12).sort_values('absolute_importance'), x='absolute_importance', y='feature', orientation='h', labels={'absolute_importance':'Besaran kontribusi','feature':'Fitur'})
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(table, hide_index=True)
            downloads(table.assign(cell_id=cell), 'feature_attribution', spatial=False)
    else:
        st.header('Hubungan dengan grid sekitar')
        st.write('Bobot attention menunjukkan bagaimana model menggabungkan informasi grid tetangga selama periode input. Bobot ini bukan peluang api menyebar.')
        ig = explanation[3] if explanation and explanation[:2] == (key, cell) else None
        data = spatial_relations(gat, X, forecast, node, ig)
        center = forecast.iloc[node]
        fig = go.Figure()
        for row in data.itertuples():
            if not row.is_self:
                fig.add_trace(go.Scatter(x=[center.lon_centre, row.lon_centre], y=[center.lat_centre, row.lat_centre], mode='lines', line=dict(width=1+12*row.attention, color='#999'), showlegend=False, hoverinfo='skip'))
        fig.add_trace(go.Scatter(x=data.lon_centre, y=data.lat_centre, mode='markers+text', text=data.cell_id, textposition='top center', marker=dict(size=16, color=data.probability, colorscale='YlOrRd', cmin=0, cmax=1, showscale=True), showlegend=False))
        fig.update_yaxes(scaleanchor='x', scaleratio=1, title='Lintang')
        fig.update_xaxes(title='Bujur')
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(data, hide_index=True)
        if ig is None:
            st.caption('Untuk menambahkan kontribusi spasial Integrated Gradients, hitung Faktor risiko pada grid yang sama terlebih dahulu.')
        downloads(data, 'spatial_relations', spatial=False)
