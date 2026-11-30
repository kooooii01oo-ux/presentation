"""지하철 물류 허브 입지 선정 - Streamlit 앱

실행:  pip install -r requirements.txt  →  streamlit run app.py
데이터: app.py 옆의 data/ 폴더(또는 환경변수 HUB_DATA_DIR)에 hub_core.py 설명의 파일을 둔다.
"""
import datetime
import os
import sqlite3
from contextlib import closing

import folium
import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

from hub_core import LINE_COLORS, Core

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get('HUB_DATA_DIR', os.path.join(HERE, 'data'))
DB_PATH = os.environ.get('HUB_DB', os.path.join(HERE, 'scenarios.db'))
HUB_COLORS = ['#e41a1c', '#377eb8', '#4daf4a']
LOG_COLUMNS = {'id': '번호', 'created': '저장 시각', 'pop': '인구 기준', 'K': '허브 수 K', 'force': '포함한 역',
               'limit_min': '커버 기준(분)', 'transfer': '환승(분)', 'dwell': '정차 가산(초)',
               'hubs': '허브', 'avg_min': '평균(분)', 'cover': '커버(%)'}

st.set_page_config(page_title='지하철 물류 허브 입지 선정', layout='wide')


@st.cache_resource(show_spinner='데이터를 불러오는 중...')
def get_core(data_dir):
    return Core(data_dir)


@st.cache_data(show_spinner='최적 허브를 계산하는 중...')
def run_solve(data_dir, kind, K, transfer, dwell, force, limit):
    return get_core(data_dir).solve(kind, K, transfer, dwell, force, limit)


@st.cache_data(show_spinner=False)
def run_transfer_sens(data_dir, kind, K, dwell, limit):
    return get_core(data_dir).transfer_sensitivity(kind, K, dwell, limit)


@st.cache_data(show_spinner=False)
def run_pop_sens(data_dir, kind, transfer, dwell, n_iter):
    return get_core(data_dir).pop_sensitivity(kind, transfer, dwell, n_iter=n_iter)


# ---------- 시나리오 저장(SQLite) ----------
def db_conn():
    con = sqlite3.connect(DB_PATH)
    con.execute('CREATE TABLE IF NOT EXISTS scenarios (id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, '
                'pop TEXT, K INTEGER, force TEXT, limit_min INTEGER, transfer REAL, dwell INTEGER, '
                'hubs TEXT, avg_min REAL, cover REAL)')
    return con


def save_scenario(res, force, transfer, dwell):
    """저장했으면 True, 바로 직전 기록과 같아서 건너뛰었으면 False"""
    new = (res['kind'], res['K'], force or '', res['limit'], float(transfer), int(dwell), ' + '.join(res['hubs']))
    with closing(db_conn()) as con, con:           # with con: 성공하면 commit, 예외면 rollback
        last = con.execute('SELECT pop, K, force, limit_min, transfer, dwell, hubs FROM scenarios '
                           'ORDER BY id DESC LIMIT 1').fetchone()
        if last == new:
            return False
        con.execute('INSERT INTO scenarios (created, pop, K, force, limit_min, transfer, dwell, hubs, avg_min, cover) '
                    'VALUES (?,?,?,?,?,?,?,?,?,?)',
                    (datetime.datetime.now().strftime('%Y-%m-%d %H:%M'), new[0], new[1], new[2], new[3],
                     new[4], new[5], new[6], round(res['avg'], 2), round(res['cover'], 1)))
    return True


def load_scenarios():
    with closing(db_conn()) as con:
        return pd.read_sql_query('SELECT * FROM scenarios ORDER BY id DESC', con)


def delete_scenarios(ids=None):
    """ids가 None이면 전체 삭제"""
    with closing(db_conn()) as con, con:
        if ids is None:
            con.execute('DELETE FROM scenarios')
        else:
            con.executemany('DELETE FROM scenarios WHERE id = ?', [(int(i),) for i in ids])


# ---------- 지도 ----------
def build_map(core, res, show_lines):
    m = folium.Map(location=[37.5665, 126.9780], zoom_start=11)
    pop = core.pop(res['kind'])
    feats = []
    for f in core.geo['features']:
        name = f['properties']['SIG_KOR_NM']
        hi = int(res['gu_hub'][name])
        props = dict(f['properties'])
        props.update({'hub_i': hi, 'hub_name': res['hubs'][hi], 'pop_text': f'{pop[name]:,}명'})
        feats.append({'type': 'Feature', 'properties': props, 'geometry': f['geometry']})
    folium.GeoJson(
        {'type': 'FeatureCollection', 'features': feats},
        style_function=lambda f: {'fillColor': HUB_COLORS[f['properties']['hub_i']], 'color': '#555555',
                                  'weight': 1, 'fillOpacity': 0.35},
        tooltip=folium.GeoJsonTooltip(fields=['SIG_KOR_NM', 'hub_name', 'pop_text'],
                                      aliases=['구', '담당 허브', '인구']),
    ).add_to(m)
    if show_lines:
        for y1, x1, y2, x2, line in core.segments:
            folium.PolyLine([(y1, x1), (y2, x2)], color=LINE_COLORS.get(line, '#888888'),
                            weight=2, opacity=0.6).add_to(m)
    for i, h in enumerate(res['hubs']):             # 구 색과 같은 색의 번호 마커
        html = (f'<div style="box-sizing:border-box;width:28px;height:28px;line-height:24px;border-radius:50%;'
                f'background:{HUB_COLORS[i]};border:2px solid #ffffff;box-shadow:0 0 4px rgba(0,0,0,0.6);'
                f'color:#ffffff;font-weight:700;font-size:14px;text-align:center;">{i + 1}</div>')
        folium.Marker(core.coord[h], tooltip=f'허브 {i + 1}: {h}',
                      icon=folium.DivIcon(html=html, icon_size=(28, 28), icon_anchor=(14, 14))).add_to(m)
    items = ''.join(
        f'<div><span style="display:inline-block;width:12px;height:12px;border-radius:50%;'
        f'background:{HUB_COLORS[i]};margin-right:6px;"></span>허브 {i + 1}: {h}</div>'
        for i, h in enumerate(res['hubs']))
    legend = ('<div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:#ffffff;color:#222222;'
              'padding:8px 12px;border:1px solid #888888;border-radius:6px;font-size:13px;line-height:1.6;">'
              f'<b>담당 허브</b>{items}</div>')
    m.get_root().html.add_child(folium.Element(legend))
    return m


def show_map(m):
    try:
        st_folium(m, height=560, use_container_width=True, returned_objects=[])
    except TypeError:                       # 구버전 streamlit-folium
        st_folium(m, height=560, width=900, returned_objects=[])


def summary_text(res, force):
    curve, K = res['curve'], res['K']
    s = (f"{res['kind']} 인구 기준으로 허브 {K}곳({' + '.join(res['hubs'])})을 두면 인구 가중 평균 이동시간은 "
         f"{res['avg']:.1f}분이고, 인구의 {res['cover']:.0f}%가 {res['limit']}분 안에 도달합니다.")
    if K > 1:
        gain = (curve[1] - curve[K]) / curve[1] * 100
        s += f" 허브를 1곳(평균 {curve[1]:.1f}분)에서 {K}곳(평균 {curve[K]:.1f}분)으로 늘리면 평균 이동시간이 {gain:.0f}% 줄어듭니다."
    if force:
        s += f" {force}을(를) 반드시 포함하는 부지 제약 때문에 무제약 최적보다 {res['loss_pct']:.1f}% 늘어납니다."
    s += f" 같은 수의 허브를 무작위로 두는 경우보다는 {res['baseline']['random_gain_pct']:.0f}% 짧습니다."
    return s


# ---------- 화면 ----------
st.title('지하철 물류 허브 입지 선정')
st.caption('서울 지하철 1~9호선 이동시간과 구별 인구로, 물류 허브를 어느 역에 두면 평균 이동시간이 가장 짧은지 계산합니다. '
           '허브는 역에 둔다고 단순화했고, 라스트마일·용량·운임은 다루지 않습니다.')

try:
    core = get_core(DATA_DIR)
except FileNotFoundError as e:
    st.error(f'데이터 파일을 찾지 못했습니다: {e}\n\n{DATA_DIR} 폴더에 필요한 파일이 있는지 확인하세요.')
    st.stop()
except Exception as e:                      # 열 이름·인코딩이 다른 경우 등
    st.error(f'데이터를 읽는 중 오류가 발생했습니다: {type(e).__name__}: {e}\n\n'
             '데이터 파일의 형식(열 이름, 인코딩)을 확인하세요.')
    st.stop()

data_note = ('데이터: 지하철 1~9호선 역간 소요시간(방향별), 서울 구 경계 지도, 구별 인구(2018, 등록인구 2026.08). '
             '구 안 인구는 그 구의 역들에 균등 분배합니다.')
if core.pop_file is None:
    data_note += ' (2026 등록인구 파일이 없어 2018 인구만 사용합니다.)'
st.caption(data_note)

sb = st.sidebar
sb.header('설정')
kinds = core.pop_kinds()
kind = sb.selectbox('인구 기준', kinds, index=min(1, len(kinds) - 1))
K = sb.radio('허브 수 K', [1, 2, 3], index=2, horizontal=True)
mode = sb.radio('후보 역 제한', ['제한 없음', '특정 역 포함'])
force = None
if mode == '특정 역 포함':
    station_lines = {name: sorted({line for line, _ in core.by[name]}) for name in core.inside}
    available_lines = sorted({line for lines in station_lines.values() for line in lines})
    line_col, search_col = sb.columns([1, 2])
    selected_line = line_col.selectbox(
        '호선', [None, *available_lines],
        format_func=lambda line: '전체' if line is None else f'{line}호선',
    )
    query = ''.join(search_col.text_input('역 이름 검색', placeholder='예: 가락').split()).removesuffix('역')
    names = [
        name for name, lines in station_lines.items()
        if (selected_line is None or selected_line in lines) and query in ''.join(name.split())
    ]
    labels = {name: f"{name} ({'·'.join(map(str, station_lines[name]))}호선)" for name in names}
    force = sb.selectbox(
        '포함할 역', names, index=None, placeholder='역을 선택하세요',
        format_func=labels.__getitem__, disabled=not names,
    )
    if not names:
        sb.warning('검색 결과가 없어요. 호선이나 검색어를 바꿔보세요.')

limit = sb.select_slider('커버 기준(분)', options=[20, 25, 30, 35, 40, 45], value=30)
transfer = sb.slider(
    '환승 1회당 추가 시간(분)', 3.0, 15.0, 5.0, 1.0,
    help='모든 환승에 동일하게 적용하는 모형의 가정값입니다.',
)
dwell = sb.selectbox('구간마다 정차 시간 가산(초)', [0, 30])
show_lines = sb.checkbox('지하철 노선 표시', value=True)

if mode == '특정 역 포함' and force is None:
    st.info('왼쪽 설정에서 포함할 역을 선택하면 추천 조합을 계산합니다.')
    st.stop()

try:
    res = run_solve(DATA_DIR, kind, K, float(transfer), int(dwell), force, int(limit))
except Exception as e:
    st.error(f'계산 중 오류가 발생했습니다: {type(e).__name__}: {e}\n\n'
             '인구 파일의 열 위치나 데이터 형식이 예상과 다른지 확인하세요.')
    st.stop()

for msg in core.warnings:                   # 데이터 검증 경고(인구 합계 불일치, 도달 불가 역 등)
    st.warning(msg)

chips = ' '.join(
    f'<span style="background:{HUB_COLORS[i]};color:#ffffff;padding:3px 12px;border-radius:14px;'
    f'font-weight:600;margin-right:4px;display:inline-block;">허브 {i + 1} · {h}</span>'
    for i, h in enumerate(res['hubs']))
st.markdown(chips, unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric('인구 가중 평균 이동시간', f"{res['avg']:.2f}분")
c2.metric(f"{res['limit']}분 이내 도달 인구", f"{res['cover']:.0f}%")
c3.metric(f"무작위 {res['K']}곳 대비", f"{res['baseline']['random_gain_pct']:.0f}% 짧음",
          help='같은 수의 허브를 서울 안 역에서 무작위로 2,000번 뽑았을 때의 평균 이동시간과 비교합니다.')
if force:
    c4.metric('무제약 최적 대비 손실', f"+{res['loss_pct']:.1f}%",
              help=f"무제약 최적: {' + '.join(res['free_hubs'])} ({res['free_avg']:.2f}분)")
else:
    c4.metric('그리디 이동시간 증가율', f"+{res['greedy_worse_pct']:.1f}%",
              help=f"전수 탐색 최적 조합 대비 인구 가중 평균 이동시간 증가율입니다. "
                   f"그리디 조합은 {' + '.join(res['greedy_hubs'])}이며 평균 {res['greedy_avg']:.2f}분입니다.")
st.info(summary_text(res, force))

tab_map, tab_cmp, tab_sens, tab_log = st.tabs(['지도', '비교·검증', '민감도', '시나리오 기록'])

with tab_map:
    show_map(build_map(core, res, show_lines))
    st.caption('구 색깔은 그 구에서 평균 이동시간이 가장 짧은 허브(담당 허브)를 뜻합니다. '
               '전체 평균은 역마다 가장 가까운 허브로 계산하므로, 구별 표의 평균과 약간 다를 수 있습니다. '
               '구 경계 지도의 한계로 일부 어긋날 수 있습니다.')
    st.dataframe(res['gu_table'], hide_index=True)
    st.download_button('구별 담당 허브 표 내려받기(CSV)', res['gu_table'].to_csv(index=False).encode('utf-8-sig'),
                       file_name='hub_gu_table.csv', mime='text/csv')

with tab_cmp:
    st.subheader('허브 수별 평균 이동시간 (무제약 최적)')
    curve = pd.DataFrame({'평균 이동시간(분)': [res['curve'][k] for k in (1, 2, 3)]},
                         index=[f'K={k}' for k in (1, 2, 3)])
    st.bar_chart(curve)
    st.table(pd.DataFrame({'허브 수 K': list(res['curve_hubs']),
                           '최적 허브': [' + '.join(v) for v in res['curve_hubs'].values()],
                           '평균(분)': [round(v, 2) for v in res['curve'].values()]}))

    st.subheader('K=3 상위 5개 조합 (근소한 차이 확인)')
    st.table(pd.DataFrame([{'조합': ' + '.join(a), '평균(분)': round(b, 2), '1위 대비(%)': round(p, 2)}
                           for a, b, p in res['top5']]))

    st.subheader('기준선 비교 (선택한 조합이 의미 있는가)')
    bl = res['baseline']
    base_rows = [{'비교 대상': '선택한 조합(현재 설정)', '허브': ' + '.join(res['hubs']),
                  '평균(분)': round(res['avg'], 2), '선택 조합이 더 짧은 정도(%)': '-'}]
    if bl['landmark_hubs']:
        base_rows.append({'비교 대상': '대표 역(시청·강남·잠실 순)', '허브': ' + '.join(bl['landmark_hubs']),
                          '평균(분)': round(bl['landmark_avg'], 2),
                          '선택 조합이 더 짧은 정도(%)': round(bl['landmark_gain_pct'], 1)})
    base_rows.append({'비교 대상': f"무작위 {res['K']}곳 평균(2,000회)", '허브': '-',
                      '평균(분)': round(bl['random_avg'], 2),
                      '선택 조합이 더 짧은 정도(%)': round(bl['random_gain_pct'], 1)})
    st.table(pd.DataFrame(base_rows))

    st.subheader('인구 기준 비교')
    rows = []
    with st.spinner('인구 기준별로 계산하는 중...'):
        for kk in kinds:
            r = run_solve(DATA_DIR, kk, K, float(transfer), int(dwell), force, int(limit))
            rows.append({'인구 기준': kk, '허브': ' + '.join(r['hubs']), '평균(분)': round(r['avg'], 2),
                         f"{limit}분 커버(%)": round(r['cover'])})
    st.table(pd.DataFrame(rows))
    if force:
        st.subheader('부지 제약 비교')
        st.write(f"{force} 포함 시 {' + '.join(res['hubs'])} ({res['avg']:.2f}분) ↔ 무제약 {' + '.join(res['free_hubs'])} "
                 f"({res['free_avg']:.2f}분): 평균 이동시간 +{res['loss_pct']:.1f}%")
        st.write(f"{force} 단독 허브: 평균 {res['single']['avg']:.2f}분, {limit}분 이내 도달 인구 {res['single']['cover']:.0f}%")

with tab_sens:
    st.subheader('환승 시간 민감도')
    st.caption(f'환승 시간을 3·5·10·15분으로 바꿨을 때 무제약 최적 허브({K}곳)가 달라지는지 봅니다. '
               f'현재 인구 기준({kind}), 정차 가산({dwell}초)은 그대로 둡니다. 처음 계산할 때는 시간이 조금 걸립니다.')
    key_t = (kind, K, int(dwell), int(limit))
    if st.button('환승 시간별 최적 허브 계산'):
        with st.spinner('환승 시간별로 계산하는 중...'):
            st.session_state['sens_transfer'] = (key_t, run_transfer_sens(DATA_DIR, kind, K, int(dwell), int(limit)))
    saved = st.session_state.get('sens_transfer')
    if saved and saved[0] == key_t:
        st.table(pd.DataFrame([{
            '환승 시간(분)': f"{r['transfer']:.0f}", '최적 허브': ' + '.join(r['hubs']),
            '평균(분)': round(r['avg'], 2), f"{limit}분 커버(%)": round(r['cover']),
            '현재 설정과 같은 조합': '✓' if set(r['hubs']) == set(res['free_hubs']) else '다름',
        } for r in saved[1]]))
        st.caption('조합이 자주 바뀌면 환승 가정에 민감한 결과이니, 발표에서는 "근소한 차이" 표와 함께 설명하세요.')
    elif saved:
        st.caption('설정이 바뀌었습니다. 버튼을 눌러 다시 계산하세요.')

    st.subheader('인구 ±30% 변동 시험')
    st.caption('구별 인구를 ±30% 범위에서 무작위로 바꿔 최적 조합이 얼마나 유지되는지 봅니다. '
               '반복 1회마다 K=1~3을 모두 전수 탐색하므로 몇 초씩 걸립니다.')
    n_iter = st.selectbox('반복 횟수', [10, 20, 30], index=0)
    key_p = (kind, float(transfer), int(dwell), n_iter)
    if st.button('인구 변동 시험 실행'):
        with st.spinner(f'인구를 {n_iter}번 바꿔 가며 계산하는 중...'):
            st.session_state['sens_pop'] = (key_p, run_pop_sens(DATA_DIR, kind, float(transfer), int(dwell), n_iter))
    saved_p = st.session_state.get('sens_pop')
    if saved_p and saved_p[0] == key_p:
        sp = saved_p[1]
        st.table(pd.DataFrame([{'허브 수 K': kn, '기준 조합': ' + '.join(sp['base'][kn]),
                                '같은 조합이 유지된 비율(%)': round(sp['keep'][kn])} for kn in (1, 2, 3)]))
        st.write('K=3에서 자주 뽑힌 역 (반복 중 선택된 비율, %)')
        st.bar_chart(pd.DataFrame({'선택 비율(%)': [round(v) for _, v in sp['picked']]},
                                  index=[nm for nm, _ in sp['picked']]))
    elif saved_p:
        st.caption('설정이 바뀌었습니다. 버튼을 눌러 다시 계산하세요.')

with tab_log:
    if st.button('현재 설정과 결과를 저장'):
        if save_scenario(res, force, transfer, dwell):
            st.success('저장했습니다.')
        else:
            st.info('같은 설정과 결과가 바로 직전에 이미 저장되어 있어요.')
    log = load_scenarios()
    if len(log):
        view = log.rename(columns=LOG_COLUMNS)
        view['포함한 역'] = view['포함한 역'].replace('', '없음')
        st.dataframe(view, hide_index=True)
        st.download_button('시나리오 기록 내려받기(CSV)', view.to_csv(index=False).encode('utf-8-sig'),
                           file_name='hub_scenarios.csv', mime='text/csv')
        with st.expander('기록 삭제'):
            ids = st.multiselect('삭제할 번호', [int(i) for i in log['id']])
            if st.button('선택한 기록 삭제', disabled=not ids):
                delete_scenarios(ids)
                st.rerun()
            confirm = st.checkbox('전체 기록을 삭제하는 것을 확인합니다')
            if st.button('전체 삭제', disabled=not confirm):
                delete_scenarios()
                st.rerun()
    else:
        st.info('저장된 시나리오가 없습니다.')
    st.caption('배포 환경에서는 로컬 SQLite 파일이 초기화될 수 있습니다. 영구 저장이 필요하면 neon 같은 클라우드 DB로 바꾸세요.')
