"""hub_core.py - 지하철 물류 허브 입지 선정 핵심 계산 (streamlit 없이도 실행·테스트 가능)

데이터 폴더(data/)에 필요한 파일 (영문 이름과 기존 한글 이름 둘 다 인식)
  subway_stations.csv  또는 subway_stations_expanded_좌표.csv
  subway_edges.csv     또는 subway_edges_expanded_역간소요시간.csv
  Seoul_Gu_Map.json (cp949), Total_People_2018.csv
  registered_population*.xlsx/.csv 또는 등록인구_월별*.xlsx/.csv (2026 인구, 없으면 2018만 사용)

가정: 환승 시간(기본 5분), 구 안 인구를 그 구의 역들에 균등 분배.
시간에는 승강장 대기·중간역 정차시간이 없다(dwell로 구간마다 가산 가능).
허브 -> 수요 역 방향의 이동시간만 본다.
"""
import collections
import fnmatch
import heapq
import itertools
import json
import math
import os
import unicodedata

import numpy as np
import pandas as pd

BORDER_KM = 0.1          # 거친 구 경계 때문에 경계 바로 밖에 찍힌 서울 역만 구제
BBOX_MARGIN_DEG = 0.003  # 구 경계 상자 여유(약 0.3km): 멀리 있는 구는 정밀 계산을 건너뛴다
MONTH_COL = {'07': 4, '08': 14, '09': 24}   # 등록인구 파일의 월별 '합계 소계' 열 (한국인 소계는 +3)
SEOUL_BOX = (37.40, 37.72, 126.75, 127.20)  # 지도에 그릴 노선 범위(위도 최소·최대, 경도 최소·최대)
LINE_COLORS = {1: '#0052A4', 2: '#00A84D', 3: '#EF7C1C', 4: '#00A5DE', 5: '#996CAC',
               6: '#CD7C2F', 7: '#747F00', 8: '#E6186C', 9: '#BDB092'}
POP_KINDS = ['2018', '2026.08', '2026.08 한국인만']
LANDMARKS = ['시청', '강남', '잠실']        # 기준선 비교용 대표 역(K개면 앞에서부터 K개)
RANDOM_SAMPLES = 2000                      # 기준선 비교용 무작위 조합 수
TRANSFERS = (3.0, 5.0, 10.0, 15.0)         # 환승 시간 민감도 분석 값(분)

FILE_PATTERNS = {
    'stations': ['subway_stations.csv', 'subway_stations_expanded_좌표.csv', 'subway_stations*.csv'],
    'edges': ['subway_edges.csv', 'subway_edges_expanded_역간소요시간.csv', 'subway_edges*.csv'],
    'geo': ['Seoul_Gu_Map.json', 'Seoul_Gu_Map*.json'],
    'pop2018': ['Total_People_2018.csv', 'Total_People_2018*.csv'],
    'registered': ['registered_population*.xlsx', 'registered_population*.csv',
                   '등록인구_월별*.xlsx', '등록인구_월별*.csv'],
}


def find_file(data_dir, patterns):
    """data_dir 안에서 patterns 순서대로 파일을 찾는다.
    한글 파일명의 유니코드 정규화(NFC/NFD) 차이로 못 찾는 일을 막기 위해 정규화해서 비교한다."""
    names = sorted(os.listdir(data_dir))
    for pat in patterns:
        pat_n = unicodedata.normalize('NFC', pat)
        for nm in names:
            if fnmatch.fnmatchcase(unicodedata.normalize('NFC', nm), pat_n):
                return os.path.join(data_dir, nm)
    return None


def to_int(v):
    """'1,234' 같은 문자열이나 1234.0 같은 실수도 정수로 바꾼다."""
    return int(float(str(v).replace(',', '')))


def seg_dist_km(p, a, b):
    kx, ky = 111.32 * math.cos(math.radians(p[0])), 110.57
    px, py, ax, ay, bx, by = p[1] * kx, p[0] * ky, a[0] * kx, a[1] * ky, b[0] * kx, b[1] * ky
    dx, dy = bx - ax, by - ay
    L = dx * dx + dy * dy
    t = 0 if L == 0 else max(0, min(1, ((px - ax) * dx + (py - ay) * dy) / L))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def in_ring(x, y, ring):
    """점-다각형 판정(ray casting)"""
    ins = False
    for i in range(len(ring)):
        x1, y1 = ring[i][:2]
        x2, y2 = ring[(i + 1) % len(ring)][:2]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            ins = not ins
    return ins


def dijkstra(g, sources):
    """방향 그래프 다익스트라. g: {노드: {이웃: 분}}"""
    d = {n: math.inf for n in g}
    pq = []
    for s in sources:
        d[s] = 0
        heapq.heappush(pq, (0, s))
    while pq:
        x, u = heapq.heappop(pq)
        if x > d[u]:
            continue
        for v, w in g[u].items():
            if x + w < d[v]:
                d[v] = x + w
                heapq.heappush(pq, (d[v], v))
    return d


class Core:
    def __init__(self, data_dir, pop_file=None):
        self.dir = data_dir
        self.warnings = []             # 화면에 보여줄 데이터 검증 경고
        self.pop_file = pop_file or find_file(data_dir, FILE_PATTERNS['registered'])

        self.S = pd.read_csv(self._need('stations'), encoding='utf-8-sig')
        self.E = pd.read_csv(self._need('edges'), encoding='utf-8-sig')
        self.name_of = {(int(r.호선), int(r.역코드)): r.통합역명 for r in self.S.itertuples()}
        self.node_xy = {(int(r.호선), int(r.역코드)): (r.위도, r.경도) for r in self.S.itertuples()}
        self.by = collections.defaultdict(list)
        for n, nm in self.name_of.items():
            self.by[nm].append(n)
        self.stations = sorted(self.by)
        xy = collections.defaultdict(list)
        for r in self.S.itertuples():
            xy[r.통합역명].append((r.위도, r.경도))
        self.coord = {nm: (sum(p[0] for p in v) / len(v), sum(p[1] for p in v) / len(v)) for nm, v in xy.items()}

        with open(self._need('geo'), encoding='cp949') as fh:
            self.geo = json.load(fh)
        self.gu = {}
        self._bbox = {}
        for f in self.geo['features']:
            geom = f['geometry']
            polys = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']
            name = f['properties']['SIG_KOR_NM']
            self.gu[name] = (int(f['properties']['SIG_CD']), polys)
            self._bbox[name] = [self._ring_bbox(poly[0]) for poly in polys]
        self.pop2018_file = self._need('pop2018')

        # 역 -> 구
        self.st_gu = {nm: self._which_gu(self.coord[nm]) for nm in self.stations}
        self.inside = [n for n in self.stations if self.st_gu[n]]
        self.gidx = collections.defaultdict(list)       # 구 -> 수요 노드 인덱스들
        for j, d in enumerate(self.inside):
            self.gidx[self.st_gu[d]].append(j)
        missing = [n for n in self.gu if n not in self.gidx]
        if missing:
            self._warn('역이 하나도 없는 구가 있어 그 구의 인구는 계산에서 빠집니다: ' + ', '.join(missing))
        self._cache = {}
        self.segments = self._line_segments()

    # ---------- 파일·경고 ----------
    def _need(self, key):
        path = find_file(self.dir, FILE_PATTERNS[key])
        if path is None:
            raise FileNotFoundError(f"'{FILE_PATTERNS[key][0]}' 파일을 찾지 못했습니다")
        return path

    def _warn(self, msg):
        if msg not in self.warnings:
            self.warnings.append(msg)

    # ---------- 전처리 ----------
    @staticmethod
    def _ring_bbox(ring):
        xs = [p[0] for p in ring]
        ys = [p[1] for p in ring]
        return min(xs), max(xs), min(ys), max(ys)

    def _which_gu(self, c):
        x, y = c[1], c[0]
        for n, (_, polys) in self.gu.items():
            for poly, (x0, x1, y0, y1) in zip(polys, self._bbox[n]):
                if not (x0 <= x <= x1 and y0 <= y <= y1):
                    continue
                if in_ring(x, y, poly[0]) and not any(in_ring(x, y, h) for h in poly[1:]):
                    return n
        best = (1e9, None)
        m = BBOX_MARGIN_DEG
        for n, (_, polys) in self.gu.items():
            for poly, (x0, x1, y0, y1) in zip(polys, self._bbox[n]):
                if not (x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m):
                    continue
                ring = poly[0]
                for i in range(len(ring)):
                    d = seg_dist_km(c, ring[i][:2], ring[(i + 1) % len(ring)][:2])
                    if d < best[0]:
                        best = (d, n)
        return best[1] if best[0] <= BORDER_KM else None

    def _line_segments(self):
        la0, la1, lo0, lo1 = SEOUL_BOX
        seen, segs = set(), []
        for r in self.E[self.E.구분 == '운행'].itertuples():
            a, b = (int(r.출발호선), int(r.출발역코드)), (int(r.도착호선), int(r.도착역코드))
            key = (int(r.출발호선), min(a[1], b[1]), max(a[1], b[1]))
            if key in seen:
                continue
            seen.add(key)
            (y1, x1), (y2, x2) = self.node_xy[a], self.node_xy[b]
            if la0 <= y1 <= la1 and lo0 <= x1 <= lo1 and la0 <= y2 <= la1 and lo0 <= x2 <= lo1:
                segs.append((y1, x1, y2, x2, int(r.출발호선)))
        return segs

    # ---------- 인구 ----------
    def pop_kinds(self):
        return POP_KINDS if self.pop_file else POP_KINDS[:1]

    def pop(self, kind):
        key = ('pop', kind)
        if key in self._cache:
            return self._cache[key]
        if kind == '2018':
            p = pd.read_csv(self.pop2018_file, encoding='utf-8-sig').set_index('Code')['Population']
            res = {n: to_int(p[c]) for n, (c, _) in self.gu.items()}
        else:
            pf = self.pop_file
            if pf is None:
                raise FileNotFoundError('등록인구 파일을 찾지 못했습니다')
            if pf.lower().endswith('xlsx'):
                try:
                    raw = pd.read_excel(pf, header=None, sheet_name='데이터')
                except ValueError:
                    raw = pd.read_excel(pf, header=None, sheet_name=0)
                raw = raw.iloc[3:].reset_index(drop=True)
            else:
                raw = pd.read_csv(pf, encoding='utf-8-sig', header=None, skiprows=3, thousands=',')
            col = MONTH_COL['08'] + (3 if '한국인' in kind else 0)
            rows = raw[(raw[2] == '소계') & (raw[1] != '소계')].set_index(1)
            res = {n: to_int(rows.loc[n, col]) for n in self.gu}
            # 검증: 구 소계의 합이 서울 합계와 맞는지
            try:
                total = to_int(raw[(raw[0] == '합계') & (raw[1] == '소계') & (raw[2] == '소계')][col].iloc[0])
                gap = abs(sum(res.values()) - total) / total
                if gap > 0.001:
                    self._warn(f'[{kind}] 구 소계의 합이 서울 합계와 {gap * 100:.1f}% 다릅니다. '
                               '인구 파일 오류 가능성이 있으니 다른 월 파일을 확인하세요.')
            except (IndexError, KeyError, ValueError, ZeroDivisionError):
                pass
        self._cache[key] = res
        return res

    # ---------- 그래프와 이동시간 행렬 ----------
    def graph(self, transfer=5.0, dwell=0.0):
        g = collections.defaultdict(dict)
        for n in self.name_of:
            g[n]
        for r in self.E.itertuples():
            u, v = (int(r.출발호선), int(r.출발역코드)), (int(r.도착호선), int(r.도착역코드))
            w = transfer if r.구분 == '환승' else (r.소요시간_초 + dwell) / 60
            g[u][v] = min(w, g[u].get(v, 1e9))
        return g

    def matrix(self, transfer=5.0, dwell=0.0):
        """A[i, j] = 후보(서울 안 역) i에서 수요 역 j까지 걸리는 분 (허브 -> 수요 방향)"""
        key = ('A', float(transfer), float(dwell))
        if key not in self._cache:
            g = self.graph(transfer, dwell)
            T = {s: dijkstra(g, self.by[s]) for s in self.inside}
            A = np.array([[min(T[s][x] for x in self.by[c]) for c in self.inside] for s in self.inside],
                         dtype=np.float32)
            n_inf = int(np.isinf(A).sum())
            if n_inf:
                self._warn(f'도달할 수 없는 역 쌍이 {n_inf}개 있어 결과가 왜곡될 수 있습니다. '
                           '노선·환승 데이터를 확인하세요.')
            self._cache[key] = A
        return self._cache[key]

    def _weights_from_pop(self, p):
        w = np.zeros(len(self.inside))
        for gname, js in self.gidx.items():
            for j in js:
                w[j] += p[gname] / len(js)
        return w / w.sum()

    def weights(self, kind):
        key = ('w', kind)
        if key not in self._cache:
            self._cache[key] = self._weights_from_pop(self.pop(kind))
        return self._cache[key]

    # ---------- 최적화 ----------
    @staticmethod
    def cost(A, w, S):
        return float((A[list(S)].min(axis=0) * w).sum())

    @staticmethod
    def cover(A, w, S, limit):
        return float(w[A[list(S)].min(axis=0) <= limit].sum() * 100)

    @staticmethod
    def _smallest(c, top):
        """c에서 값이 작은 순으로 top개의 위치(정렬은 보장하지 않음)"""
        m = min(top, len(c))
        if m <= 0:
            return []
        if len(c) > m:
            return np.argpartition(c, m - 1)[:m]
        return range(len(c))

    def optimize(self, A, w, K, fixed=None, top=1):
        """K<=3 모든 조합을 계산한다(전수 탐색). fixed가 있으면 그 후보를 반드시 포함한다.
        (비용, 후보 인덱스 튜플) 목록을 비용이 작은 순으로 top개 돌려준다.
        탐색은 float32로 빠르게 하고, 마지막에 float64로 비용을 다시 계산한다."""
        n = A.shape[0]
        w32 = np.asarray(w, dtype=np.float32)
        res = []
        if K == 1:
            c = A @ w32
            if fixed is not None:
                res = [(float(c[fixed]), (fixed,))]
            else:
                res = [(float(c[i]), (int(i),)) for i in self._smallest(c, top)]
        elif fixed is not None:
            # fixed를 먼저 넣어 두고 나머지 K-1개만 탐색한다(가지치기 전에 fixed 조건을 걸지 않는다).
            rest = [i for i in range(n) if i != fixed]
            B = np.minimum(A[fixed], A[rest])                 # (n-1, 수요 수)
            if K == 2:
                c = B @ w32
                res = [(float(c[o]), (fixed, rest[int(o)])) for o in self._smallest(c, top)]
            else:
                for a in range(len(rest) - 1):
                    c = np.minimum(B[a], B[a + 1:]) @ w32
                    for k in self._smallest(c, top):
                        res.append((float(c[k]), (fixed, rest[a], rest[a + 1 + int(k)])))
                    res = sorted(res)[:top]
        elif K == 2:
            for i in range(n - 1):
                c = np.minimum(A[i], A[i + 1:]) @ w32
                for k in self._smallest(c, top):
                    res.append((float(c[k]), (i, i + 1 + int(k))))
                res = sorted(res)[:top]
        else:
            for i in range(n - 2):
                for j in range(i + 1, n - 1):
                    c = np.minimum(np.minimum(A[i], A[j]), A[j + 1:]) @ w32
                    for k in self._smallest(c, top):
                        res.append((float(c[k]), (i, j, j + 1 + int(k))))
                res = sorted(res)[:max(top, 5)]
        out = sorted((self.cost(A, w, S), tuple(int(i) for i in S)) for _, S in res)
        return out[:top]

    def greedy(self, A, w, K):
        S = []
        for _ in range(K):
            S.append(min((c for c in range(len(self.inside)) if c not in S),
                         key=lambda c: self.cost(A, w, S + [c])))
        return S

    def _free_results(self, kind, transfer, dwell):
        key = ('free', kind, float(transfer), float(dwell))
        if key not in self._cache:
            A, w = self.matrix(transfer, dwell), self.weights(kind)
            self._cache[key] = {K: self.optimize(A, w, K, top=5 if K == 3 else 1) for K in (1, 2, 3)}
        return self._cache[key]

    def baseline(self, A, w, K, chosen_cost):
        """선택한 조합이 의미 있는지 보는 기준선: 대표 역(시청·강남·잠실 순) K개, 무작위 K개 평균"""
        names = self.inside
        idx = {c: i for i, c in enumerate(names)}
        rng = np.random.default_rng(0)
        costs = [self.cost(A, w, rng.choice(len(names), K, replace=False)) for _ in range(RANDOM_SAMPLES)]
        rand_avg = float(np.mean(costs))
        out = {'random_avg': rand_avg, 'random_gain_pct': (rand_avg - chosen_cost) / rand_avg * 100,
               'landmark_hubs': None, 'landmark_avg': None, 'landmark_gain_pct': None}
        lm = [s for s in LANDMARKS if s in idx]
        if len(lm) >= K:
            c = self.cost(A, w, [idx[s] for s in lm[:K]])
            out.update(landmark_hubs=lm[:K], landmark_avg=c, landmark_gain_pct=(c - chosen_cost) / c * 100)
        return out

    def solve(self, kind='2026.08', K=3, transfer=5.0, dwell=0.0, force=None, limit=30):
        """화면에 필요한 결과를 한 번에 계산한다."""
        A, w = self.matrix(transfer, dwell), self.weights(kind)
        free = self._free_results(kind, transfer, dwell)
        names = self.inside
        idx = {c: i for i, c in enumerate(names)}
        free_cost, free_S = free[K][0]
        if force:
            f = idx[force]
            chosen_cost, chosen = self.optimize(A, w, K, fixed=f)[0]
        else:
            chosen_cost, chosen = free_cost, free_S
        g_S = self.greedy(A, w, K)
        g_cost = self.cost(A, w, g_S)
        top5 = [([names[i] for i in S], c, (c - free[3][0][0]) / free[3][0][0] * 100) for c, S in free[3]]

        # 구별 담당 허브: 구 안 역들의 평균 이동시간이 가장 짧은 허브
        pop = self.pop(kind)
        rows, gu_hub = [], {}
        for gname, js in self.gidx.items():
            means = [float(np.mean([A[h, j] for j in js])) for h in chosen]
            hi = int(np.argmin(means))
            gu_hub[gname] = hi
            rows.append({'구': gname, '담당 허브': names[chosen[hi]], '인구': pop[gname],
                         '평균 이동시간(분)': round(means[hi], 1)})
        gu_table = pd.DataFrame(rows).sort_values('인구', ascending=False).reset_index(drop=True)
        return {
            'kind': kind, 'K': K, 'hubs': [names[i] for i in chosen], 'avg': chosen_cost,
            'cover': self.cover(A, w, chosen, limit), 'limit': limit,
            'greedy_hubs': [names[i] for i in g_S], 'greedy_avg': g_cost,
            'greedy_worse_pct': (g_cost - chosen_cost) / chosen_cost * 100,
            'free_hubs': [names[i] for i in free_S], 'free_avg': free_cost,
            'loss_pct': (chosen_cost - free_cost) / free_cost * 100 if force else 0.0,
            'curve': {k: free[k][0][0] for k in (1, 2, 3)},
            'curve_hubs': {k: [names[i] for i in free[k][0][1]] for k in (1, 2, 3)},
            'top5': top5, 'gu_table': gu_table, 'gu_hub': gu_hub,
            'baseline': self.baseline(A, w, K, chosen_cost),
            'single': ({'avg': self.cost(A, w, [idx[force]]), 'cover': self.cover(A, w, [idx[force]], limit)}
                       if force else None),
        }

    # ---------- 민감도 분석 ----------
    def transfer_sensitivity(self, kind, K, dwell, limit, transfers=TRANSFERS):
        """환승 시간을 바꿔 가며 무제약 최적 허브 조합이 어떻게 달라지는지 본다."""
        names = self.inside
        w = self.weights(kind)
        rows = []
        for t in transfers:
            A = self.matrix(t, dwell)
            c, S = self._free_results(kind, t, dwell)[K][0]
            rows.append({'transfer': float(t), 'hubs': [names[i] for i in S], 'avg': c,
                         'cover': self.cover(A, w, S, limit)})
        return rows

    def pop_sensitivity(self, kind, transfer, dwell, n_iter=20, spread=0.3, seed=0):
        """구별 인구를 ±spread 범위에서 무작위로 흔들어도 최적 조합이 유지되는지 본다."""
        A = self.matrix(transfer, dwell)
        names = self.inside
        free = self._free_results(kind, transfer, dwell)
        base = {K: free[K][0][1] for K in (1, 2, 3)}
        p0 = self.pop(kind)
        rng = np.random.default_rng(seed)
        keep = {1: 0, 2: 0, 3: 0}
        picked = collections.Counter()
        for _ in range(n_iter):
            w = self._weights_from_pop({g: v * rng.uniform(1 - spread, 1 + spread) for g, v in p0.items()})
            for K in (1, 2, 3):
                S = self.optimize(A, w, K)[0][1]
                keep[K] += int(set(S) == set(base[K]))
                if K == 3:
                    picked.update(names[i] for i in S)
        return {
            'n_iter': n_iter,
            'base': {K: [names[i] for i in base[K]] for K in base},
            'keep': {K: keep[K] / n_iter * 100 for K in keep},
            'picked': [(nm, cnt / n_iter * 100) for nm, cnt in picked.most_common(8)],
        }
