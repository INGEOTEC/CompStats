# Copyright 2024 Sergio Nava Muñoz and Mario Graff Guerrero

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import numpy as np
import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, mean_absolute_error
import seaborn as sns
from CompStats import performance, plot_performance, difference, plot_difference, all_differences
from CompStats import performance_multiple_metrics, plot_performance2
from CompStats import difference_multiple, plot_scatter_matrix, all_differences_multiple, plot_performance_multiple
from CompStats import plot_difference2, plot_difference_multiple


DATA = os.path.join(os.path.dirname(__file__), 'data.csv')


def test_performance():
    """Test performance"""
    df = pd.read_csv(DATA)
    perf = performance(df, score=lambda y, hy: f1_score(y, hy, average='weighted'))
    assert 'BoW' in perf.calls
    assert 'y' not in perf.calls
    assert perf.n_jobs == -1


def test_plot_performance():
    """Test plot_performance"""
    df = pd.read_csv(DATA)
    perf = performance(df, n_jobs=1,
                       score=lambda y, hy: f1_score(y, hy, average='weighted'))
    ins = plot_performance(perf)
    assert isinstance(ins, sns.FacetGrid)


def test_difference():
    """Test difference"""
    df = pd.read_csv(DATA)
    perf = performance(df, score=lambda y, hy: f1_score(y, hy, average='weighted'))
    res = difference(perf)
    assert 'INGEOTEC' not in res.calls
    assert res.info['best'] == 'INGEOTEC'
    ins = plot_difference(res)
    assert isinstance(ins, sns.FacetGrid)


def test_plot_difference_palette():
    """Test plot_difference colour-blind-safe style and user palette"""
    from matplotlib.colors import to_hex
    df = pd.read_csv(DATA)
    perf = performance(df, score=lambda y, hy: f1_score(y, hy, average='weighted'))
    res = difference(perf)

    def colours(f_grid):
        return {to_hex(line.get_color()) for ax in f_grid.axes.flat
                for line in ax.lines
                if line.get_marker() not in (None, 'None', '')}

    f_grid = plot_difference(res)
    assert colours(f_grid) <= {'#e69f00', '#000000'}
    # review fix (issue #61): the legend draws a marker for each level
    handles = f_grid.legend.legend_handles
    assert [h.get_marker() for h in handles] in (['s', 'X'], ['X'], ['s'])
    # regression: a palette given by the user was overwritten
    pal = {False: '#00ff00', True: '#0000ff'}
    assert colours(plot_difference(res, palette=pal)) <= {'#00ff00', '#0000ff'}
    pal = {False: '#00ff00', True: '#0000ff'}
    f_grid = plot_difference(res, palette=pal, markers=['v', '^'],
                             hue_order=[False, True])
    assert f_grid is not None


def test_plot_difference2_palette_all_significant():
    """Test plot_difference2 keeps the user palette when no interval has zero"""
    from matplotlib.colors import to_hex
    rng = np.random.default_rng(0)
    diff = {'diff': {'a': rng.normal(1, 0.1, 100),
                     'b': rng.normal(2, 0.1, 100)},
            'CI': {'a': (0.8, 1.2), 'b': (1.8, 2.2)},
            'best': 'c'}
    f_grid = plot_difference2(diff, palette={False: '#00ff00',
                                             True: '#0000ff'})
    colours = {to_hex(line.get_color()) for ax in f_grid.axes.flat
               for line in ax.lines
               if line.get_marker() not in (None, 'None', '')}
    assert colours == {'#0000ff'}
    f_grid = plot_difference2(diff)
    assert [h.get_marker() for h in f_grid.legend.legend_handles] == ['X']


def test_all_differences():
    """Test all_differences"""
    df = pd.read_csv(DATA)
    perf = performance(df, score=lambda y, hy: f1_score(y, hy, average='weighted'))
    resa = all_differences(perf)
    assert 'INGEOTEC - BoW' in resa.calls


def test_performance_multiple_metrics():
    """Test performance_multiple_metrics"""
    df = pd.read_csv(DATA)
    metrics = [
        {"func": accuracy_score, 'BiB': True},
        {"func": f1_score, "args": {"average": "macro"}, 'BiB': True},
        {"func": precision_score, "args": {"average": "macro"}, 'BiB': True},
        {"func": mean_absolute_error, 'BiB': False}
    ]
    perf = performance_multiple_metrics(df, "y", metrics)
    plot_performance_multiple(perf)
    assert 'accuracy_score' in perf['samples']
    assert 'y' not in perf['samples']['accuracy_score']
    assert 'INGEOTEC' in perf['samples']['accuracy_score']


def test_difference_multiple():
    """Test difference_multiple"""
    df = pd.read_csv(DATA)
    metrics = [
        {"func": accuracy_score, 'BiB': True},
        {"func": f1_score, "args": {"average": "macro"}, 'BiB': True},
        {"func": precision_score, "args": {"average": "macro"}, 'BiB': True},
        {"func": mean_absolute_error, 'BiB': False}
    ]
    perf = performance_multiple_metrics(df, "y", metrics)
    diff = difference_multiple(perf)
    plot_difference_multiple(diff)
    assert diff['winner']['accuracy_score']['best'] == 'BoW'
    assert 'BoW' not in diff['winner']['accuracy_score']['diff'].keys()
    # assert isinstance(ins, sns.FacetGrid)


def test_difference_summary():
    """Test difference_summary"""
    df = pd.read_csv(DATA)
    metrics = [
        {"func": accuracy_score, 'BiB': True},
        {"func": f1_score, "args": {"average": "macro"}, 'BiB': True},
        {"func": precision_score, "args": {"average": "macro"}, 'BiB': True},
        {"func": mean_absolute_error, 'BiB': False}
    ]
    perf = performance_multiple_metrics(df, "y", metrics)
    diff = difference_multiple(perf)
    all_dif = all_differences_multiple(diff)
    assert diff['winner']['accuracy_score']['best'] == 'BoW'
    assert 'BoW' not in diff['winner']['accuracy_score']['diff'].keys()
    assert all_dif['all']['accuracy_score']['none'] == 6
