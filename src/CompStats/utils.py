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
from functools import wraps
try:
    USE_TQDM = True
    from tqdm import tqdm
except ImportError:
    USE_TQDM = False

#: Colour of the best system (Okabe-Ito blue), safe for colour vision deficiency.
BEST_COLOR = '#0072B2'
#: Colour of a system that is not significantly different from the best (Okabe-Ito orange).
EQUIVALENT_COLOR = '#E69F00'
#: Colour of a system that is significantly different from the best (black).
DIFFERENT_COLOR = '#000000'
#: Marker of the best system.
BEST_MARKER = 'o'
#: Marker of a system that is not significantly different from the best.
EQUIVALENT_MARKER = 's'
#: Marker of a system that is significantly different from the best.
DIFFERENT_MARKER = 'X'


def string_hue(data, hue, hue_order, palette):
    """Return ``(data, hue_order, palette)`` with the levels of ``hue`` as strings.

    Seaborn's ``catplot`` looks the legend handles up by the text of the
    label, so a boolean hue (as in the difference plots) with a boolean
    ``hue_order`` produces a legend without markers. This function converts the
    hue column of a copy of ``data``, the ``hue_order`` and, when it is a dict,
    the keys of the ``palette`` to strings, so the legend keeps the same labels
    (``False`` and ``True``) and draws the marker of each level.

    :param data: Long-format data frame that holds the hue column.
    :type data: pandas.DataFrame
    :param hue: Name of the hue column.
    :type hue: str
    :param hue_order: Order of the hue levels.
    :type hue_order: list
    :param palette: Palette; only a dict is converted, any other value is returned unchanged.
    :type palette: object
    :return: A copy of ``data``, the hue order and the palette.
    :rtype: tuple

    >>> import pandas as pd
    >>> from CompStats.utils import string_hue
    >>> df = pd.DataFrame({'Significant': [True, False]})
    >>> df, order, palette = string_hue(df, 'Significant', [False, True],
    ...                                 {False: 'orange', True: 'black'})
    >>> order, palette, list(df['Significant'])
    (['False', 'True'], {'False': 'orange', 'True': 'black'}, ['True', 'False'])
    """
    data = data.copy()
    data[hue] = data[hue].astype(str)
    if hue_order is not None:
        hue_order = [str(level) for level in hue_order]
    if isinstance(palette, dict):
        palette = {str(level): colour for level, colour in palette.items()}
    return data, hue_order, palette


def hue_style(styles, levels, palette=None, hue_order=None, markers=None):
    """Return ``(hue_order, palette, markers)`` for seaborn's ``catplot``.

    ``styles`` is a list of ``(level, colour, marker)`` tuples in legend
    order; ``levels`` are the values of the hue column present in the data.
    The legend lists only the present levels, in the order of ``styles``,
    and each level has its own colour and marker, so the plot can be read
    by people with colour vision deficiency and in greyscale.

    :param styles: Default ``(level, colour, marker)`` triples, in legend order.
    :type styles: list
    :param levels: Values of the hue column present in the data.
    :type levels: list
    :param palette: Palette given by the user (dict, list or seaborn palette name); returned unchanged when given.
    :type palette: object
    :param hue_order: Order of the hue levels given by the user; kept when given.
    :type hue_order: list
    :param markers: Markers given by the user; kept when given.
    :type markers: list
    :return: The hue order, the palette and the markers.
    :rtype: tuple

    >>> from CompStats.utils import hue_style, BEST_COLOR, BEST_MARKER
    >>> from CompStats.utils import DIFFERENT_COLOR, DIFFERENT_MARKER
    >>> styles = [('Best', BEST_COLOR, BEST_MARKER),
    ...           ('Different', DIFFERENT_COLOR, DIFFERENT_MARKER)]
    >>> hue_style(styles, ['Different', 'Best'])
    (['Best', 'Different'], {'Best': '#0072B2', 'Different': '#000000'}, ['o', 'X'])
    """
    present = set(levels)
    if hue_order is None:
        hue_order = [level for level, _, _ in styles if level in present]
    if palette is None:
        palette = {level: colour for level, colour, _ in styles}
    if markers is None:
        marker = {level: mark for level, _, mark in styles}
        markers = [marker.get(level, 'o') for level in hue_order]
    return hue_order, palette, markers


def progress_bar(arg, use_tqdm: bool = True, **kwargs):
    """Wrap `arg` in a ``tqdm.tqdm`` progress bar.

    Returns `arg` unchanged when tqdm is not installed or ``use_tqdm`` is
    `False`, so callers can iterate over the result the same way regardless of
    whether a progress bar is actually shown.

    :param arg: Iterable to wrap.
    :param use_tqdm: Whether to show the progress bar, default=True.
    :type use_tqdm: bool
    :param kwargs: Extra keyword arguments passed to ``tqdm.tqdm``.
    :return: `arg`, optionally wrapped in a ``tqdm.tqdm`` iterator.
    """
    if not USE_TQDM or not use_tqdm:
        return arg
    return tqdm(arg, **kwargs)


def metrics_docs(hy_name='y_pred', bib: bool = True):
    """Decorator that injects the shared :py:class:`~CompStats.interface.Perf`
    docstring into a :py:mod:`CompStats.metrics` wrapper (e.g.
    :py:func:`~CompStats.metrics.f1_score`).

    :param hy_name: Name used for the predictions parameter in the generated
        docstring (e.g. ``y_pred`` or ``y_score``, matching the wrapped
        :py:mod:`sklearn.metrics` function's own parameter name).
    :type hy_name: str
    :param bib: Whether the wrapped function's measure is score-type (bigger
        is better) or error-type (smaller is better); used only to describe
        the measure's direction in the generated docstring, matching the
        ``.BiB`` tag set on the wrapper's ``.measure`` factory.
    :type bib: bool
    """

    def perf_docs(func):
        """Decorator to Perf to write :py:class:`~sklearn.metrics` documentation"""

        direction = 'score-type (bigger is better)' if bib else 'error-type (smaller is better)'
        func.__doc__ = f""":py:class:`~CompStats.interface.Perf` with :py:func:`~sklearn.metrics.{func.__name__}` as a {direction} ``func``. The parameters not described can be found in :py:func:`~sklearn.metrics.{func.__name__}`.

    :param y_true: True measurement or could be a pandas.DataFrame where column label 'y' corresponds to the true measurement.
    :type y_true: numpy.ndarray or pandas.DataFrame
    :param {hy_name}: Predictions, the algorithms will be identified with alg-k where k=1 is the first argument included in ``{hy_name}``.
    :type {hy_name}: numpy.ndarray
    :param kwargs: Predictions, the algorithms will be identified using the keyword
    :type kwargs: numpy.ndarray
    :param num_samples: Number of bootstrap samples, default=500.
    :type num_samples: int
    :param n_jobs: Number of jobs to compute the statistic, default=-1 corresponding to use all threads.
    :type n_jobs: int
    :param use_tqdm: Whether to use tqdm.tqdm to visualize the progress, default=True
    :type use_tqdm: bool

    ``{func.__name__}.measure`` builds the tagged callable used internally as ``func``; call it directly (e.g. ``{func.__name__}.measure(...)``) to combine this metric with others into a single, multi-measure :py:class:`~CompStats.interface.Perf` -- see :py:class:`~CompStats.interface.Perf`'s class docstring for a worked example.

    """ + func.__doc__

        @wraps(func)
        def inner(*args, **kwargs):
            return func(*args, **kwargs)

        return inner
    return perf_docs


def dataframe(instance, value_name: str = 'Score',
              var_name: str = 'Performance',
              alg_legend: str = 'Algorithm',
              perf_names: list = None):
    """Melt a :py:class:`~CompStats.interface.Perf` or
    :py:class:`~CompStats.interface.Difference` instance's bootstrap samples into
    a long-format :py:class:`pandas.DataFrame`, ready for seaborn's ``catplot``
    (used by :py:meth:`~CompStats.interface.Perf.plot` and
    :py:meth:`~CompStats.interface.Difference.plot`).

    :param instance: Instance holding the bootstrap samples to melt.
    :type instance: CompStats.interface.Perf or CompStats.interface.Difference
    :param value_name: Column name for the statistic's value.
    :type value_name: str
    :param var_name: Column name identifying which measure a row belongs to,
        only used when `instance` holds more than one measure.
    :type var_name: str
    :param alg_legend: Column name identifying which algorithm a row belongs to.
    :type alg_legend: str
    :param perf_names: Display name for each measure, only used when `instance`
        holds more than one measure.
    :type perf_names: list
    :return: Long-format dataframe with one row per bootstrap sample.
    :rtype: pandas.DataFrame
    """
    import pandas as pd
    statistic = instance.statistic
    if not isinstance(statistic, dict):
        iter = instance.statistic_samples.keys()
    else:
        iter = statistic
    if isinstance(instance.best, str):
        calls = instance.statistic_samples.calls
        df = pd.DataFrame({k: calls[k]
                           for k in iter if k in calls})
        return df.melt(var_name=alg_legend,
                       value_name=value_name)
    df = pd.DataFrame()
    for key in iter:
        data = instance.statistic_samples[key]
        _df = pd.DataFrame(data,
                           columns=perf_names).melt(value_name=value_name,
                                                    var_name=var_name)
        _df[alg_legend] = key
        df = pd.concat((df, _df))
    return df
