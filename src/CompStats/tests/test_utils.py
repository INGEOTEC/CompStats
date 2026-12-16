# Copyright 2026 Sergio Nava Muñoz and Mario Graff Guerrero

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
import seaborn as sns
from matplotlib.colors import to_rgb
from CompStats.utils import (hue_style, string_hue, BEST_COLOR, EQUIVALENT_COLOR,
                             DIFFERENT_COLOR, BEST_MARKER,
                             EQUIVALENT_MARKER, DIFFERENT_MARKER)


# Machado, Oliveira and Fernandes (2009), severity 1.0.
MACHADO = {
    'protanopia': np.array([[0.152286, 1.052583, -0.204868],
                            [0.114503, 0.786281, 0.099216],
                            [-0.003882, -0.048116, 1.051998]]),
    'deuteranopia': np.array([[0.367322, 0.860646, -0.227968],
                              [0.280085, 0.672501, 0.047413],
                              [-0.011820, 0.042940, 0.968881]]),
    'tritanopia': np.array([[1.255528, -0.076749, -0.178779],
                            [-0.078411, 0.930809, 0.147602],
                            [0.004733, 0.691367, 0.303900]]),
}

STYLES = [('Best', BEST_COLOR, BEST_MARKER),
          ('Equivalent', EQUIVALENT_COLOR, EQUIVALENT_MARKER),
          ('Different', DIFFERENT_COLOR, DIFFERENT_MARKER)]


def _to_linear(c):
    c = np.asarray(c)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def simulate(colour, deficiency):
    """Colour as seen with the colour vision deficiency"""
    return _to_srgb(MACHADO[deficiency] @ _to_linear(to_rgb(colour)))


def min_distance(colours, deficiency):
    """Minimum pairwise distance between the simulated colours"""
    seen = [simulate(c, deficiency) for c in colours]
    return min(np.linalg.norm(seen[i] - seen[j])
               for i in range(len(seen)) for j in range(i + 1, len(seen)))


def test_hue_style_defaults_and_order():
    """Test hue_style default order, palette and markers"""
    hue_order, palette, markers = hue_style(
        STYLES, ['Different', 'Best', 'Equivalent', 'Best'])
    assert hue_order == ['Best', 'Equivalent', 'Different']
    assert palette == {'Best': BEST_COLOR, 'Equivalent': EQUIVALENT_COLOR,
                       'Different': DIFFERENT_COLOR}
    assert markers == ['o', 's', 'X']
    # a missing level is dropped from the order and from the markers
    hue_order, _, markers = hue_style(STYLES, ['Different', 'Best'])
    assert hue_order == ['Best', 'Different']
    assert markers == ['o', 'X']
    # numpy booleans are matched too
    styles = [(False, EQUIVALENT_COLOR, EQUIVALENT_MARKER),
              (True, DIFFERENT_COLOR, DIFFERENT_MARKER)]
    hue_order, _, markers = hue_style(styles, np.array([True, False]))
    assert hue_order == [False, True]
    assert markers == ['s', 'X']


def test_hue_style_overrides():
    """Test hue_style keeps what the user gives"""
    palette = {'Best': '#ff0000'}
    hue_order, pal, markers = hue_style(STYLES, ['Best', 'Different'],
                                        palette=palette,
                                        hue_order=['Different', 'Best'],
                                        markers=['v', '^'])
    assert pal is palette
    assert hue_order == ['Different', 'Best']
    assert markers == ['v', '^']
    # markers follow the given hue_order, and unknown levels use a circle
    _, _, markers = hue_style(STYLES, ['Best', 'Different'],
                              hue_order=['Different', 'Other', 'Best'])
    assert markers == ['X', 'o', 'o']
    _, pal, _ = hue_style(STYLES, ['Best'], palette='dark')
    assert pal == 'dark'


def test_default_colours_are_cvd_safe():
    """Test the default colours stay distinguishable under CVD"""
    new = [BEST_COLOR, EQUIVALENT_COLOR, DIFFERENT_COLOR]
    pal = sns.color_palette("Paired")
    old = [pal[1], pal[3], pal[5]]
    for deficiency in MACHADO:
        assert min_distance(new, deficiency) > 0.4
        assert min_distance(old, deficiency) < 0.4


def test_string_hue():
    """Test string_hue converts a boolean hue to strings and keeps the input"""
    import pandas as pd
    df = pd.DataFrame({'Significant': [True, False, True]})
    out, hue_order, palette = string_hue(df, 'Significant', [False, True],
                                         {False: '#e69f00', True: '#000000'})
    assert list(out['Significant']) == ['True', 'False', 'True']
    assert df['Significant'].dtype == bool
    assert hue_order == ['False', 'True']
    assert palette == {'False': '#e69f00', 'True': '#000000'}
    _, hue_order, palette = string_hue(df, 'Significant', None, 'dark')
    assert hue_order is None and palette == 'dark'
