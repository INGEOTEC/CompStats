# Changelog

Releases before 0.3.0 are described in the GitHub releases of the repository.

## 0.3.0

- The source code moved to the `src/` layout (`src/CompStats/`). The import name and the public API do not change (#60).
- `README.md` and `LICENSE.txt` are available next to `README.rst` and `LICENSE` (#57).
- The plots of `Perf` and `Difference` use colours that are safe for colour vision deficiency (#61). The best system is a blue (`#0072B2`) circle, a system that is not significantly different from the best is an orange (`#E69F00`) square, and a significantly different system is a black (`#000000`) cross. Each category has its own marker, so the figures can also be read in greyscale, and the legend has a fixed order. Therefore, the default appearance of the figures changes, which is why this is a minor release.
- `Difference.plot()` has a new `palette` parameter, and `plot_difference` and `plot_difference2` no longer ignore a palette given by the user (#61).
- The examples of the SoftwareX article, with their outputs, are in the pages "scikit-learn Users", "Competition Organizers" and "Multiple Testing" of the user site, which the README links (#62).
