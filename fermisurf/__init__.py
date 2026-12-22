"""fermisurf: first-principles Fermi surfaces and Fermi-surface descriptors.

Reads VASP ``vasprun.xml`` files (or SlakoNet tight-binding models),
Fourier-interpolates the bands near the Fermi level with BoltzTraP2,
extracts every Fermi sheet inside the first Brillouin zone and computes
the density of states, plasma energy, Fermi velocity, electron/hole
character, de Haas-van Alphen orbits and sheet topology. This is the code
behind the FermisurfDB database (https://atomgpt.org/fermisurf).
"""

__version__ = "0.1.0"


def analyze(*args, **kwargs):
    """Shortcut for :func:`fermisurf.analysis.analyze`."""
    from fermisurf.analysis import analyze as _analyze

    return _analyze(*args, **kwargs)


def __getattr__(name):
    # plotly-based helpers, imported lazily (plotly is optional)
    if name in ("fermi_surface_figure", "save", "reciprocal_matrix"):
        from fermisurf import isosurface

        return getattr(isosurface, name)
    raise AttributeError(name)


__all__ = ["analyze", "__version__"]
