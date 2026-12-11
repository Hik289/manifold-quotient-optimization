# Archive

Code kept for transparency. Nothing in this folder is needed to reproduce the paper, and no result reported in the paper comes from it.

| Path | Contents |
|:--|:--|
| [`numpy_prototype/`](numpy_prototype) | NumPy prototype written while the method was developed: early mechanism studies, ablations, a depth-L chain, and unit tests of the geometric operators. The experiments in the paper use the PyTorch implementation in [`experiments/full_proposal/`](../experiments/full_proposal). |
| [`numpy_prototype/diagnostics/`](numpy_prototype/diagnostics) | Early validation of the geometric diagnostics, such as the vertical energy and the balance error. |
| [`plot_overleaf_core_figures.py`](plot_overleaf_core_figures.py) | Plotting script of an earlier draft, superseded by [`figure_code/plot_icml_figures.py`](../figure_code/plot_icml_figures.py). |

The unit tests of the prototype still run:

```bash
python -m pytest archive/numpy_prototype/tests -q
```
