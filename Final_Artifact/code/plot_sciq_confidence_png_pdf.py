#!/usr/bin/env python3
"""Reproduce the original 'Mean confidence / hypothetical bet: SciQ — all methods'
figure, unchanged, and export it as PNG and PDF.

Run from the 447_demo2 project root, with the existing
plot_demo2_demo3_demo4.py in the same folder:

    python plot_sciq_confidence_png_pdf.py --results-dir results

All data loading, unified Structured Self-Report selection, method order,
bar colors, legend, typography, chart size, and axes are reused verbatim
from the original Demo 2/3/4 plotting script. Only this one chart is made.
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import plot_demo2_demo3_demo4 as original
except ImportError as exc:
    raise SystemExit(
        "Place this file next to plot_demo2_demo3_demo4.py in 447_demo2/."
    ) from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir', type=Path, default=Path('personas_original_results'))
    parser.add_argument('--output-dir', type=Path, default=None)
    args = parser.parse_args()

    root = args.results_dir.resolve()
    if not root.is_dir():
        parser.error(f'Results directory not found: {root}')

    output_dir = (
        args.output_dir.resolve() if args.output_dir is not None else
        root / 'demo4' / 'plots' / 'demo2_demo3_demo4_unified_structured'
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Reuse the EXACT same loading, model/question matching, and summary
    # calculation as the original all-methods SciQ confidence bar chart.
    demo23 = original.load_comparisons(root, allow_partial=False)
    combined = original.append_demo4(root, demo23)
    summary = original.summarize_all(combined)

    sciq = summary[summary.dataset == 'sciq']
    confidence_methods = [m for m in original.ALL_METHODS if m != 'p_true']
    basename = 'bar_confidence_by_model_sciq'

    # Uses the original plot function with the original parameters and
    # matplotlib style. The PDF contains vector bars and text.
    for extension in ('png', 'pdf'):
        path = output_dir / f'{basename}.{extension}'
        original.plot_group_bars(
            sciq, 'model', 'method', 'confidence',
            original.MODEL_KEYS, confidence_methods,
            path,
            'Mean confidence / hypothetical bet: SciQ — all methods',
            'Mean score (0–10)',
            (0, 10.5), False, True,
        )
        print(f'Saved: {path}')


if __name__ == '__main__':
    main()
