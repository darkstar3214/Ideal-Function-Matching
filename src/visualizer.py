"""Bokeh visualizations for training data, chosen ideal functions, and
mapped test-data results.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from bokeh.io import output_file, save
from bokeh.layouts import column, gridplot
from bokeh.models import ColumnDataSource, HoverTool, Legend
from bokeh.palettes import Category10
from bokeh.plotting import figure

from selector import SelectionResult


class Visualizer:
    """Builds an interactive HTML report visualizing the whole pipeline.

    The report contains:

    1. One panel per chosen ideal function, showing the training points it
       was matched to, the ideal function curve itself, and the training
       tolerance band (max_deviation * sqrt(2)) used for test mapping.
    2. A combined panel showing the test points, colour-coded by which
       ideal function they were assigned to (grey = unassigned), overlaid
       on the four ideal-function curves.
    3. A deviation plot showing the |delta_y| of every assigned test point,
       to give a quick visual sense of match quality.
    """

    def __init__(self, output_path: str | Path = "visualization.html") -> None:
        self.output_path = Path(output_path)

    def build_report(
        self,
        train_df: pd.DataFrame,
        ideal_df: pd.DataFrame,
        selections: list[SelectionResult],
        test_results: pd.DataFrame,
    ) -> Path:
        """Assemble and save the full HTML visualization report.

        Parameters
        ----------
        train_df, ideal_df:
            The full training and ideal-function datasets.
        selections:
            The four :class:`~selector.SelectionResult` objects chosen by
            :class:`selector.IdealFunctionSelector`.
        test_results:
            Output of :meth:`mapper.TestDataMapper.map_test_data`.

        Returns
        -------
        pathlib.Path
            Path to the saved HTML file.
        """
        output_file(self.output_path, title="Ideal Function Matching Report")

        colors = Category10[10]
        per_function_plots = [
            self._plot_training_vs_ideal(train_df, ideal_df, sel, colors[i])
            for i, sel in enumerate(selections)
        ]
        combined_plot = self._plot_test_assignments(ideal_df, selections, test_results, colors)
        deviation_plot = self._plot_deviations(test_results)

        layout = column(
            gridplot(per_function_plots, ncols=2),
            combined_plot,
            deviation_plot,
        )
        save(layout)
        return self.output_path

    @staticmethod
    def _plot_training_vs_ideal(
        train_df: pd.DataFrame,
        ideal_df: pd.DataFrame,
        selection: SelectionResult,
        color: str,
    ):
        """One panel: training scatter + chosen ideal curve + tolerance band."""
        p = figure(
            title=(
                f"Training {selection.training_column} -> "
                f"Ideal {selection.ideal_column} "
                f"(max dev = {selection.max_deviation:.3f})"
            ),
            width=480,
            height=320,
            x_axis_label="x",
            y_axis_label="y",
        )
        p.scatter(
            train_df["x"],
            train_df[selection.training_column],
            size=4,
            color=color,
            alpha=0.6,
            legend_label="training data",
        )
        p.line(
            ideal_df["x"],
            ideal_df[selection.ideal_column],
            line_width=2,
            color="black",
            legend_label="ideal function",
        )
        band = selection.max_deviation * 2**0.5
        p.varea(
            x=ideal_df["x"],
            y1=ideal_df[selection.ideal_column] - band,
            y2=ideal_df[selection.ideal_column] + band,
            fill_alpha=0.1,
            fill_color="black",
            legend_label="+/- tolerance",
        )
        p.legend.label_text_font_size = "8pt"
        p.legend.background_fill_alpha = 0.5
        return p

    @staticmethod
    def _plot_test_assignments(
        ideal_df: pd.DataFrame,
        selections: list[SelectionResult],
        test_results: pd.DataFrame,
        colors,
    ):
        """One panel: all test points colour-coded by assigned ideal function."""
        p = figure(
            title="Test data mapped to chosen ideal functions",
            width=980,
            height=420,
            x_axis_label="x",
            y_axis_label="y",
        )

        for i, selection in enumerate(selections):
            p.line(
                ideal_df["x"],
                ideal_df[selection.ideal_column],
                line_width=2,
                color=colors[i],
                legend_label=f"ideal {selection.ideal_column}",
            )

        color_map = {sel.ideal_column: colors[i] for i, sel in enumerate(selections)}
        assigned = test_results.dropna(subset=["ideal_func"])
        unassigned = test_results[test_results["ideal_func"].isna()]

        if not assigned.empty:
            source = ColumnDataSource(
                {
                    "x": assigned["x"],
                    "y": assigned["y"],
                    "delta_y": assigned["delta_y"],
                    "ideal_func": assigned["ideal_func"],
                    "color": assigned["ideal_func"].map(color_map),
                }
            )
            renderer = p.scatter(
                "x",
                "y",
                size=7,
                color="color",
                alpha=0.8,
                source=source,
                legend_label="assigned test point",
            )
            p.add_tools(
                HoverTool(
                    renderers=[renderer],
                    tooltips=[
                        ("x", "@x"),
                        ("y", "@y"),
                        ("assigned to", "@ideal_func"),
                        ("deviation", "@delta_y"),
                    ],
                )
            )

        if not unassigned.empty:
            p.scatter(
                unassigned["x"],
                unassigned["y"],
                size=6,
                color="lightgray",
                alpha=0.6,
                marker="x",
                legend_label="unassigned",
            )

        p.legend.label_text_font_size = "8pt"
        p.legend.click_policy = "hide"
        return p

    @staticmethod
    def _plot_deviations(test_results: pd.DataFrame):
        """One panel: bar-style scatter of |delta_y| for every assigned point."""
        assigned = test_results.dropna(subset=["delta_y"]).reset_index(drop=True)
        p = figure(
            title="Deviation of assigned test points from their ideal function",
            width=980,
            height=300,
            x_axis_label="x",
            y_axis_label="|delta_y|",
        )
        if not assigned.empty:
            p.vbar(
                x=assigned["x"],
                top=assigned["delta_y"].abs(),
                width=0.05,
                color="firebrick",
                alpha=0.7,
            )
        return p
