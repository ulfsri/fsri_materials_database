# Heat flow meter pdf data processing script
#   by: ULRI's Fire Safety Research Institute
#   Questions? Submit them here: https://github.com/ulfsri/fsri_materials_database/issues

# ***************************** Usage Notes *************************** #
# - Script outputs as a function of temperature                         #
#   -  PDF Graphs dir: /03_Charts/{Material}/HFM                       #
#      Graphs: Wet and Dry Thermal Conductivity and Heat Capacity       #
#                                                                       #
#      CSV Tables dir: /01_Data/{Material}/HFM                         #
#      Tables: Wet and Dry Thermal Conductivity and Heat Capacity       #
# ********************************************************************* #

# --------------- #
# Import Packages #
# --------------- #
from incremental_plots import legacy_plots

plots = legacy_plots(__file__, "HFM", dependencies=["hfm_data.py", "material_plots.py"])

import math
import os

import matplotlib.pyplot as plt
import numpy as np

from hfm_data import series, summarize

label_size = 20
tick_size = 18
line_width = 2
legend_font = 10
fig_width = 10
fig_height = 6

def create_1plot_fig():
    # Define figure for the plot
    fig, ax1 = plt.subplots(figsize=(fig_width, fig_height))
    #plt.subplots_adjust(left=0.08, bottom=0.3, right=0.92, top=0.95)

    # Reset values for x & y limits
    x_min, x_max, y_min, y_max = 0, 0, 0, 0

    return(fig, ax1, x_min, x_max, y_min, y_max)

def plot_mean_data(df):
    y_min, y_max = math.inf, -math.inf
    for label, color, mean, sd in series(df):
        spread = 2 * sd
        ax1.plot(mean.index, mean, color=color, ls='', marker='o', mew=1.0, mec='k', ms=5, label=label)
        if spread.notna().any():
            ax1.errorbar(mean.index, mean, yerr=spread, ls='', capsize=5, elinewidth=1.0, capthick=1.0, ecolor='k')
        y_max = max(y_max, (mean + spread.fillna(0)).max())
        y_min = min(y_min, (mean - spread.fillna(0)).min())

    x_max = df.index.max()
    x_min = df.index.min()
    return(y_min, y_max, x_min, x_max)

def format_and_save_plot(xlims, ylims, file_loc):
    # Set tick parameters
    ax1.tick_params(labelsize=tick_size, length=8, width=0.75, direction = 'inout')

    # Scale axes limits & labels
    ax1.set_ylim(bottom=ylims[0], top=ylims[1])
    ax1.set_xlim(left=xlims[0], right=xlims[1])
    ax1.set_xlabel('Temperature (C)', fontsize=label_size)

    ax1.set_position([0.15, 0.3, 0.77, 0.65])

    if file_loc.split('.')[-2].split('_')[-1] == 'Conductivity':
        y_range_array = np.arange(ylims[0], ylims[1] + 0.05, 0.05)
        ax1.set_ylabel('Thermal Conductivity (W/mK)', fontsize=label_size)
    else:
        y_range_array = np.arange(ylims[0], ylims[1] + 100, 100)
        ax1.set_ylabel('Specific Heat (J/kgK)', fontsize=label_size)

    yticks_list = list(y_range_array)

    x_range_array = np.arange(xlims[0], xlims[1] + 5, 5)
    xticks_list = list(x_range_array)

    ax1.set_yticks(yticks_list)
    ax1.set_xticks(xticks_list)

    ax2 = ax1.secondary_yaxis('right')
    ax2.tick_params(axis='y', direction='in', length = 4)
    ax2.set_yticks(yticks_list)
    empty_labels = ['']*len(yticks_list)
    ax2.set_yticklabels(empty_labels)

    ax3 = ax1.secondary_xaxis('top')
    ax3.tick_params(axis='x', direction='in', length = 4)
    ax3.set_xticks(xticks_list)
    empty_labels = ['']*len(xticks_list)
    ax3.set_xticklabels(empty_labels)

    short_sha = plots.version

    ax1.text(1, 1,'Repository Version: ' + short_sha,
         horizontalalignment='right',
         verticalalignment='bottom',
         transform = ax1.transAxes)

    # Add legend
    handles1, labels1 = ax1.get_legend_handles_labels()

    plt.legend(handles1, labels1, loc='upper center', bbox_to_anchor=(0.5, -0.23),
               fontsize=10 if len(labels1) > 2 else 16, handlelength=2, frameon=True, framealpha=1.0, ncol=2)

    # Clean up whitespace padding
    #fig.tight_layout()

    # Save plot to file
    plt.savefig(file_loc, bbox_inches='tight' if len(labels1) > 2 else None)
    plt.clf()
    plt.close()

    # print()

save_dir = '../03_Charts/'

for job in plots.jobs:
    material = job.material
    summary = summarize(job, html=False)
    if summary.empty:
        continue
    conductivity = job.variant == "conductivity"
    quantity = 'Thermal_Conductivity' if conductivity else 'Specific_Heat'
    print(material, quantity.replace('_', ' '))
    fig, ax1, x_min, x_max, y_min, y_max = create_1plot_fig()
    ymin, ymax, xmin, xmax = plot_mean_data(summary)
    step = 0.05 if conductivity else 100
    ylims = [step * (math.floor(max(ymin, y_min) / step) - 1), step * (math.ceil(max(ymax, y_max) / step) + 1)]
    xlims = [5 * (math.floor(max(xmin, x_min) / 5) - 1), 5 * (math.ceil(max(xmax, x_max) / 5) + 1)]
    plot_dir = f'{save_dir}{material}/HFM/'
    os.makedirs(plot_dir, exist_ok=True)
    format_and_save_plot(xlims, ylims, job.output(f'{plot_dir}{material}_{quantity}.pdf'))
    job.complete()
