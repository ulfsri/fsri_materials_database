# Heat flow meter html data processing script
#   by: ULRI's Fire Safety Research Institute
#   Questions? Submit them here: https://github.com/ulfsri/fsri_materials_database/issues

# ***************************** Usage Notes *************************** #
# - Script outputs as a function of temperature                         #
#   -  HTML Graphs dir: /03_Charts/{Material}/HFM                       #
#      Graphs: Wet and Dry Thermal Conductivity and Heat Capacity       #
#                                                                       #
#      HTML Tables dir: /01_Data/{Material}/HFM                         #
#      Tables: Wet and Dry Thermal Conductivity and Heat Capacity       #
# ********************************************************************* #

# --------------- #
# Import Packages #
# --------------- #
from incremental_plots import legacy_plots

plots = legacy_plots(__file__, "HFM", dependencies=["hfm_data.py", "material_plots.py"], website=True)

import os

import matplotlib.pyplot as plt
import plotly.graph_objects as go

from hfm_data import series, summarize, write_conductivity_table


def plot_mean_data(df):
    for label, color, mean, sd in series(df):
        fig.add_scatter(x=mean.index, y=mean, error_y={'type': 'data', 'array': 2 * sd},
                        mode='markers', name=label, marker={'color': color, 'size': 8})

def format_and_save_plot(file_loc,material):

    if file_loc.split('.')[-2].split('_')[-1].lower() == 'conductivity':
        fig.update_layout(yaxis_title='Thermal Conductivity (W/mK)')
    else:
        fig.update_layout(yaxis_title='Specific Heat (J/kgK)')

    # fig.update_layout(autosize=False, width=513, height=450,margin=dict(l=25,r=25,b=40,t=40,pad=4))
    fig.update_layout(margin=dict(l=25,r=25,b=40,t=40,pad=4))

    short_sha = plots.version

    fig.add_annotation(dict(font=dict(color='black',size=15),
                                        x=1,
                                        y=1.02,
                                        showarrow=False,
                                        text="Repository Version: " + short_sha,
                                        textangle=0,
                                        xanchor='right',
                                        xref="paper",
                                        yref="paper"))

    # Save plot to file
    fig.update_layout(xaxis_title='Temperature (&deg;C)', font=dict(size=18))
    fig.write_html(file_loc,include_plotlyjs="cdn")
    plt.close()

    # print()

data_dir = '../01_Data/'
save_dir = '../03_Charts/'

for job in plots.jobs:
    material = job.material
    summary = summarize(job, html=True)
    conductivity = job.variant == "conductivity"
    quantity, units, flag = ('Conductivity', 'W/m-K', 'k') if conductivity else ('Specific Heat', 'J/kg-K', 'cp')
    flags = []
    for cond in ['Wet', 'Dry']:
        table = summary.filter(regex=f'^{cond}(?:_|, )')
        if table.empty:
            continue

        fig = go.Figure()
        plot_mean_data(table)
        plot_dir = f'{save_dir}{material}/HFM/'
        os.makedirs(plot_dir, exist_ok=True)
        name = f'{material}_HFM_{cond}_{job.variant}.html'
        format_and_save_plot(job.output(plot_dir + name), material)
        target = job.output(f'{data_dir}{material}/HFM/{name}')
        if conductivity:
            write_conductivity_table(table, target)
        else:
            table = table.rename(columns={f'{cond}_mean': f'{quantity} Mean ({units})',
                                          f'{cond}_std': f'Standard Deviation ({units})'})
            table.index.names = ['Temperature (C)']
            table.reset_index().to_html(target, index=False, border=0)
        flags.append(f'{cond}_{flag}')
        print(material, cond, quantity)
    if flags:
        job.complete(*flags)

plots.save_status()
print()