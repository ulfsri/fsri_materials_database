# Micro-scale calorimeter html data processing script
#   by: ULRI's Fire Safety Research Institute
#   Questions? Submit them here: https://github.com/ulfsri/fsri_materials_database/issues

# ***************************** Usage Notes *************************** #
# - Script outputs as a function of temperature                         #
#   -  HTML Graphs dir: /03_Charts/{Material}/MCC                       #
#      Graphs: Specific HRR                                             #
#                                                                       #
#      HTML Tables dir: /01_Data/{Material}/MCC                         #
#      Tables: Heat of Combustion                                       #
# ********************************************************************* #

# --------------- #
# Import Packages #
# --------------- #
from incremental_plots import legacy_plots

plots = legacy_plots(__file__, "MCC", website=True)

import os
import numpy as np
import pandas as pd
import math
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from scipy import integrate
from pybaselines import Baseline, utils

def clean_file(file_name):
    fin = open(file_name, 'rt', encoding = 'UTF-16')
    fout = open(f'{file_name}_TEMP.tst', 'wt', encoding = 'UTF-16')
    #output file to write the result to
    for line in fin:
        #read replace the string and write to output file
        fout.write(line.replace('\t\t', '\t'))
    #close input and output files
    fin.close()
    fout.close()

def search_string_in_file(file_name, string_to_search):
    line_number = 0
    list_of_results = []
    with open(file_name, 'r', encoding='UTF-16') as read_obj:
        for line in read_obj:
            line_number += 1
            if string_to_search in line:
                line_num = line_number
    return line_num

def unique(list1):
 
    unique_list = []
     
    for x in list1:
        if x not in unique_list:
            unique_list.append(x)

    return unique_list

def plot_mean_data(df):
    y_upper = df['HRR_mean'] + 2*df['HRR_std']
    y_lower = df['HRR_mean'] - 2*df['HRR_std']

    fig.add_trace(go.Scatter(x=np.concatenate([df.index,df.index[::-1]]),y=pd.concat([y_upper,y_lower[::-1]]),
        fill='toself',hoveron='points',fillcolor='lightgray',line=dict(color='lightgray'),name='2'+ "\u03C3"))
    fig.add_trace(go.Scatter(x=df.index, y=df['HRR_mean'], marker=dict(color='black', size=8),name='Mean'))


    return()

def reindex_data(data, min_x, max_x, dx):
    data = data.loc[~data.index.duplicated(), :]
    data = data.reindex(data.index.union(np.arange(min_x, max_x+dx, dx)))
    data = data.astype('float64')
    data.index = data.index.astype('float64')
    data = data.interpolate(method='cubic')

    data = data.loc[np.arange(min_x, max_x+dx, dx)]

    return data

def format_and_save_plot(file_loc):

    fig.update_layout(xaxis_title='Temperature (&deg;C)', font=dict(size=18))
    fig.update_layout(yaxis_title='Specific HRR (W/g)')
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

    fig.write_html(file_loc,include_plotlyjs="cdn")
    plt.close()
    # print()

data_dir = '../01_Data/'
save_dir = '../03_Charts/'

for job in plots.jobs:
    d = job.material
    material = d

    if os.path.isdir(f'{data_dir}{d}/MCC/'):
        fig = go.Figure()
        data_df = pd.DataFrame()
        plot_data_df = pd.DataFrame()
        hoc_df_html = pd.DataFrame()
        all_col_names = []
        print(material + ' MCC')
        for f in job.paths:
            if 'mass' in f.name.lower():
                continue
            else:
                # import data for each test
                header_df = pd.read_csv(f, header = None, sep = '\t', nrows = 3, index_col = 0).squeeze()
                initial_mass = float(header_df.at['Sample Weight (mg):'])
                data_temp_df = pd.read_csv(f, sep = '\t', header = 10, index_col = 'Time (s)')
                with f.with_name(f.stem + '_FINAL_MASS.txt').open() as fid:
                    final_mass = float(fid.readline())
                col_name = f.stem.split('_')[-1]

                if "O" not in col_name: # to ignore outliers (run code only for repetitions)

                    all_col_names.append(col_name) #
                    reduced_df = data_temp_df.loc[:,['Temperature (C)', 'HRR (W/g)']]

                    reduced_df[f'time_{col_name}'] = reduced_df.index  #col_name[-1] to have the repetition number as -1 (not -R1) to help Regex later

                    # Correct from initial mass basis to mass lost basis
                    reduced_df['HRR (W/g)'] = reduced_df['HRR (W/g)']*(initial_mass/(initial_mass-final_mass))

                    max_lim = reduced_df['Temperature (C)'].iloc[-1] - ((reduced_df['Temperature (C)'].iloc[-1])%50)
                    # new_index = np.arange(150,int(max_lim)+1)

                    reduced_df.set_index('Temperature (C)', inplace=True)
                    reduced_df = reindex_data(reduced_df, 150, max_lim, 1)

                    # Baseline Correction
                    reduced_df['HRR correction'] = reduced_df.loc[150,'HRR (W/g)']+((reduced_df.index-150)/(reduced_df.index.max()-150))*(reduced_df.loc[reduced_df.index.max(),'HRR (W/g)'] - reduced_df.loc[150,'HRR (W/g)'])
                    reduced_df[col_name] = reduced_df['HRR (W/g)'] - reduced_df['HRR correction']

                    data_array = reduced_df[col_name].to_numpy()
                    time_array = reduced_df[f'time_{col_name}'].to_numpy()
                    data_array = data_array[~np.isnan(data_array)]
                    time_array = time_array[~np.isnan(time_array)]

                    # Alternative Baseline Correction

                    # time_array = np.unique(time_array)

                    hoc_df_html.at['Heat of Combustion (MJ/kg)', col_name] = (integrate.trapezoid(y=data_array, x=time_array)) / 1000

                    # Alternative Baseline Correction (NOT CURRENTLY IMPLEMENTED)
                    x = reduced_df.index
                    baseline_fitter = Baseline(x_data=x)
                    f = reduced_df['HRR (W/g)']

                    out = baseline_fitter.imodpoly(f, poly_order = 2, num_std = 1, max_iter = 1000, return_coef = True)

                    g = out[0] # Baseline
                    h = f-g
                    reduced_df[f'{col_name}_alt'] = h
                    reduced_df.dropna(inplace=True)
                    data_df = pd.concat([data_df, reduced_df], axis = 1)

        corrected_data = data_df.filter(regex = 'R[0-9]')

        # corrected_data.to_csv(f'{data_dir}{material}/{material}_MCC_corrected.csv')

        # plot_data_df.loc[:,'HRR_mean'] = corrected_data.mean(axis = 1)
        # plot_data_df.loc[:,'HRR_std'] = corrected_data.std(axis = 1)

        # data_array_alt = reduced_df[f'{col_name}_alt'].to_numpy()

        # hoc_df_html.at['Heat of Combustion [ALT] (MJ/kg)', col_name] = (integrate.trapezoid(y=data_array_alt, x=time_array)) / 1000

        corrected_data = data_df.loc[:,all_col_names]

        plot_data_df.loc[:,'HRR_mean'] = corrected_data.mean(axis = 1)
        plot_data_df.loc[:,'HRR_std'] = corrected_data.std(axis = 1)

        plot_mean_data(plot_data_df)

    else:
        continue

    hoc_df_html = hoc_df_html.round(decimals=2)
    hoc_df_html['Mean'] = hoc_df_html.mean(axis=1).round(decimals=2)
    hoc_df_html['Std. Dev.'] = hoc_df_html.std(axis=1).round(decimals=2)

    hoc_df_html.index.rename('Value',inplace=True)
    hoc_df_html = hoc_df_html.reset_index()
    hoc_df_html.to_html(job.output(f'{data_dir}{material}/MCC/{material}_MCC_Heats_of_Combustion.html'),index=False,border=0)

    plot_dir = f'{save_dir}{material}/MCC/'
    if not os.path.exists(plot_dir):
        os.makedirs(plot_dir)

    format_and_save_plot(job.output(f'{plot_dir}{material}_MCC_HRR.html'))
    job.complete('MCC_HoC', 'MCC_HRR')

plots.save_status()
print()