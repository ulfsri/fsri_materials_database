#!/bin/sh
echo "Running Data Processing Scripts for HTML Plots"
status=0
for script in plot_ATR_data_html.py plot_Cone_data_html.py plot_DIL_data_html.py \
    plot_HFM_data_html.py plot_IS_emissivity_data_html.py plot_LFA_data_html.py \
    plot_MCC_data_html.py plot_STA_data_html.py plot_Furniture_Cal_data_html.py
do
    echo "***** $script"
    python "$script" "$@" || status=1
done
exit "$status"