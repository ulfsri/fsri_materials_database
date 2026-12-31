# Calculate emissivity from FTIR integrating sphere
#   by: ULRI's Fire Safety Research Institute
#   Questions? Submit them here: https://github.com/ulfsri/fsri_materials_database/issues

# ***************************** Usage Notes *************************** #
# - Script outputs as a function of source temperature                  #
#   -  HTML Graphs: dir: /03_Charts/{Material}/FTIR/IS                  #
#      Graphs: Panel Emissivity                                         #
#                                                                       #
#      HTML Tables dir: /01_Data/{Material}/FTIR/IS                     #
#      Tables: Panel Emissivity                                         #
# ********************************************************************* #

from incremental_plots import legacy_plots

plots = legacy_plots(__file__, "IS", dependencies=["material_plots.py"], website=True)

import os
import numpy as np
import matplotlib.pylab as plt
import pandas as pd
import math
import matplotlib.pyplot as plt
import re
from scipy import integrate
import plotly.graph_objects as go
from material_plots import specimen_qualifiers

h = 6.62607015e-34 # J-s (Planck's Constant)
c = 299702547 # m/s (speed of light in air)
kB = 1.380649e-23 # J/K (Boltzmann constant)
sig = 5.67e-8 # W/m2K4

data_dir = '../01_Data/'
save_dir = '../03_Charts/'

def plot_mean_data(df, label, multiple):
	errors = dict(type='data', array=2*df['Std. Dev.']) if df['Std. Dev.'].notna().any() else None
	fig.add_trace(go.Scatter(
		x=df.index, y=df['Emissivity'], error_y=errors, name=label,
		mode='lines+markers' if multiple else 'markers',
		marker=dict(color=None if multiple else 'blue', size=8),
	))

def reindex_data(data, min_x, max_x, dx):
	data = data.reindex(data.index.union(np.arange(min_x, max_x+dx, dx)))
	data = data.astype('float64')
	data.index = data.index.astype('float64')
	data = data.interpolate(method='cubic')

	data = data.loc[np.arange(min_x, max_x+dx, dx)]

	return data

def format_and_save_plot(file_loc,material):
	fig.update_layout(yaxis_title='Total Hemispherical Emissivity')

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
	fig.update_layout(xaxis_title='Source Temperature [K]', font=dict(size=18))
	fig.write_html(file_loc,include_plotlyjs="cdn")
	plt.close()

	# print()

def lsqfity(X, Y):
	"""
	Calculate a "MODEL-1" least squares fit.

	The line is fit by MINIMIZING the residuals in Y only.

	The equation of the line is:     Y = my * X + by.

	Equations are from Bevington & Robinson (1992)
	Data Reduction and Error Analysis for the Physical Sciences, 2nd Ed."
	pp: 104, 108-109, 199.

	Data are input and output as follows:

	my, by, ry, smy, sby = lsqfity(X,Y)
	X     =    x data (vector)
	Y     =    y data (vector)
	my    =    slope
	by    =    y-intercept
	ry    =    correlation coefficient
	smy   =    standard deviation of the slope
	sby   =    standard deviation of the y-intercept

	"""

	X, Y = map(np.asanyarray, (X, Y))

	# Determine the size of the vector.
	n = len(X)

	# Calculate the sums.

	Sx = np.sum(X)
	Sy = np.sum(Y)
	Sx2 = np.sum(X ** 2)
	Sxy = np.sum(X * Y)
	Sy2 = np.sum(Y ** 2)

	# Calculate re-used expressions.
	num = n * Sxy - Sx * Sy
	den = n * Sx2 - Sx ** 2

	# Calculate my, by, ry, s2, smy and sby.
	my = num / den
	by = (Sx2 * Sy - Sx * Sxy) / den
	ry = num / (np.sqrt(den) * np.sqrt(n * Sy2 - Sy ** 2))

	diff = Y - by - my * X

	s2 = np.sum(diff * diff) / (n - 2)
	smy = np.sqrt(n * s2 / den)
	sby = np.sqrt(Sx2 * s2 / den)

	rmb = -Sx / np.sqrt(n * Sx2)
	smb = rmb * smy * sby

	return my, by, ry, smy, sby, s2, rmb, smb  

t_range = np.linspace(600,2000,8)

def emissivity_groups(material, paths):
	groups = {}
	for path in paths:
		label = ', '.join(specimen_qualifiers(path))
		groups.setdefault(label, []).append(path)
	for label, fid_list in sorted(groups.items()):
		label = label or (material.replace('_', ' ') if len(groups) > 1 else 'Mean')
		trans_sample_df = pd.DataFrame()
		trans_trap_df = pd.DataFrame()
		sample_df = pd.DataFrame()
		trap_df = pd.DataFrame()
		abs_coeff = None
		fid_list_trans = [i for i in fid_list if 'Trans' in i]
		fid_list_ref = [i for i in fid_list if 'Trans' not in i]
		if fid_list_trans:
			thickness_list = []
			for f in sorted(fid_list_trans):
				rep = os.path.basename(f)
				r = re.compile(r'\d\.\d*')
				thickness = list(filter(r.match, f.split('_')))[0]
				thickness_list.append(thickness)
				temp_df = pd.read_csv(f, index_col = 0, header=None, names=['wavenumber', 'transmittance'])
				min_x = math.ceil(min(temp_df.index))
				max_x = math.floor(max(temp_df.index))
				temp_df = reindex_data(temp_df, min_x, max_x, 1)
				if '_S_' in f:
					if trans_sample_df.empty:
						trans_sample_df = temp_df
						trans_sample_df.rename(columns = {'transmittance':f'{thickness}_{rep}'}, inplace=True)
					else:
						trans_sample_df[f'{thickness}_{rep}'] = temp_df
				elif '_T_' in f:
					if trans_trap_df.empty:
						trans_trap_df = temp_df
						trans_trap_df.rename(columns = {'transmittance':f'{thickness}_{rep}'}, inplace=True)
					else:
						trans_trap_df[f'{thickness}_{rep}'] = temp_df
				else:
					continue
			mean_trans = pd.DataFrame()
			th_list = []
			for d in sorted(set(thickness_list)):
				th_list.append(d)
				pattern = '^' + re.escape(d) + '_'
				mean_trans[d] = trans_sample_df.filter(regex=pattern).mean(axis=1) - trans_trap_df.filter(regex=pattern).mean(axis=1)
			mean_trans['wavelength'] = 10000000/mean_trans.index
			mean_trans.set_index('wavelength', inplace=True)
			mean_trans = reindex_data(mean_trans, math.ceil(min(mean_trans.index)), math.floor(max(mean_trans.index))-10, 10)
			mean_trans['wl_m'] = mean_trans.index*1e-9
			trans_data = pd.DataFrame(index = t_range, columns = th_list)
			for t_source in t_range:
				mean_trans[f'{t_source}_spectrum'] = (2*h*c**2)/(mean_trans['wl_m']**5*(np.exp((h*c)/(mean_trans['wl_m']*kB*t_source))-1)) # Planck's Law [W/m^3]
				for y in th_list:
					mean_trans[f'{t_source}_measured_{y}'] = (2*h*c**2*mean_trans[y])/(mean_trans['wl_m']**5*(np.exp((h*c)/(mean_trans['wl_m']*kB*t_source))-1)) # Weighted spectral transmission
					# mean_trans[str(t_source) +'_measured_std'] = (2*h*c**2*mean_trans[f'{x}_std'])/(mean_trans['wl_m']**5*(math.exp((h*c)/(mean_trans['wl_m']*kB*t_source))-1))
					trans_data.at[t_source, y] = integrate.trapezoid(mean_trans[f'{t_source}_measured_{y}'], x=mean_trans.index)/integrate.trapezoid(mean_trans[f'{t_source}_spectrum'], x=mean_trans.index) # Mean total transmittance w.r.t. thickness Eq 6 in Linteris [10.1002/fam.1113]
					# ref_data.loc[t_source, 'Std. Dev.'] = integrate.trapezoid(mean_reflect[str(t_source) +'_measured_std'], x=mean_reflect.index)/integrate.trapezoid(mean_reflect[str(t_source) +'_spectrum'], x=mean_reflect.index)
			trans_data.loc['Mean', :] = trans_data.mean(axis='index')
			log_trans_data = trans_data.copy()
			for i in trans_data.columns:
				for t in trans_data.index:
					log_trans_data.at[t, i] = -np.log(np.absolute(trans_data.loc[t, i])) # -log of mean transmittance

		for f in sorted(fid_list_ref):
			if '_S_' in f:
				rep = os.path.basename(f)
				temp_df = pd.read_csv(f, index_col = 0, header=None, names=['wavenumber', 'reflectivity'])
				min_x = math.ceil(min(temp_df.index))
				max_x = math.floor(max(temp_df.index))
				temp_df = reindex_data(temp_df, min_x, max_x, 1)

				if sample_df.empty:
					sample_df = temp_df
					sample_df.rename(columns = {'reflectivity':rep}, inplace=True)
				else:
					sample_df[rep] = temp_df
			elif '_T_' in f:
				rep = os.path.basename(f)
				temp_df = pd.read_csv(f, index_col = 0, header=None, names=['wavenumber', 'reflectivity'])
				min_x = math.ceil(min(temp_df.index))
				max_x = math.floor(max(temp_df.index))
				temp_df = reindex_data(temp_df, min_x, max_x, 1)

				if trap_df.empty:
					trap_df = temp_df
					trap_df.rename(columns = {'reflectivity':rep}, inplace=True)
				else:
					trap_df[rep] = temp_df
			else:
				continue

		if sample_df.empty or trap_df.empty:
			print(f'\t-- skipping {material} {label}: missing sample or trap spectra')
			continue
		else:
			has_replicates = min(sample_df.shape[1], trap_df.shape[1]) >= 2
			sample_df = sample_df.rename_axis('wavenumber')
			trap_df = trap_df.rename_axis('wavenumber')
			sample_df['Mean'] = sample_df.mean(axis=1)
			sample_df['Std'] = sample_df.std(axis=1)
			trap_df['Mean'] = trap_df.mean(axis=1)
			trap_df['Std'] = trap_df.std(axis=1)

			mean_reflect = pd.DataFrame(index = sample_df.index)

			mean_reflect['Sample'] = sample_df['Mean']
			mean_reflect['Sample_std'] = sample_df['Std']
			mean_reflect['LT'] = trap_df['Mean']
			mean_reflect['LT_std'] = trap_df['Std']

			mean_reflect['wavelength'] = 10000000/mean_reflect.index # wavelength in nm
			mean_reflect.set_index('wavelength', inplace=True)
			mean_reflect = reindex_data(mean_reflect, math.ceil(min(mean_reflect.index)), math.floor(max(mean_reflect.index))-10, 10)
			mean_reflect['wl_m'] = mean_reflect.index*1e-9 # convert from nm to m

			if fid_list_trans:
				d = max(thickness_list)
				mean_trans_d = pd.DataFrame(index = mean_trans.index, columns = ['transmittance'], data = np.zeros(len(mean_trans.index)))
				mean_trans_d['transmittance'] = mean_trans[d]

				abs_coeff = pd.DataFrame()
				thickness = sorted([float(i)/1000 for i in set(thickness_list)]) # thickness in m

				for t in log_trans_data.index:
					log_mean = list(log_trans_data.loc[t, :])
					my, by, ry, smy, sby, s2, rmb, smb = lsqfity(thickness, log_mean)

					abs_coeff.loc[t, 'Absorption Coefficient (1/m)'] = my
					abs_coeff.loc[t, 'Std. Dev.'] = smy # this does not account for uncertainty in measurement - only scatter in data

				abs_coeff['Source Temperature [K]'] = abs_coeff.index
				abs_coeff = abs_coeff[['Source Temperature [K]', 'Absorption Coefficient (1/m)', 'Std. Dev.']]
				abs_coeff = abs_coeff.round(1)

			else:
				mean_trans_d = pd.DataFrame(index = mean_reflect.index, columns = ['transmittance'], data = np.zeros(len(mean_reflect.index)))
			mean_trans_d = reindex_data(mean_trans_d, math.ceil(min(mean_reflect.index)), math.floor(max(mean_reflect.index)), 10)
			mean_reflect['transmittance'] = mean_trans_d['transmittance']

			mean_reflect['measured'] = 1-((mean_reflect['Sample']-mean_reflect['LT'])/(1-mean_reflect['LT'])) - mean_reflect['transmittance']

			# uncertainty propagation for measured reflectance
			mean_reflect['measured_std_comp_1'] = np.sqrt(mean_reflect['Sample_std']**2+mean_reflect['LT_std']**2)
			mean_reflect['measured_std_comp_1_rel'] = mean_reflect['measured_std_comp_1']/(mean_reflect['Sample']-mean_reflect['LT'])
			mean_reflect['measured_std_comp_2_rel'] = mean_reflect['LT_std']/mean_reflect['LT']
			mean_reflect['measured_std'] = ((mean_reflect['Sample']-mean_reflect['LT'])/(1-mean_reflect['LT']))*np.sqrt(mean_reflect['measured_std_comp_1_rel']**2 + mean_reflect['measured_std_comp_2_rel']**2)

			ref_data = pd.DataFrame(index = t_range, columns = ['Emissivity', 'Std. Dev.'])

			for ind in mean_reflect.index:
				i = ind*1e-9 # convert from nm to m
				for t_source in t_range:
					mean_reflect.loc[ind, str(t_source) +'_spectrum'] = (2*h*c**2)/(i**5*(math.exp((h*c)/(i*kB*t_source))-1)) # Planck's Law [W/m^3]
					mean_reflect.loc[ind, str(t_source) +'_measured'] = (2*h*c**2*mean_reflect.loc[ind, 'measured'])/(i**5*(math.exp((h*c)/(i*kB*t_source))-1))
					mean_reflect.loc[ind, str(t_source) +'_measured_std'] = (2*h*c**2*mean_reflect.loc[ind, 'measured_std'])/(i**5*(math.exp((h*c)/(i*kB*t_source))-1))

			mean_reflect.dropna(axis='index', inplace=True)

			for t_source in t_range:
				ref_data.at[t_source, 'Emissivity'] = integrate.trapezoid(mean_reflect[str(t_source) +'_measured'], x=mean_reflect.index)/integrate.trapezoid(mean_reflect[str(t_source) +'_spectrum'], x=mean_reflect.index)
				ref_data.loc[t_source, 'Std. Dev.'] = integrate.trapezoid(mean_reflect[str(t_source) +'_measured_std'], x=mean_reflect.index)/integrate.trapezoid(mean_reflect[str(t_source) +'_spectrum'], x=mean_reflect.index)	

			# ref_data = pd.DataFrame(ref_data).reset_index()
			ref_data = ref_data.astype('float64')
			ref_data['Emissivity'] = ref_data['Emissivity'].round(3)
			ref_data['Std. Dev.'] = ref_data['Std. Dev.'].round(3)

			ref_data.index.rename('Source Temperature [K]', inplace=True)
			if not has_replicates:
				ref_data['Std. Dev.'] = np.nan
			yield label, ref_data, abs_coeff


for job in plots.jobs:
	material = job.material
	folder = f'{data_dir}{material}/FTIR/IS'
	print(material + ' FTIR IS')
	results = list(emissivity_groups(material, (path.as_posix() for path in job.paths)))
	if not results:
		continue
	fig = go.Figure()
	tables = {'Emissivity': [], 'Absorption_Coefficient': []}
	for label, ref_data, abs_coeff in results:
		plot_mean_data(ref_data, label, len(results) > 1)
		for name, frame in [('Emissivity', ref_data.reset_index()), ('Absorption_Coefficient', abs_coeff)]:
			if frame is not None:
				if label != 'Mean':
					frame.insert(0, 'Specimen', label)
				tables[name].append(frame)
	for name, frames in tables.items():
		if frames:
			pd.concat(frames).to_html(job.output(f'{folder}/{material}_{name}.html'), index=False, border=0, na_rep='N/A')
	plot_dir = f'{save_dir}{material}/FTIR/IS'
	os.makedirs(plot_dir, exist_ok=True)
	format_and_save_plot(job.output(f'{plot_dir}/{material}_Emissivity.html'), material)
	job.complete('Emissivity')

plots.save_status()
print()
