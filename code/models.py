import pandas as pd
import numpy as np
import pymc as pm

# snow depth model
def snow_depth_model (data: pd.DataFrame, T_air=-22.1):
    '''TODO: add docstring'''

    coords = {
        'sensors': data.id_tomst.unique(),
    }

    with pm.Model(coords=coords) as model:
        # create data containers
        T_soil_obs = pm.Data('T_soil_obs', data.Tsoil, dims='sensors')
        snow_depth_obs = pm.Data('snow_depth_obs', data.snow_depth, dims='sensors')

        # common-level effects
        a = pm.TruncatedNormal('a', mu=1, sigma=5, upper=1, lower=0)
        b = pm.TruncatedNormal('b', mu=0, sigma=1, upper=0)
       
        # common-level residuals
        T_sigma = pm.Exponential('T_sigma', scale=1)

        # soil temperature
        T_soil_mean = pm.Deterministic(
            'T_soil_mean',
            a * T_air * np.exp(b * snow_depth_obs),
            dims='sensors'
        )
        T_soil = pm.TruncatedNormal('T_soil', mu=T_soil_mean, sigma=T_sigma, upper=0, observed=T_soil_obs, dims='sensors')

    return model

# snow density model
def snow_density_model (data: pd.DataFrame, T_air=-22.1):

    coords = {
        'sensors': data.id_tomst.unique(),
    }

    with pm.Model(coords=coords) as model:
        # create data containers
        T_soil_obs = pm.Data('T_soil_obs', data.Tsoil, dims='sensors')
        snow_depth_obs = pm.Data('snow_depth_obs', data.snow_depth, dims='sensors')
        bulk_density_obs = pm.Data('bulk_density_obs', data.bulk_density, dims='sensors')

        # common-level effects
        a = pm.TruncatedNormal('a', mu=1, sigma=5, upper=1, lower=0)
        b = pm.TruncatedNormal('b', mu=0, sigma=0.3, upper=0)
       
        # common-level residuals
        T_sigma = pm.Exponential('T_sigma', scale=1)

        # soil temperature
        T_soil_mean = pm.Deterministic(
            'T_soil_mean',
            a * T_air * np.exp(b * snow_depth_obs/bulk_density_obs),
            dims='sensors'
        )
        T_soil = pm.TruncatedNormal('T_soil', mu=T_soil_mean, sigma=T_sigma, upper=0, observed=T_soil_obs, dims='sensors')

    return model


# thermal resistance model
def thermal_resistance_model (data: pd.DataFrame, T_air=-22.1):

    coords = {
        'sensors': data.id_tomst.unique(),
    }

    with pm.Model(coords=coords) as model:
        # create data containers
        T_soil_obs = pm.Data('T_soil_obs', data.Tsoil, dims='sensors')
        th_res_obs = pm.Data('th_res_obs', data.thermal_resistance_M2023, dims='sensor')

        # common-level effects
        a = pm.TruncatedNormal('a', mu=1, sigma=5, upper=1, lower=0)
        b = pm.TruncatedNormal('b', mu=0, sigma=0.2, upper=0)
       
        # common-level residuals
        T_sigma = pm.Exponential('T_sigma', scale=1)

        # soil temperature
        T_soil_mean = pm.Deterministic(
            'T_soil_mean',
            a * T_air * np.exp(b * th_res_obs),
            dims='sensors'
        )
        T_soil = pm.TruncatedNormal('T_soil', mu=T_soil_mean, sigma=T_sigma, upper=0, observed=T_soil_obs, dims='sensors')

    return model



# joint model (complete pooling)



# joint hierarchical model
def joint_hierarchical_model (data: pd.DataFrame, group_name, T_air=-22.1):
    
    group_idx, groups = data[group_name].factorize()
    coords = {
        'sensors': data.id_tomst.unique(),
        'predictors': data.columns.drop(['id_tomst', 'Tsoil', 'snow_depth', group_name]),
        group_name: groups
    }

    with pm.Model(coords=coords) as model:
        # create data containers
        T_soil_obs = pm.Data('T_soil_obs', data.Tsoil, dims='sensors')
        snow_depth_obs = pm.Data('snow_depth_obs', data.snow_depth, dims='sensors')
        predictor_obs = pm.Data('predictor_obs', data.drop(columns=['id_tomst', 'Tsoil', 'snow_depth', group_name]), dims=['sensors', 'predictors'])

        # common-level effects
        a = pm.TruncatedNormal('a', mu=1, sigma=5, upper=1, lower=0, dims=group_name)
        b = pm.TruncatedNormal('b', mu=0, sigma=1, upper=0)
        predictor_effects = pm.Laplace('predictor_effects', mu=0, b=1, dims=['predictors'])

        # common-level residuals
        T_sigma = pm.Exponential('T_sigma', scale=1)

        # soil temperature
        T_soil_mean = pm.Deterministic(
            'T_soil_mean',
            a[group_idx] * T_air * np.exp(b * snow_depth_obs) + pm.math.matmul(predictor_obs, predictor_effects),
            dims=['sensors']
        )
        T_soil = pm.TruncatedNormal('T_soil', mu=T_soil_mean, sigma=T_sigma, upper=0, observed=T_soil_obs, dims=['sensors'])

    return model