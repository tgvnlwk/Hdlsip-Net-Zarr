# -------------------------------------------------------------
# tiny conversion script (save as convert_zarr_to_tif.py)
# -------------------------------------------------------------
import os, numpy as np, xarray as xr, rasterio
from rasterio.enums import Resampling

def write_per_day(zarr_path, out_root):
    ds = xr.open_zarr(zarr_path)
    # -----------------------------------------------------------------
    # 1) select the 104 *input* variables used by the paper.
    #    They are listed in the code (see main_latent.py → args.var_name_abb)
    # -----------------------------------------------------------------
    var_names = ['total_precipitation_6hr', '10m_u_component_of_wind', '10m_v_component_of_wind', '10m_wind_speed', '2m_temperature',
            'angle_of_sub_gridscale_orography',
            'anisotropy_of_sub_gridscale_orography', 'geopotential_at_surface', 'high_vegetation_cover', 'lake_cover',
            'lake_depth', 'land_sea_mask', 'low_vegetation_cover', 'mean_sea_level_pressure', 'sea_ice_cover', 'sea_surface_temperature',
            'slope_of_sub_gridscale_orography', 'soil_type', 'standard_deviation_of_filtered_subgrid_orography',
            'standard_deviation_of_orography', 'surface_pressure', 'toa_incident_solar_radiation',
            'toa_incident_solar_radiation_12hr', 'toa_incident_solar_radiation_24hr', 'toa_incident_solar_radiation_6hr',
            'total_cloud_cover', 'total_column_water_vapour', 'total_precipitation_12hr', 'total_precipitation_24hr',
            'type_of_high_vegetation', 'type_of_low_vegetation', 'geopotential', 'temperature', 'specific_humidity',
            'u_component_of_wind', 'v_component_of_wind', 'vertical_velocity', 'wind_speed'
        # plus the 13 surface vars …
        # (the full list of 104 can be retrieved from the repo’s `var_name_abb`
        #   and the hard‑coded `var_name` array in dataloader_ERA5.py)
    ]
    # For brevity the script only shows the principle; the full list is
    #   available in `datasets/dataloader_ERA5.py` (lines 21‑41).

    times = ds.time.values
    os.makedirs(out_root, exist_ok=True)

    for idx, t in enumerate(times):
        day_dir = os.path.join(out_root, f'{idx:06d}')
        os.makedirs(day_dir, exist_ok=True)

        # stack all selected variables → (C, H, W)
        data = np.stack([ds[v].isel(time=idx).values for v in var_names], axis=0)
        # ensure float32
        data = data.astype('float32')

        # write var_data.tif
        profile = {
            'driver': 'GTiff',
            'height': data.shape[1],
            'width' : data.shape[2],
            'count' : data.shape[0],
            'dtype' : 'float32',
            'crs'   : None,
        }
        var_path = os.path.join(day_dir, 'var_data.tif')
        with rasterio.open(var_path, 'w', **profile) as dst:
            for i in range(data.shape[0]):
                dst.write(data[i], i+1)

        # a simple time embedding (the paper uses a pre‑computed cyclical embedding)
        # Here we just store the integer time index – the loader will later replace it
        # with the actual embedding loaded from `little_files/time_diff_emb_2000.npy`.
        time_arr = np.full((1, data.shape[1], data.shape[2]), idx, dtype='int16')
        time_path = os.path.join(day_dir, 'time_data.tif')
        profile['count'] = 1
        with rasterio.open(time_path, 'w', **profile) as dst:
            dst.write(time_arr[0], 1)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--zarr', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    write_per_day(args.zarr, args.out)

