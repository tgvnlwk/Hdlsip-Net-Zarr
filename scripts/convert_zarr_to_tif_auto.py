import os, numpy as np, xarray as xr, rasterio
from rasterio.enums import Resampling

def write_per_day_auto(zarr_path, out_root):
    ds = xr.open_zarr(zarr_path, consolidated=False)   # 读取警告可以忽略
    # 读取仓库里原来使用的全部 104 个变量的名字（见 datasets/dataloader_ERA5.py 第21‑41 行）
    # 我们直接把它们写出来，后面会检查是否真的存在
    all_vars = [
        'total_precipitation_6hr','10m_u_component_of_wind','10m_v_component_of_wind',
        '10m_wind_speed','2m_temperature','angle_of_sub_gridscale_orography',
        'anisotropy_of_sub_gridscale_orography','geopotential_at_surface','high_vegetation_cover',
        'lake_cover','lake_depth','land_sea_mask','low_vegetation_cover','mean_sea_level_pressure',
        'sea_ice_cover','sea_surface_temperature','slope_of_sub_gridscale_orography','soil_type',
        'standard_deviation_of_filtered_subgrid_orography','standard_deviation_of_orography',
        'surface_pressure','toa_incident_solar_radiation','toa_incident_solar_radiation_12hr',
        'toa_incident_solar_radiation_24hr','toa_incident_solar_radiation_6hr','total_cloud_cover',
        'total_column_water_vapour','total_precipitation_12hr','total_precipitation_24hr',
        'type_of_high_vegetation','type_of_low_vegetation','geopotential','temperature',
        'specific_humidity','u_component_of_wind','v_component_of_wind','vertical_velocity',
        'wind_speed',
        # 下面是 13 个表面变量（和上面的 41 个一起构成 104）
        'total_precipitation_6hr_surface','10m_u_component_of_wind_surface',
        '10m_v_component_of_wind_surface','10m_wind_speed_surface','2m_temperature_surface',
        'surface_pressure_surface','mean_sea_level_pressure_surface','surface_geopotential',
        'surface_temperature','surface_specific_humidity','surface_u_wind','surface_v_wind',
        'surface_vertical_velocity'
    ]

    # 只保留 Zarr 中真的有的（有的变量在 64×32 版本里被删掉了）
    var_names = [v for v in all_vars if v in ds.data_vars]
    print(f'⏳ 选出 {len(var_names)} 个变量（原本 104），会写入每个 tif。')

    times = ds.time.values
    os.makedirs(out_root, exist_ok=True)

    for idx, t in enumerate(times):
        day_dir = os.path.join(out_root, f'{idx:06d}')
        os.makedirs(day_dir, exist_ok=True)

        # 读取所有变量的第 idx 时间切片 → (C, H, W)
        data = np.stack([ds[v].isel(time=idx).values for v in var_names], axis=0).astype('float32')

        profile = {
            'driver':'GTiff',
            'height':data.shape[1],
            'width' :data.shape[2],
            'count' :data.shape[0],
            'dtype':'float32',
            'crs'   :None,
        }
        var_path = os.path.join(day_dir, 'var_data.tif')
        with rasterio.open(var_path, 'w', **profile) as dst:
            for i in range(data.shape[0]):
                dst.write(data[i], i+1)

        # 简单的时间嵌入（整数索引，后面会被模型内部的 time_emb 替换）
        time_arr = np.full((1, data.shape[1], data.shape[2]), idx, dtype='int16')
        profile['count'] = 1
        time_path = os.path.join(day_dir, 'time_data.tif')
        with rasterio.open(time_path, 'w', **profile) as dst:
            dst.write(time_arr[0], 1)

    print('✅ 完成所有天的 tif 写入！')

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--zarr', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    write_per_day_auto(args.zarr, args.out)
