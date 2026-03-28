python - <<'PY'
import sys, os
sys.path.append('.')
from datasets.dataloader_ERA5 import write_ERA5_dataset_per
# path to the Zarr you downloaded
zarr_path = 'data/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr'
out_dir   = 'data/era5_per'
write_ERA5_dataset_per(dataset_dir=zarr_path, base_dir=out_dir, args=None)
PY
