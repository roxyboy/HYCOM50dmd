import numpy as np
import xarray as xr

import glob

import os.path as op

import warnings
warnings.filterwarnings("ignore")

from pydmd.mrcosts import mrCOSTS

grav = 9.807
sdir = "/storage/tartar/takaya/HYCOM/COAPS/"


h_dropped = xr.open_zarr(op.join(sdir, 'SSH_10km.zarr')
                        ).ssh.isel(YC=slice(1,-1),XC=slice(1,-1))

zchunk = 10000
h_stacked = (h_dropped
             - h_dropped.mean(['YC','XC'],skipna=True)
            ).stack(z=('YC','XC')
                   ).chunk({'z':zchunk}).fillna(0.)

nh = 24.*3600.
window_lengths = np.ceil( np.array([8, 10, 15, 30])
                         * 86400/nh ).astype(int) # 24 hourly
step_sizes = np.array([1, 1, 1, 1])

svd_ranks = [4, 4, 6, 12]
suppress_growth = True
transform_method = "absolute"
global_svd_array = [False] * len(window_lengths)

dmd = mrCOSTS(
    svd_rank_array=svd_ranks,
    window_length_array=window_lengths,
    step_size_array=step_sizes,
    global_svd_array=global_svd_array,
    cluster_sweep=True,
    transform_method=transform_method,
    )

dmd.fit(h_stacked.values.T, 
        np.atleast_2d(h_stacked.time.data)
       )

dmd.to_netcdf(op.join(sdir,
                      "mrCOSTS/Box05/%02dhourly/%02d_fit"
                      % (24,len(window_lengths)) 
                     )
             )

