from pathlib import Path
import pickle
import SimpleITK as sitk
import numpy as np
import scipy.ndimage as ndi
import pandas as pd
import h5py
from skimage.filters import threshold_otsu

class GetPatches():

    def __init__(
        self,
        file_path,
        spatial_size=None,
        temporal_spacing=None,
        rescale_percentiles=False,
        output_range=False,
        normalization='landmark',
        tissue_landmarks=(50, 95, 99.5),
        tissue_targets=(0.5, 0.85, 1.0),
        bias_correction=True,
        n4_shrink=2,
        zoom_order=1,
    ):
        # -------------------------------------------------
        if isinstance(file_path, pd.core.frame.DataFrame):
            case_df = file_path
        else:
            case_df = pd.read_csv(file_path)
        case_df['temporal_spacing'] = 1/case_df['rate']
        self.case_df = case_df
        # -------------------------------------------------
        self.spatial_size = spatial_size
        self.temporal_spacing = temporal_spacing
        self.percentiles = rescale_percentiles
        self.range = output_range
        self.normalization = normalization
        self.tissue_landmarks = tissue_landmarks
        self.tissue_targets = tissue_targets
        self.bias_correction = bias_correction
        self.n4_shrink = n4_shrink
        self.zoom_order = zoom_order
    # ----------------------------------------------------------------------------------
    # Read data
    # ----------------------------------------------------------------------------------
    @staticmethod
    def get_itk_from_path(path):
        data = sitk.ReadImage(str(path))
        return data

    @staticmethod
    def get_array_from_itk(image):
        data = sitk.GetArrayFromImage(image)
        #flip horizontally to have images in the right direction
        data = np.flip(data, axis=0)
        return data
    # ----------------------------------------------------------------------------------
    # resample to size
    # ----------------------------------------------------------------------------------
    def get_zoom_fac(self, pid, case):
        data = self.case_df[
            (self.case_df['identifier'] == pid) &
            (self.case_df['case'] == case)
        ].iloc[0].to_dict()
        in_spatial_size = data['spatial_size']
        in_temporal_spacing = data['temporal_spacing']
        sptl_zoom = self.spatial_size / in_spatial_size
        if self.temporal_spacing:
            temp_zoom = in_temporal_spacing / self.temporal_spacing
        else:
            temp_zoom = 1.

        return (sptl_zoom, sptl_zoom, temp_zoom)

    def resize(self, img, fac):
        # order=1: the default cubic spline overshoots at edges and manufactures
        # negative intensities from non-negative input (up to 24% of voxels on
        # some cases), which also inflates the bright outliers that the tissue
        # threshold has to survive.
        return ndi.zoom(img, fac, order=self.zoom_order)

    def resample(self, img, size):
        in_size = np.array(img.shape)
        zoom_fac = np.ones(len(size))
        for i in range(len(zoom_fac)):
            if (size[i] != False):
                zoom_fac[i] = size[i] / in_size[i]

        return ndi.zoom(img, zoom_fac, order=self.zoom_order)
    # ----------------------------------------------------------------------------------
    # helper functions for normalization
    # ----------------------------------------------------------------------------------
    @staticmethod
    def rescale_linear(data, scaling, a_min=None, a_max=None):
        assert type(a_min) in [type(None), float, int, bool]
        assert type(a_max) in [type(None), float, int, bool]
        [src_min, src_max], [dst_min, dst_max] = scaling

        slope = (dst_max - dst_min) / (src_max - src_min)
        bias = dst_min - slope * src_min
        data = slope * data + bias
        if isinstance(a_min, (float, int)) or isinstance(a_max, (float, int)):
            data = np.clip(a=data, a_min=a_min, a_max=a_max)
        return data
    # ----------------------------------------------------------------------------------
    # normalization
    # ----------------------------------------------------------------------------------
    @staticmethod
    def tissue_threshold(image):
        """Otsu split between background and bright tissue.

        Computed on a percentile-clipped copy: a handful of hot voxels (some
        cases carry a few 10x brighter than p99.99) otherwise drags the
        threshold above all real tissue, leaving a foreground of a few hundred
        outliers and crushing the whole case to near-zero.
        """
        return threshold_otsu(np.clip(image, *np.percentile(image, [0.1, 99.9])))

    def bias_field(self, vol):
        """Estimate one multiplicative bias field for the whole cine.

        Coil sensitivity is static over the acquisition, so the field is
        estimated once - on the temporal mean, which has far better SNR than
        any single frame - and divided out of every frame. Running N4 per frame
        would cost ~200x as much and would introduce frame-to-frame intensity
        flicker, exactly the temporal artefact a video model would learn.

        N4 is handed the (H, W) temporal mean, never the (H, W, T) array: T is
        time, not a spatial axis, and the B-spline would otherwise be fitted
        along it.
        """
        ref = vol.mean(axis=-1).astype(np.float32)
        mask = (ref > self.tissue_threshold(ref)).astype(np.uint8)
        image = sitk.GetImageFromArray(ref)
        shrink = [self.n4_shrink] * image.GetDimension()
        corrector = sitk.N4BiasFieldCorrectionImageFilter()
        corrector.SetMaximumNumberOfIterations([50] * 4)
        corrector.Execute(sitk.Shrink(image, shrink),
                          sitk.Shrink(sitk.GetImageFromArray(mask), shrink))
        return np.exp(sitk.GetArrayFromImage(corrector.GetLogBiasFieldAsImage(image)))

    def correct_bias(self, vol):
        """Divide out the estimated bias field, or leave the case alone."""
        bias = self.bias_field(vol)
        spread = np.percentile(bias, 95) / max(np.percentile(bias, 5), 1e-6)
        if not np.isfinite(spread) or spread < 1.01:   # degenerate fit
            return vol
        return vol / np.maximum(bias, 1e-6)[..., None]

    @staticmethod
    def noise_floor(image, thr, nbins=128):
        """Modal intensity of the sub-threshold population: the background level.

        A plain minimum is useless here - roughly half the cohort (sites B, C, F)
        has a hard-zero background from the reconstruction, the other half
        (A, E) has a noise floor well above zero. Taking the mode below `thr`
        picks the zero spike in the first case and the diffuse-background peak
        in the second, and is bounded above by `thr` so the landmarks below stay
        ordered whatever the raw intensity units happen to be.
        """
        bg = image[image <= thr]
        if bg.size == 0:
            return float(image.min())
        hist, edges = np.histogram(bg, bins=nbins)
        centres = (edges[:-1] + edges[1:]) / 2
        return centres[np.argmax(hist)]

    def landmark_normalize(self, image):
        """Piecewise-linear landmark normalization, per case.

        Maps the noise floor to 0 and the tissue landmarks (default: median and
        p99 of the bright-tissue population) to fixed targets, so the same
        anatomy lands on the same intensity in every case.

        Deliberately does NOT use a body mask: sites A and E fill the whole FOV
        with diffuse coil signal and streak artifact - only ~6% of their
        interior voxels sit near zero, against ~50% for sites B, C and F - so
        there is no air background to segment for half the cohort. Otsu on the
        raw volume picks out a consistent bright-tissue population instead, and
        that threshold is stable across sites (0.31 +/- 0.08 on the released
        patches).
        """
        thr = self.tissue_threshold(image)
        fg = image[image > thr]
        if fg.size < 0.01 * image.size:
            raise ValueError(f'tissue foreground is only {fg.size / image.size:.5f} '
                             f'of the volume at threshold {thr:.1f} - check for outliers')
        src = [self.noise_floor(image, thr)] + list(np.percentile(fg, self.tissue_landmarks))
        dst = [0.0] + list(self.tissue_targets)
        if not np.all(np.diff(src) > 0):
            raise ValueError(f'landmarks are not increasing: {src}')
        return np.clip(np.interp(image, src, dst, left=dst[0], right=dst[-1]), dst[0], dst[-1])

    def percentile_normalize(self, image):
        """Original scheme: whole-volume percentiles rescaled to output_range.

        Kept so existing datasets stay reproducible. The anchors are computed
        over the whole FOV, whose foreground fraction ranges from 0.08 to 0.55
        across cases, so they track how much air is in frame rather than tissue
        intensity - that is what makes tissue medians vary from 0.42 to 0.60 by
        site.
        """
        vmin = np.percentile(image, self.percentiles[0])
        vmax = np.percentile(image, self.percentiles[1])
        scaling = [[vmin, vmax], [self.range[0], self.range[1]]]
        return self.rescale_linear(image, scaling, a_min=self.range[0], a_max=self.range[1])

    def normalize(self, image):
        if self.normalization == 'landmark':
            return self.landmark_normalize(image)
        elif self.normalization == 'percentile':
            return self.percentile_normalize(image)
        raise ValueError(f'unknown normalization: {self.normalization}')

    # ----------------------------------------------------------------------------------
    # get data
    # ----------------------------------------------------------------------------------
    def get_case(self, pid, case):
        path = self.case_df[
            (self.case_df['identifier'] == pid) &
            (self.case_df['case'] == case)
        ]['image_path'].iloc[0]

        try:
            # read and resample image
            ds = self.get_itk_from_path(path)
            # convert to numpy
            data = self.get_array_from_itk(ds)
            # resize
            zoom_fac = self.get_zoom_fac(pid, case)
            data = self.resize(data, zoom_fac)
            # bias correction, then normalize
            if self.bias_correction:
                data = self.correct_bias(data)
            data = self.normalize(data)
        except (Exception, ArithmeticError) as e:
            raise ValueError(f'{pid}-{case} failed: {e}')

        return data

    def to_disk(self, path):
        # prep output file and folder
        # ----------------------------------------
        path = Path(path)
        if path.exists():
            raise ValueError('output file exists')
        if not path.parent.exists():
            path.parent.mkdir(parents=True)
        # ----------------------------------------
        # save identifiers to csv
        disk_df = pd.DataFrame(
            columns=['identifier', 'case', 'n_frames', 'frame_rate']
        )
        # ----------------------------------------

        with h5py.File(path, 'w') as ff:
            for idx, row in self.case_df.iterrows():
                pid = row['identifier']
                case = row['case']
                rate = row['rate'] if not self.temporal_spacing else 1/self.temporal_spacing
                print(f'{pid}-{case}')
                try:
                    data = self.get_case(pid, case)
                    ff.create_dataset(
                        f'{pid}/{case}',
                        # float32 halves the file; the loader casts to float32 anyway
                        data=data.astype(np.float32)
                    )

                except (Exception, ArithmeticError) as e:
                    print(f'failed: {e}')
                    continue

                disk_df.loc[len(disk_df)] = [pid, case, data.shape[-1], rate]

        disk_df.to_csv(
            path.parent / (path.stem + '.csv'),
            index=False
        )

if __name__ == "__main__":
    output_folder = '/mnt/IML-Proj/public_datasets/TrackRAD2025/patches'
    spatial_size=224
    temporal_spacing=0.25
    normalization = 'landmark'          # 'landmark' (current) or 'percentile' (legacy)
    bias_correction = True              # N4, estimated once per case on the temporal mean
    zoom_order = 1                      # linear; cubic overshoots into negative intensities
    rescale_percentiles=[0.5, 99.5]     # percentile mode only
    output_range=[0, 1]                 # percentile mode only
    tissue_landmarks = (50, 95, 99.5)   # landmark mode: tissue percentiles to pin
    tissue_targets = (0.5, 0.85, 1.0)   # landmark mode: where they land
    file_path = './../../data/file_path.csv'

    sptl_str = f'size_{spatial_size}'
    temp_str = f'temp_space_{temporal_spacing}'.replace('.', 'd')
    if normalization == 'landmark':
        lm_str = '-'.join(f'p{x}' for x in tissue_landmarks)
        tg_str = '-'.join(str(x) for x in tissue_targets)
        scale_str = f'landmark_{lm_str}_to_{tg_str}'.replace('.', 'd')
        if bias_correction:
            scale_str += '_n4'
    else:
        scale_str = f'scale_{rescale_percentiles[0]}-{rescale_percentiles[1]}'\
            f'_to_{output_range[0]}-{output_range[1]}'.replace('.', 'd')
    region = False

    pg = GetPatches(
        file_path=file_path,
        spatial_size=spatial_size,
        temporal_spacing=temporal_spacing,
        rescale_percentiles=rescale_percentiles,
        output_range=output_range,
        normalization=normalization,
        tissue_landmarks=tissue_landmarks,
        tissue_targets=tissue_targets,
        bias_correction=bias_correction,
        zoom_order=zoom_order,
    )

    if region:
        output_file = (Path(output_folder) / f'{region}_{sptl_str}_{temp_str}_{scale_str}') / 'patches.h5'
        pg.case_df = pg.case_df[pg.case_df['region'] == region]
    else:
        output_file = (Path(output_folder) / f'all_cases_{sptl_str}_{temp_str}_{scale_str}') / 'patches.h5'

    # testing
    #pg.case_df = pg.case_df.iloc[:3]

    pg.to_disk(output_file)

    # save scripts for reproducibility
    for f in [__file__]:
        content = Path(f).read_text()
        path = Path(output_file).parent / Path(f).name
        with open(path, 'w') as dst:
            dst.write(content)
