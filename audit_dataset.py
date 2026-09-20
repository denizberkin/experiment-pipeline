from audit_utils import audit_file_loading, audit_dataset_wrapper
audit_dataset_wrapper(__file__)
# PLEASE DO NOT EDIT THE FIRST THREE LINES
# The following code may be edited, but please ensure the function
# audit_utils.audit_file_loading is called before loading the file
# each time.
#
# MRIxFields2026 Data Integrity Policy, Rule I.2 -- official Dataset Wrapper, adapted.
#
# The two example classes the organizers ship (PairedDatasetAudit / UnpairedDatasetAudit)
# do not match this project's loaders: Task 3 training draws from three dataset classes in
# mrixfields/data/cached_dataset.py (unpaired retrospective slices for the masked-image
# pretraining, paired prospective slices for the single-contrast fine-tune, and the
# four-channel multi-contrast pairs for the final fine-tune), and the preprocessing step
# reads the original NIfTI volumes. Rather than re-implement those classes here, this file
# owns the two functions through which EVERY file read in the project passes:
#
#     load_image(path)  -- one preprocessed 2D slice (.npz)   -> np.ndarray (H, W) float32
#     load_volume(path) -- one original NIfTI volume (.nii.gz) -> (np.ndarray, affine)
#
# Both call audit_file_loading() before touching the file, so the dataset-access log
# receives the absolute path (which carries the original subject id), the size, the
# fingerprint and the checksum for every load. The dataset classes themselves import
# these through mrixfields.audit and have no other way to read a file.

from pathlib import Path

import numpy as np


def load_image(path):
    """Read one cached slice (npz written by scripts/preprocess.py), recording the access."""
    path = Path(path)
    audit_file_loading(path)
    return np.load(path)["image"]


def load_volume(path):
    """Read one NIfTI volume in RAS+ canonical orientation, recording the access.

    Mirrors mrixfields.data.utils.load_nifti exactly (same reorientation, same dtype) so
    the slices scripts/preprocess.py extracts are identical whether or not the audit is on.
    """
    import nibabel as nib

    path = Path(path)
    audit_file_loading(path)
    image = nib.as_closest_canonical(nib.load(str(path)))
    return image.get_fdata(dtype=np.float32), image.affine
