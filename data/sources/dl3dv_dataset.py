# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os

from data.sources.acid_dataset import AcidDataset


class Dl3dvDataset(AcidDataset):
    # DL3DV is stored in the same re10k/acid format (process_data.py output):
    #   {split}/full_list.txt, {split}/images/<scene>/*.png, {split}/metadata/<scene>.json
    # so it reuses AcidDataset's loaders; only the data root differs.
    if os.path.exists("/home/jovyan/sungpyo/dataset/lagernvs/dl3dv"):
        ROOT_PATH = "/home/jovyan/sungpyo/dataset/lagernvs/dl3dv"
    elif os.path.exists("/home/ksp/NVS/dataset/lagernvs/dl3dv"):
        ROOT_PATH = "/home/ksp/NVS/dataset/lagernvs/dl3dv"
    else:
        ROOT_PATH = os.environ.get("LAGERNVS_DATA_ROOT", "./data") + "/dl3dv"
