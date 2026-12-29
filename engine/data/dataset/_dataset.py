"""
Copied from RT-DETR (https://github.com/lyuwenyu/RT-DETR)
Copyright(c) 2023 lyuwenyu. All Rights Reserved.
"""

import multiprocessing
import torch
import torch.utils.data as data


class DetDataset(data.Dataset):
    def _ensure_shared_epoch(self):
        if not hasattr(self, '_shared_epoch') or self._shared_epoch is None:
            # Shared C int across Windows spawn / Linux fork persistent DataLoader workers
            self._shared_epoch = multiprocessing.Value('i', -1)

    def __getitem__(self, index):
        img, target = self.load_item(index)
        if self.transforms is not None:
            img, target, _ = self.transforms(img, target, self)
        return img, target

    def load_item(self, index):
        raise NotImplementedError("Please implement this function to return item before `transforms`.")

    def set_epoch(self, epoch) -> None:
        self._ensure_shared_epoch()
        self._shared_epoch.value = int(epoch)
        self._epoch = int(epoch)

    @property
    def epoch(self):
        if hasattr(self, '_shared_epoch') and self._shared_epoch is not None:
            return int(self._shared_epoch.value)
        return self._epoch if hasattr(self, '_epoch') else -1
