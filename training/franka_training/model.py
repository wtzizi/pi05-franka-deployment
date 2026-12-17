"""Only override validation image augmentation; keep pinned upstream loss/architecture."""
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch


class FrankaPi05(PI0Pytorch):

    def _preprocess_observation(self, observation, *, train=True):
        # Pinned upstream forward hardcodes train=True, even after model.eval().
        return super()._preprocess_observation(observation, train=bool(train and self.training))
