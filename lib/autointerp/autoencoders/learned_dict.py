from abc import ABC, abstractmethod

from jaxtyping import Float
import torch
from torch import Tensor


class LearnedDict(ABC):
    n_feats: int
    activation_size: int

    @abstractmethod
    def get_learned_dict(self) -> Float[Tensor, "_n_dict_components _activation_size"]:
        pass

    @abstractmethod
    def encode(
        self, batch: Float[Tensor, "_batch_size _activation_size"]
    ) -> Float[Tensor, "_batch_size _n_dict_components"]:
        pass

    @abstractmethod
    def to_device(self, device):
        pass

    def decode(
        self, code: Float[Tensor, "_batch_size _n_dict_components"]
    ) -> Float[Tensor, "_batch_size _activation_size"]:
        learned_dict = self.get_learned_dict()
        x_hat = torch.einsum("nd,bn->bd", learned_dict, code)
        return x_hat

    def center(
        self, batch: Float[Tensor, "_batch_size _activation_size"]
    ) -> Float[Tensor, "_batch_size _activation_size"]:
        # overloadable method to center the batch for the (otherwise) linear model
        return batch

    def uncenter(
        self, batch: Float[Tensor, "_batch_size _activation_size"]
    ) -> Float[Tensor, "_batch_size _activation_size"]:
        # inverse of `center`
        return batch

    def predict(
        self, batch: Float[Tensor, "_batch_size _activation_size"]
    ) -> Float[Tensor, "_batch_size _activation_size"]:
        batch_centered = self.center(batch)
        c = self.encode(batch_centered)
        x_hat_centered = self.decode(c)
        x_hat = self.uncenter(x_hat_centered)
        return x_hat

    def n_dict_components(self):
        return self.get_learned_dict().shape[0]


class UntiedSAE(LearnedDict):
    def __init__(self, encoder, decoder, encoder_bias):
        self.encoder = encoder
        self.decoder = decoder
        self.encoder_bias = encoder_bias
        self.n_feats, self.activation_size = self.encoder.shape

    def get_learned_dict(self):
        norms = torch.norm(self.decoder, 2, dim=-1)
        return self.decoder / torch.clamp(norms, 1e-8)[:, None]

    def to_device(self, device):
        self.encoder = self.encoder.to(device)
        self.decoder = self.decoder.to(device)
        self.encoder_bias = self.encoder_bias.to(device)

    def encode(self, batch):
        c = torch.einsum("nd,bd->bn", self.encoder, batch)
        c = c + self.encoder_bias
        c = torch.clamp(c, min=0.0)
        return c
