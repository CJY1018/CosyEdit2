import os
import sys

import torch


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
BIGVGAN_DIR = os.path.abspath('{}/../../third_party/BigVGAN'.format(ROOT_DIR))


class BigVGANVocoder(torch.nn.Module):

    def __init__(self, config_path, use_cuda_kernel=False):
        super(BigVGANVocoder, self).__init__()
        if not os.path.isfile(config_path):
            raise FileNotFoundError('BigVGAN config not found: {}'.format(config_path))

        # Only load BigVGAN when this vocoder is selected.
        if not os.path.isfile(os.path.join(BIGVGAN_DIR, 'bigvgan.py')):
            raise FileNotFoundError(
                f'BigVGAN submodule is missing at {BIGVGAN_DIR}. Run '
                'git submodule update --init --recursive from the repository root.'
            )
        if BIGVGAN_DIR not in sys.path:
            sys.path.append(BIGVGAN_DIR)
        from bigvgan import BigVGAN, load_hparams_from_json

        h = load_hparams_from_json(str(config_path))
        # CosyVoice checkpoints store resblock as an integer while BigVGAN expects a string.
        h.resblock = str(h.resblock)

        self.config_path = str(config_path)
        self.sample_rate = int(h.sampling_rate)
        self.hop_size = int(h.hop_size)
        self.generator = BigVGAN(h, use_cuda_kernel=use_cuda_kernel)

    def forward(self, speech_feat):
        return self.generator(speech_feat).squeeze(1)

    def inference(self, speech_feat, cache_source=None, **kwargs):
        with torch.inference_mode():
            # Flow inference returns inference tensors; clone them before sending
            # through BigVGAN to avoid autograd bookkeeping errors in Conv1d.
            speech = self.forward(speech_feat.clone())
        empty_source = speech_feat.new_zeros(speech_feat.shape[0], 1, 0)
        return speech, empty_source

    def load_state_dict(self, state_dict, strict=True, assign=False):
        if 'generator' in state_dict and isinstance(state_dict['generator'], dict):
            state_dict = state_dict['generator']
        elif all(isinstance(k, str) and k.startswith('generator.') for k in state_dict.keys()):
            state_dict = {k.replace('generator.', '', 1): v for k, v in state_dict.items()}
        return self.generator.load_state_dict(state_dict, strict=strict)
