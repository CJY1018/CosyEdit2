# CosyEdit2: Speech-Editing-Oriented Reinforcement Learning Unlocks Better Zero-Shot TTS

## Highlight 🔥

**CosyEdit2** is a speech editing model built upon **CosyVoice2**, extending our previous work [CosyEdit](https://github.com/CJY1018/CosyEdit).

🎉 **Our CosyEdit2 paper has been accepted to AAAI 2027!**

<p align="center" style="margin-bottom:8px;">
    <img src="./asset/CosyEdit2Logo.png" width="320">
</p>

<p align="center">
    <a href="https://cjy1018.github.io/CosyEdit2DemoPage/" target="_blank">🎧 Demo Page</a>
    &nbsp;&nbsp;|&nbsp;&nbsp;
    <a href="https://arxiv.org/abs/2605.25930" target="_blank">📜 Paper</a>
    &nbsp;&nbsp;|&nbsp;&nbsp;
    <a href="https://huggingface.co/CJY/CosyEdit2" target="_blank">🤗 HuggingFace</a>
    &nbsp;&nbsp;|&nbsp;&nbsp;
    <a href="https://www.modelscope.cn/models/CJY1018/CosyEdit2" target="_blank">🤖 ModelScope</a>
</p>

### Key Features

- **Editing-Oriented GRPO 🎯**: Reward-driven post-training over target-speech-free data. Shifts LLM optimization from token-level SFT supervision to waveform-level reward-model judgment.
- **Unified Speech Synthesis & Editing 🔁**: One model, two capabilities—with editing-oriented GRPO even unlocking better zero-shot TTS.
- **Flexible Vocoder Support 🔊**: Plug-and-play vocoder composition—pair the editing-trained BigVGAN for faithful in-the-wild editing with the native HiFT-GAN for clean zero-shot TTS.


## Install

### Clone and install

- Clone the repo with its Matcha-TTS and BigVGAN submodules:
    ``` sh
    git clone --recursive https://github.com/CJY1018/CosyEdit2.git
    # If you failed to clone the submodule due to network failures, please run the following command until success
    cd CosyEdit2
    git submodule update --init --recursive
    ```

- Install Conda: please see https://docs.conda.io/en/latest/miniconda.html
- Create Conda env:

    ``` sh
    conda create -n cosyedit2 -y python=3.10
    conda activate cosyedit2
    pip install -r requirements.txt

    # If you encounter sox compatibility issues
    # ubuntu
    sudo apt-get install sox libsox-dev
    # centos
    sudo yum install sox sox-devel
    ```

### Model download

You can download the pretrained models by running the following code. The pretrained models will be saved in `pretrained_models` directory.

``` python
# modelscope SDK model download
from modelscope import snapshot_download
snapshot_download('CJY1018/CosyEdit2', local_dir='pretrained_models/CosyEdit2')

# for oversea users, huggingface SDK model download
from huggingface_hub import snapshot_download
snapshot_download('CJY/CosyEdit2', local_dir='pretrained_models/CosyEdit2')
```

For the original HiFT vocoder, provide `hift.pt` and set `vocoder='hiftgan'` instead. The BigVGAN configuration and checkpoint paths can also be specified explicitly with `bigvgan_config_path` and `bigvgan_model_path` in `AutoModel(...)`.

Use the configuration and compatible resources supplied with the CosyEdit2 release; downloading an unmodified CosyVoice model alone does not enable CosyEdit2 speech editing.

### Basic Usage
Follow the code in `example.py` for detailed usage of CosyEdit2.
```sh
python example.py
```

💡 CosyEdit2 is fully compatible with the [CosyVoice](https://github.com/QwenAudio/CosyVoice) codebase. This repository supports both speech synthesis/editing with CosyEdit2 and speech synthesis using the original CosyVoice TTS models.

## Limitations

Following the setting in our paper, the released BigVGAN vocoder was trained for only 460k steps and remains underfit. As a result, generated audio may occasionally exhibit abrupt discontinuities or metallic, robotic-sounding artifacts.

If you need to train your own BigVGAN for CosyVoice2/CosyEdit2, use the [official NVIDIA BigVGAN code](https://github.com/NVIDIA/BigVGAN) and `pretrained_models/CosyEdit2/config.json` as references, initialize from [`nvidia/bigvgan_v2_22khz_80band_256x`](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x), and follow the training procedure described in the [CosyEdit2 paper](https://arxiv.org/abs/2605.25930).

## Acknowledge
We thank the following open-source projects for their support:

1. We borrowed a lot of code from [CosyVoice](https://github.com/FunAudioLLM/CosyVoice).
2. We borrowed a lot of code from [BigVGAN](https://github.com/NVIDIA/BigVGAN).
3. We borrowed a lot of code from [WeNet](https://github.com/wenet-e2e/wenet).

## Citations
If you find CosyEdit2 useful in your research, please consider citing our paper:

``` bibtex
@article{chen2026cosyedit2,
  title={CosyEdit2: Speech-Editing-Oriented Reinforcement Learning Unlocks Better Zero-Shot TTS},
  author={Chen, Junyang and Jia, Yuhang and Wang, Hui and Zhou, Jiaming and Gan, Yongchang and Qin, Yong},
  journal={arXiv preprint arXiv:2605.25930},
  year={2026}
}

@article{chen2026cosyedit,
  title={CosyEdit: Unlocking End-to-End Speech Editing Capability from Zero-Shot Text-to-Speech Models},
  author={Chen, Junyang and Jia, Yuhang and Wang, Hui and Zhou, Jiaming and Han, Yaxin and Feng, Mengying and Qin, Yong},
  journal={arXiv preprint arXiv:2601.05329},
  year={2026}
}
```

## Disclaimer
The content provided above is for academic purposes only and is intended to demonstrate technical capabilities. Some examples are sourced from the internet. If any content infringes on your rights, please contact us to request its removal.
