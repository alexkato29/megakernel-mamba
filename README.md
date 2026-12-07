# Megakernel Mamba
A from-scratch CUDA implementation of [Mamba-2](https://arxiv.org/abs/2405.21060) decode, built to be the lowest batch-1 latency I can get out of a single NVIDIA B200. **This is a work in progress.**

## What I'm Actively Working On
I'm moving the whole model into a single megakernel. Each SM keeps a particular slice of the current layer's weights in shared memory and, while that layer runs, TMA loads the next layer's slice into a second buffer.

Once done, I plan to add prefill support to rapidly build the recurrent state on the GPU.
