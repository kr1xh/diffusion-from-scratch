# diffusion-from-scratch

A diffusion model written from scratch in NumPy on a laptop CPU. It reuses the autograd engine from [gpt-from-scratch](https://github.com/kr1xh/gpt-from-scratch), adds a transformer denoiser in the DiT style, and trains and samples class-conditional MNIST digits. Every study is measured against PyTorch or against a stated reference, and every number in the report regenerates from a command.

Work in progress. The design is in [docs/design.md](docs/design.md).
