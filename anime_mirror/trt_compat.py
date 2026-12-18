"""TensorRT 10+ support for StreamDiffusion's engine runtime.

StreamDiffusion was written for TensorRT 8/9. TensorRT 10 removed the "binding" API
(get_binding_shape, binding_is_input, set_binding_shape, ...), which StreamDiffusion only uses in
`Engine.allocate_buffers`. We replace that one method at runtime with the named-tensor API
(num_io_tensors / get_tensor_name / set_input_shape) instead of editing the installed package.
Engine building (ONNX export + polygraphy) and inference (execute_async_v3) already work on 10.x.

The replacement also reuses buffers between frames instead of reallocating them every call.
"""

from __future__ import annotations


def make_allocate_buffers(trt, dtype_map, torch):
    """Build a TensorRT-10-style `Engine.allocate_buffers` (module objects injected for testability)."""

    def allocate_buffers(self, shape_dict=None, device="cuda"):
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if shape_dict and name in shape_dict:
                shape = tuple(shape_dict[name])
            else:
                shape = tuple(self.engine.get_tensor_shape(name))
            dtype = dtype_map[trt.nptype(self.engine.get_tensor_dtype(name))]
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.context.set_input_shape(name, shape)
            existing = self.tensors.get(name)
            if existing is None or tuple(existing.shape) != shape or existing.dtype != dtype:
                self.tensors[name] = torch.empty(shape, dtype=dtype, device=device)

    return allocate_buffers


def accelerate(stream, engine_dir: str, height: int, width: int, use_cuda_graph: bool = False,
               all_tactics: bool = False):
    """Our replacement for StreamDiffusion's `accelerate_with_tensorrt`.

    Upstream unpacks `engine_build_options` as keyword arguments into `compile_unet()`, which only
    accepts them as a dict, so any option besides opt_batch_size (e.g. the resolution) crashes.
    This version passes them correctly and sizes each engine for what img2img actually runs:
    UNet at the denoising batch (steps x frames), VAE encoder/decoder at the frame batch (1).
    Engines are static-shape at height x width.
    """
    import gc
    import os

    import torch
    from polygraphy import cuda
    from streamdiffusion.acceleration.tensorrt import (
        TorchVAEEncoder,
        compile_unet,
        compile_vae_decoder,
        compile_vae_encoder,
    )
    from streamdiffusion.acceleration.tensorrt.builder import create_onnx_path
    from streamdiffusion.acceleration.tensorrt.engine import AutoencoderKLEngine, UNet2DConditionModelEngine
    from streamdiffusion.acceleration.tensorrt.models import VAE, UNet, VAEEncoder

    unet_batch = stream.trt_unet_batch_size
    vae_batch = stream.frame_bff_size
    # build_all_tactics lets TensorRT also try cuBLAS/cuDNN kernels (upstream disables them).
    shape_opts = {"opt_image_height": height, "opt_image_width": width, "build_all_tactics": all_tactics}

    text_encoder, unet, vae = stream.text_encoder, stream.unet, stream.vae
    del stream.unet, stream.vae, stream.pipe.unet, stream.pipe.vae
    vae_config, vae_dtype = vae.config, vae.dtype
    unet.to(torch.device("cpu"))  # free VRAM for the build; each compile step moves its model back
    vae.to(torch.device("cpu"))
    gc.collect()
    torch.cuda.empty_cache()

    onnx_dir = os.path.join(engine_dir, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    unet_path = os.path.join(engine_dir, "unet.engine")
    enc_path = os.path.join(engine_dir, "vae_encoder.engine")
    dec_path = os.path.join(engine_dir, "vae_decoder.engine")

    if not os.path.exists(unet_path):
        model = UNet(fp16=True, device=stream.device, max_batch_size=unet_batch, min_batch_size=unet_batch,
                     embedding_dim=text_encoder.config.hidden_size, unet_dim=unet.config.in_channels)
        compile_unet(unet, model, create_onnx_path("unet", onnx_dir, opt=False),
                     create_onnx_path("unet", onnx_dir, opt=True), unet_path,
                     opt_batch_size=unet_batch, engine_build_options=shape_opts)
    del unet
    gc.collect()
    torch.cuda.empty_cache()

    if not os.path.exists(dec_path):
        vae.forward = vae.decode
        model = VAE(device=stream.device, max_batch_size=vae_batch, min_batch_size=vae_batch)
        compile_vae_decoder(vae, model, create_onnx_path("vae_decoder", onnx_dir, opt=False),
                            create_onnx_path("vae_decoder", onnx_dir, opt=True), dec_path,
                            opt_batch_size=vae_batch, engine_build_options=shape_opts)
        del vae.forward
    if not os.path.exists(enc_path):
        encoder = TorchVAEEncoder(vae).to(torch.device("cuda"))
        model = VAEEncoder(device=stream.device, max_batch_size=vae_batch, min_batch_size=vae_batch)
        compile_vae_encoder(encoder, model, create_onnx_path("vae_encoder", onnx_dir, opt=False),
                            create_onnx_path("vae_encoder", onnx_dir, opt=True), enc_path,
                            opt_batch_size=vae_batch, engine_build_options=shape_opts)
    del vae
    gc.collect()
    torch.cuda.empty_cache()

    cuda_stream = cuda.Stream()
    # CUDA graphs replay each engine as one recorded launch. Safe because our allocate_buffers keeps
    # the same buffers (addresses) between frames and the engines are static-shape.
    stream.unet = UNet2DConditionModelEngine(unet_path, cuda_stream, use_cuda_graph=use_cuda_graph)
    stream.vae = AutoencoderKLEngine(enc_path, dec_path, cuda_stream, stream.pipe.vae_scale_factor,
                                     use_cuda_graph=use_cuda_graph)
    stream.vae.config = vae_config
    stream.vae.dtype = vae_dtype
    gc.collect()
    torch.cuda.empty_cache()
    return stream


def trt_major_version() -> int:
    import tensorrt as trt

    return int(trt.__version__.split(".")[0])


def apply() -> bool:
    """Patch StreamDiffusion for TensorRT >= 10. Safe to call repeatedly. Returns True if patched."""
    import tensorrt as trt
    import torch

    if trt_major_version() < 10:
        return False
    from streamdiffusion.acceleration.tensorrt import utilities

    if getattr(utilities.Engine, "_anime_mirror_trt10", False):
        return True
    utilities.Engine.allocate_buffers = make_allocate_buffers(trt, utilities.numpy_to_torch_dtype_dict, torch)
    utilities.Engine._anime_mirror_trt10 = True
    return True
