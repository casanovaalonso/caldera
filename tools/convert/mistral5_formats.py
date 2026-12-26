"""Numerical transport formats consumed by Caldera's Mistral5 HIP/CUDA reader.

Dense type 46 rows contain 132 bytes per 128 values: four UE8M0 scale bytes,
then 128 E4M3 codes, in logical column order. Native MXFP4 type 39 rows contain
17 bytes per 32 values: a UE8M0 scale and sixteen split-half nibble pairs.

The shared checkpoint encoders own rounding/packing; this module validates the
Mistral-native inputs and preserves supplied dense fake-quantization scales.
It does not load a model, change source arrays or invoke a device runtime.
"""

import numpy as np

import checkpoint as C
import checkpoint_ernie55 as E
import checkpoint_qwen35 as Q
import model_sections as S


MXFP8, MXFP4 = 46, 39


def encode_mxfp8(values: np.ndarray, scales: np.ndarray | None = None) -> bytes:
    """Encode float32 [rows,K] into type-46 rows, without padding (K % 128 == 0).

    With ``scales`` [rows,K/32] float32, retain the checkpoint's positive
    power-of-two scale per group and round values/scale to nearest E4M3, ties
    to even, saturating at 448. This is the native dense fake-quantization
    contract; recomputing a scale can change the published model's values.

    Without scales, use the common encoder's smallest enclosing power-of-two
    scale. This is one new rounding of an unscaled BF16/F32 source matrix.
    As in that encoder, rounded signed zero is canonicalized to positive zero.
    """
    values = np.asarray(values)
    if (values.dtype != np.float32 or values.ndim != 2 or not all(values.shape)
            or values.shape[1] % 128):
        raise S.ConvertError("MXFP8 needs nonempty float32 [rows,K] with K divisible by 128")
    if not np.isfinite(values).all():
        raise S.ConvertError("MXFP8 source contains nonfinite values")
    if scales is None:
        return C.mxfp8_matrix(values)
    scales = np.asarray(scales)
    rows, cols = values.shape
    if (scales.dtype != np.float32 or scales.shape != (rows, cols // 32)
            or not np.isfinite(scales).all() or (scales <= 0).any()):
        raise S.ConvertError("MXFP8 scales need positive finite float32 [rows,K/32]")
    mantissa, exponent = np.frexp(scales.astype(np.float64))
    exponent -= 1
    if (mantissa != .5).any() or (exponent < -127).any() or (exponent > 127).any():
        raise S.ConvertError("MXFP8 scales must be exact UE8M0 powers of two (2^-127..2^127)")
    groups = values.reshape(rows, cols // 32, 32).astype(np.float64)
    codes = Q.e4m3_round(np.ldexp(groups, -exponent[..., None])).reshape(rows, cols)
    return C.mxfp8_rows(codes, (exponent + 127).astype(np.uint8)).tobytes()


def repack_mxfp4(weight: np.ndarray, scales: np.ndarray) -> bytes:
    """Losslessly repack native MTP expert U8 weights/scales into type-39 rows.

    Source weight [rows,K/2] stores logical columns 2i/2i+1 in low/high nibbles.
    Destination low/high nibbles store columns j/j+16 of each 32-value block.
    Exponent bytes and all E2M1 nibbles, including signed-zero codes, are kept.
    A source UE8M0 exponent 255 is reserved for NaN and cannot be imported.
    """
    weight, scales = np.asarray(weight), np.asarray(scales)
    if (weight.dtype != np.uint8 or weight.ndim != 2 or not all(weight.shape)
            or weight.shape[1] % 16 or scales.dtype != np.uint8
            or scales.shape != (weight.shape[0], weight.shape[1] // 16)):
        raise S.ConvertError("MXFP4 needs U8 [rows,K/2] and U8 [rows,K/32], K divisible by 32")
    if (scales == 255).any():
        raise S.ConvertError("MXFP4 source contains a reserved UE8M0 NaN scale")
    return E.mxfp4_rows(weight, scales).tobytes()
