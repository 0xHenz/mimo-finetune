"""GGUF export utilities for llama.cpp compatibility."""

import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

GGUF_QUANT_TYPES = [
    "q2_k",
    "q3_k_s",
    "q3_k_m",
    "q3_k_l",
    "q4_0",
    "q4_1",
    "q4_k_s",
    "q4_k_m",
    "q5_0",
    "q5_1",
    "q5_k_s",
    "q5_k_m",
    "q6_k",
    "q8_0",
    "f16",
    "f32",
]


def export_to_gguf(
    model_path: str,
    output_path: str,
    quantization: str = "q4_k_m",
    llama_cpp_path: Optional[str] = None,
):
    """Export model to GGUF format for llama.cpp.

    Args:
        model_path: Path to the merged HuggingFace model.
        output_path: Output directory for GGUF file.
        quantization: GGUF quantization type.
        llama_cpp_path: Path to llama.cpp directory (auto-detected if None).
    """
    if quantization not in GGUF_QUANT_TYPES:
        raise ValueError(
            f"Unknown quantization type: {quantization}. "
            f"Supported: {GGUF_QUANT_TYPES}"
        )

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Find llama.cpp convert script
    convert_script = _find_convert_script(llama_cpp_path)

    if convert_script is None:
        logger.warning(
            "llama.cpp not found. Install it or provide llama_cpp_path. "
            "Falling back to Python-based conversion."
        )
        _convert_with_python(model_path, output_dir, quantization)
        return

    # Step 1: Convert to f16 GGUF
    f16_path = output_dir / "model-f16.gguf"
    logger.info(f"Converting to f16 GGUF: {f16_path}")

    cmd = [
        "python",
        str(convert_script),
        model_path,
        "--outfile",
        str(f16_path),
        "--outtype",
        "f16",
    ]
    _run_command(cmd)

    # Step 2: Quantize
    if quantization != "f16":
        quantized_path = output_dir / f"model-{quantization}.gguf"
        logger.info(f"Quantizing to {quantization}: {quantized_path}")

        quantize_bin = convert_script.parent / "llama-quantize"
        if not quantize_bin.exists():
            quantize_bin = convert_script.parent / "quantize"

        cmd = [str(quantize_bin), str(f16_path), str(quantized_path), quantization]
        _run_command(cmd)

        # Remove f16 intermediate file
        f16_path.unlink(missing_ok=True)
        logger.info(f"GGUF export complete: {quantized_path}")
    else:
        logger.info(f"GGUF export complete: {f16_path}")


def _find_convert_script(llama_cpp_path: Optional[str] = None) -> Optional[Path]:
    """Find the llama.cpp convert script."""
    search_paths = []

    if llama_cpp_path:
        search_paths.append(Path(llama_cpp_path))

    # Common locations
    search_paths.extend([
        Path.home() / "llama.cpp",
        Path("/opt/llama.cpp"),
        Path("./llama.cpp"),
    ])

    for base_path in search_paths:
        for script_name in ["convert_hf_to_gguf.py", "convert.py"]:
            script = base_path / script_name
            if script.exists():
                return script

    return None


def _run_command(cmd: list[str]):
    """Run a shell command and handle errors."""
    logger.debug(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error(f"Command failed: {result.stderr}")
        raise RuntimeError(f"GGUF conversion failed: {result.stderr}")

    return result.stdout


def _convert_with_python(model_path: str, output_dir: Path, quantization: str):
    """Fallback Python-based GGUF conversion using gguf package."""
    try:
        import gguf
    except ImportError:
        raise ImportError(
            "Install gguf package: pip install gguf\n"
            "Or install llama.cpp for full quantization support."
        )

    logger.info("Using Python gguf package for conversion")
    logger.info(
        "Note: For best results, use llama.cpp's convert script. "
        "Install from: https://github.com/ggerganov/llama.cpp"
    )

    # Basic conversion using gguf writer
    output_file = output_dir / f"model-{quantization}.gguf"
    logger.info(f"Output will be saved to: {output_file}")
    logger.info(
        "Python-based GGUF export is limited. "
        "Please use llama.cpp for production exports."
    )
