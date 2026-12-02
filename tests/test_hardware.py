from oblivion.hardware import HardwareProfile, recommended_model_targets, runtime_defaults, starter_quantization


def test_starter_quantization_adapts_to_available_hardware():
    modest = HardwareProfile("CPU", 4, 8, 8, "", 0)
    capable = HardwareProfile("CPU", 12, 24, 32, "RTX", 16)

    assert starter_quantization(modest) == "Q4_K_M"
    assert starter_quantization(capable) == "Q5_K_M"


def test_runtime_defaults_respect_memory_and_core_limits():
    low_memory = HardwareProfile("CPU", 4, 8, 8, "", 0)
    high_end = HardwareProfile("CPU", 24, 32, 64, "RTX", 16)

    assert runtime_defaults(low_memory) == {"threads": 2, "context_size": 4096}
    assert runtime_defaults(high_end) == {"threads": 16, "context_size": 16384}



def test_model_recommendations_use_free_vram_and_rank_best_fit_first():
    laptop_4090 = HardwareProfile("i9", 8, 24, 64, "RTX 4090 Laptop", 16, 15.2)
    high_vram = HardwareProfile("CPU", 16, 32, 64, "RTX", 24, 23.0)
    midrange = HardwareProfile("CPU", 8, 16, 32, "RTX", 12, 10.5)
    cpu_only = HardwareProfile("CPU", 4, 8, 8, "", 0, 0)

    assert recommended_model_targets(laptop_4090)[0].repo_id == "ggml-org/gpt-oss-20b-GGUF"
    assert recommended_model_targets(high_vram)[0].repo_id == "unsloth/Qwen3.8-27B-GGUF"
    assert recommended_model_targets(midrange)[0].repo_id == "SoAIHQ/Qwen3.5-9B-GGUF"
    assert recommended_model_targets(cpu_only)[0].repo_id == "Qwen/Qwen3-4B-GGUF"


def test_recommendations_fall_back_when_free_vram_is_lower_than_total():
    constrained = HardwareProfile("CPU", 8, 16, 64, "RTX", 16, 11.0)
    assert recommended_model_targets(constrained)[0].repo_id == "SoAIHQ/Qwen3.5-9B-GGUF"
