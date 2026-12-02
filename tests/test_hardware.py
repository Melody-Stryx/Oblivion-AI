from oblivion.hardware import HardwareProfile, runtime_defaults, starter_quantization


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
