# Oblivion runtime supervisor

## Purpose

The runtime supervisor is the persistent process foundation for Oblivion. It is separate from the PySide6 desktop application so Oblivion's runtime can remain alive when the chat window closes. The desktop application is an interface to the runtime, not its lifecycle owner.

The supervisor is being introduced incrementally. This first implementation establishes process ownership, lifecycle control, durable health status, and a heartbeat. It deliberately does not load a second language model or duplicate the desktop application's existing background workers.

## Current implementation

- The normal Windows launcher starts the supervisor before opening the desktop application.
- The supervisor runs in a detached process and continues after the desktop application exits.
- An operating-system file lock prevents two supervisor instances from running at once.
- Runtime state is written atomically to `%LOCALAPPDATA%\Oblivion\runtime_status.json`.
- The status record includes process ID, instance ID, start time, last heartbeat, current lifecycle state, and any fatal error.
- Every heartbeat publishes a bounded system snapshot: total CPU load, RAM and swap pressure, top resource-consuming processes, detected Oblivion desktop process, and NVIDIA GPU utilisation and VRAM when NVML exposes them.
- Unavailable hardware metrics are reported as unavailable or as monitor errors; a missing NVIDIA driver or unsupported NVML query does not stop the supervisor.
- Process command lines are inspected only in memory to identify the desktop process; they are not written to the status file. The published process list contains process names, PIDs, CPU percentages, and resident memory only.
- A stop request is scoped to the current instance, so an old request cannot stop a later runtime.
- Supervisor output is written to `%LOCALAPPDATA%\Oblivion\logs\runtime.log`.
- The process can be started, inspected, and stopped without opening the chat interface.

Commands from the project environment:

```powershell
.\.venv\Scripts\python.exe -m oblivion.runtime start
.\.venv\Scripts\python.exe -m oblivion.runtime status
.\.venv\Scripts\python.exe -m oblivion.runtime stop
```

The equivalent installed command is `oblivion-runtime`.

## Automated validation

The runtime lifecycle test suite exercises heartbeat publication, graceful stop, stale-state detection, single-instance ownership, and detached start/status/stop. The Windows CI job runs these lifecycle tests against the Windows-specific mutex implementation and parses the PowerShell launcher. These automated checks pass; they do not replace acceptance testing on the target Windows installation.

## Current boundaries

This is the lifecycle foundation, not yet the complete autonomous runtime.

- The supervisor maintains its lifecycle and health heartbeat and publishes lightweight system/process/GPU telemetry at the heartbeat interval.
- Monitoring is periodic polling, not yet a complete event stream. It does not yet track every application event, loaded model internals, connected services, or the desktop application's active task queue.
- It does not yet own model inference, task scheduling, perception, research, memory learning, or self-improvement.
- The desktop application still runs its existing timers and background workers.
- Conversational source review and autonomous self-improvement now share the project-scoped execution interface. It exposes architecture and runtime-health inspection, bounded project file listing/reading/search, isolated project validation, read-only Git diagnostics, and reversible CodeModEngine changes. The model selects structured actions and receives their actual results. This interface is currently hosted by the desktop application; the independent supervisor does not yet own its scheduling or recovery.
- The supervisor intentionally does not load another copy of the GGUF model. Running a second model process before inference ownership and resource coordination are designed would waste memory and could interfere with foreground chat.

## Desktop-friendly inference baseline

The desktop application now uses a conservative initial inference profile:

- CPU inference threads are capped at 8, even on high-core-count CPUs.
- llama.cpp prompt batches are reduced from 512 to 128 to smooth prefill bursts.
- A 16 GB GPU is no longer treated as having enough headroom for a 12.1 GB GPT-OSS-20B weight set; that model is recommended only when at least 20 GB of VRAM is free.
- A 16 GB GPU uses an 8K context recommendation rather than 16K.
- A valid, explicitly configured GGUF model is preserved at startup instead of being silently replaced by a new hardware recommendation.

These are conservative defaults, not a hard GPU utilisation limiter. The model is still fully GPU-offloaded when loaded, and token generation can still saturate GPU compute. Background completion now checks CPU and RAM pressure before starting, defers when CPU reaches 70% or RAM reaches 88% (or less than 3 GB is available), and uses two llama.cpp CPU threads when the binding supports runtime thread adjustment. Foreground streaming restores the configured thread count. This is a protective gate, not a complete continuous GPU/VRAM governor; the next resource-control increment must still enforce a configurable VRAM/compute budget without starving foreground applications or consuming excessive CPU through unnecessary layer offload.

- Closing the desktop window leaves the supervisor running. Closing Windows or terminating the supervisor process ends it; operating-system startup recovery and service installation are not part of this first increment.

Do not describe the current heartbeat as continuous environmental awareness or autonomous task execution. Those capabilities require the later runtime workstreams.

## Development sequence

1. Establish and validate the independent supervisor lifecycle on the target Windows installation.
2. Expand lightweight system and application monitoring into a durable event stream.
3. Build a live operational self-model from telemetry, model/provider state, capabilities, services, and active task state.
4. Introduce a shared inference/work coordinator so chat, perception, research, memory, and autonomous work cannot start competing model instances.
5. Transfer autonomous scheduling and execution from GUI timers into the persistent runtime.
6. Add restart recovery, richer diagnostics, and progressively broader autonomous capabilities.

The transfer should be incremental. Existing desktop capabilities must remain available while their runtime ownership changes. Do not remove the current GUI workers until equivalent runtime-managed paths are implemented and verified.

## Acceptance

The first runtime milestone is complete only after target-Windows validation confirms that the launcher starts exactly one supervisor, the supervisor remains alive after the chat window closes, status and heartbeat remain accurate, stop requests shut it down cleanly, and a subsequent launch can start it again. Automated unit tests are necessary but do not replace this machine-level acceptance test.
