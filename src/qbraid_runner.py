"""
Smart qBraid simulator router for SolvPipe-Q / AmorphSkin-Q:
1. Uses 'qbraid:qbraid:sim:qir-sv' when ONLINE and queue_depth() == 0 (12s timeout).
2. Fails over to NVIDIA GH200 'qbraid:qbraid:sim:gpu-sv' (25 free/UTC day) if queued or slow.
3. Falls back to GH200 'qbraid:qbraid:sim:gpu-tn' exact mode (25 more free/UTC day) if gpu-sv quota is full.
4. Appends every completed Job ID to data/job_log.jsonl for README verification.
"""
from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from qiskit import ClassicalRegister, QuantumCircuit, qasm3
from qbraid.runtime import QbraidProvider

try:
    from qbraid.runtime.exceptions import JobStateError
except ImportError:
    JobStateError = RuntimeError


def circuit_to_qasm3(qc: QuantumCircuit | str) -> str:
    """Convert a Qiskit circuit to a barrier-free OpenQASM 3 string."""
    if isinstance(qc, str):
        return qc
    work = qc.copy()
    if work.num_clbits == 0:
        creg = ClassicalRegister(work.num_qubits, "c")
        work.add_register(creg)
        work.measure(range(work.num_qubits), range(work.num_qubits))
    return qasm3.dumps(work)


def _is_online(device) -> bool:
    st = device.status()
    return getattr(st, "name", str(st)).upper() == "ONLINE"


def _log_job(record: dict, log_path: str = "data/job_log.jsonl") -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def run_smart_sim(
    qc: QuantumCircuit | str,
    shots: int = 200,
    name: str = "solvpipe-sim",
    qir_timeout_s: int = 12,
    gpu_timeout_s: int = 45,
    force_gpu: bool = False,
) -> tuple[dict[str, int], str, str]:
    """Return (counts, job_id, device_id_used) with automatic GH200 failover."""
    qasm_str = circuit_to_qasm3(qc)
    provider = QbraidProvider()

    # 1. Try CPU statevector first only when unqueued
    if not force_gpu:
        qir_id = "qbraid:qbraid:sim:qir-sv"
        qir = provider.get_device(qir_id)
        try:
            q_depth = qir.queue_depth()
        except Exception:
            q_depth = 999

        if _is_online(qir) and q_depth == 0:
            job = qir.run(qasm_str, shots=shots, name=name)
            print(f"[qir-sv | queue=0] Submitted {job.id}", flush=True)
            try:
                job.wait_for_final_state(timeout=qir_timeout_s, poll_interval=2)
                res = job.result()
                if res.success:
                    counts = res.data.get_counts()
                    _log_job({
                        "ts_utc": datetime.now(timezone.utc).isoformat(),
                        "device": qir_id,
                        "job_id": job.id,
                        "name": name,
                        "shots": shots,
                        "counts": counts,
                    })
                    return counts, job.id, qir_id
            except (TimeoutError, JobStateError):
                print(
                    f"[qir-sv] Stalled >{qir_timeout_s}s; switching to GH200 gpu-sv...",
                    flush=True,
                )
                try:
                    job.cancel()
                except Exception:
                    pass
        else:
            print(
                f"[qir-sv] Busy (queue_depth={q_depth}); routing to GH200 gpu-sv...",
                flush=True,
            )

    # 2. Failover to NVIDIA GH200 gpu-sv, then gpu-tn (exact contraction)
    gpu_candidates = [
        ("qbraid:qbraid:sim:gpu-sv", None),
        ("qbraid:qbraid:sim:gpu-tn", {"method": "exact"}),
    ]
    last_err = None
    for gpu_id, rt_opts in gpu_candidates:
        try:
            gpu_dev = provider.get_device(gpu_id)
            run_kwargs = {"shots": shots, "name": name}
            if rt_opts is not None:
                run_kwargs["runtime_options"] = rt_opts
            job = gpu_dev.run(qasm_str, **run_kwargs)
            print(f"[{gpu_id}] Submitted {job.id}", flush=True)
            job.wait_for_final_state(timeout=gpu_timeout_s, poll_interval=2)
            res = job.result()
            if not res.success:
                raise RuntimeError(res.details.get("status_message", "GPU job failed"))
            counts = res.data.get_counts()
            _log_job({
                "ts_utc": datetime.now(timezone.utc).isoformat(),
                "device": gpu_id,
                "job_id": job.id,
                "name": name,
                "shots": shots,
                "counts": counts,
            })
            return counts, job.id, gpu_id
        except Exception as exc:
            last_err = exc
            print(f"[{gpu_id}] Fallback triggered ({exc})...", flush=True)

    raise RuntimeError(f"All free simulators busy or out of daily quota: {last_err}")
