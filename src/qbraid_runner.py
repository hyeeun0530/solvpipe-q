"""
src/qbraid_runner.py
qBraid simulator router: qir-sv when online and unqueued, else gpu-sv, else gpu-tn.
Logs every completed job to data/job_log.jsonl.
VERIFY device IDs, the 'runtime_options' keyword and free-tier quotas with one test job first.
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

QIR_ID = "qbraid:qbraid:sim:qir-sv"
GPU_CANDIDATES = [("qbraid:qbraid:sim:gpu-sv", None), ("qbraid:qbraid:sim:gpu-tn", {"method": "exact"})]


def circuit_to_qasm3(qc: QuantumCircuit | str) -> str:
    """Qiskit circuit -> OpenQASM 3 with full measurement on all qubits."""
    if isinstance(qc, str):
        return qc
    work = qc.remove_final_measurements(inplace=False) if qc.num_clbits else qc.copy()
    work.add_register(ClassicalRegister(work.num_qubits, "c"))
    work.measure(range(work.num_qubits), range(work.num_qubits))
    return qasm3.dumps(work)


def _is_online(device) -> bool:
    st = device.status()
    return getattr(st, "name", str(st)).upper() == "ONLINE"


def _log_job(record: dict, log_path: str = "data/job_log.jsonl") -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _run_and_collect(device, device_id, qasm_str, shots, name, timeout_s, extra=None):
    job = device.run(qasm_str, shots=shots, name=name, **(extra or {}))
    print(f"[{device_id}] Submitted {job.id}", flush=True)
    try:
        job.wait_for_final_state(timeout=timeout_s, poll_interval=2)
    except (TimeoutError, JobStateError):
        try:
            job.cancel()
        except Exception:
            pass
        raise
    res = job.result()
    if not res.success:
        details = getattr(res, "details", {}) or {}
        raise RuntimeError(details.get("status_message", f"{device_id} job failed"))
    counts = res.data.get_counts()
    _log_job({"ts_utc": datetime.now(timezone.utc).isoformat(), "device": device_id, "job_id": job.id,
              "name": name, "shots": shots, "counts": counts})
    return counts, job.id


def run_smart_sim(qc, shots: int = 200, name: str = "amorphskin-sim",
                  qir_timeout_s: int = 12, gpu_timeout_s: int = 45, force_gpu: bool = False):
    """Return (counts, job_id, device_id). Check the bitstring order of `counts` before use."""
    qasm_str = circuit_to_qasm3(qc)
    provider = QbraidProvider()
    errors = []
    if not force_gpu:
        try:
            qir = provider.get_device(QIR_ID)
            try:
                depth = qir.queue_depth()
            except Exception:
                depth = None
            if _is_online(qir) and depth == 0:
                counts, jid = _run_and_collect(qir, QIR_ID, qasm_str, shots, name, qir_timeout_s)
                return counts, jid, QIR_ID
            print(f"[{QIR_ID}] Busy/unknown (queue_depth={depth}); trying GPU...", flush=True)
        except Exception as exc:
            errors.append(f"{QIR_ID}: {exc}")
            print(f"[{QIR_ID}] Failed ({exc}); trying GPU...", flush=True)
    for gpu_id, rt_opts in GPU_CANDIDATES:
        try:
            dev = provider.get_device(gpu_id)
            extra = {"runtime_options": rt_opts} if rt_opts else None
            counts, jid = _run_and_collect(dev, gpu_id, qasm_str, shots, name, gpu_timeout_s, extra)
            return counts, jid, gpu_id
        except Exception as exc:
            errors.append(f"{gpu_id}: {exc}")
            print(f"[{gpu_id}] Fallback triggered ({exc})", flush=True)
    raise RuntimeError("All simulators failed: " + " | ".join(errors))


def run_vqe_bases_on_qbraid(theta, shots: int = 200, tag: str = "point") -> dict:
    """Submit Z/X/Y measurement circuits for one VQE solution; returns counts per basis."""
    from src.quantum_vqe import basis_circuit, build_real_ansatz
    ansatz = build_real_ansatz(theta)
    return {b: run_smart_sim(basis_circuit(ansatz, b), shots=shots, name=f"amorphskin-{tag}-{b}")[0]
            for b in ("Z", "X", "Y")}
