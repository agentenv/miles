"""Host GPU runtime stack checks of the pure-Miles PRM-V6 preflight (standard library only).

The probe commands (:func:`host_stack_sections`), the parser of their output
(:func:`parse_host_stack`) and the verdict (:func:`verify_host_stack`) for: NVIDIA driver
floor, ``nvidia-fabricmanager`` and NVLSM running at the driver's version, GPUDirect RDMA
(``nvidia_peermem`` or DMA-BUF), the container runtime's nvidia support,
``/dev/infiniband/uverbs*`` and an unlimited ``memlock``. CUDA / NVIDIA hosts only.
"""

from __future__ import annotations

import re
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

MIN_DRIVER_VERSION = "580.82.07"  # first 580 release with the Blackwell Xid 119 fix
MIN_DMABUF_KERNEL = "6.1"
CONTAINER_RUNTIMES = ("docker", "k8s", "none")
DEFAULT_CONTAINER_RUNTIME = "docker"
HOST_STACK_CHECKS = ("driver", "fabricmanager", "nvlsm", "gdr", "container", "ib_devices", "memlock")
UNLIMITED = ("unlimited", "-1", "infinity")


@dataclass(frozen=True)
class HostStackPolicy:
    """What the host GPU runtime stack must satisfy."""

    min_driver_version: str = MIN_DRIVER_VERSION
    container_runtime: str = DEFAULT_CONTAINER_RUNTIME
    min_dmabuf_kernel: str = MIN_DMABUF_KERNEL
    expected_nvlsm_version: str | None = None
    skip: frozenset[str] = frozenset()  # names of HOST_STACK_CHECKS not enforced (reported as skipped)

    def __post_init__(self) -> None:
        if parse_version(self.min_driver_version) is None:
            raise ValueError(f"min_driver_version {self.min_driver_version!r} is not a dotted version")
        if parse_version(self.min_dmabuf_kernel) is None:
            raise ValueError(f"min_dmabuf_kernel {self.min_dmabuf_kernel!r} is not a dotted version")
        if self.container_runtime not in CONTAINER_RUNTIMES:
            raise ValueError(f"container_runtime must be one of {CONTAINER_RUNTIMES}, got {self.container_runtime!r}")
        if self.expected_nvlsm_version is not None and parse_version(self.expected_nvlsm_version) is None:
            raise ValueError(f"expected_nvlsm_version {self.expected_nvlsm_version!r} is not a dotted version")
        unknown = sorted(set(self.skip) - set(HOST_STACK_CHECKS))
        if unknown:
            raise ValueError(f"unknown host stack check(s) {unknown}; known: {list(HOST_STACK_CHECKS)}")


# ----------------------------------------------------------------------------- versions


def parse_version(text: Any) -> tuple[int, ...] | None:
    """``(580, 82, 7)`` of ``580.82.07`` / ``580.82.07-1ubuntu1`` / ``... 580.82.07 ...``; ``None`` if none."""
    m = re.search(r"\d+(?:\.\d+)+", str(text or ""))
    return tuple(int(p) for p in m.group(0).split(".")) if m else None


def _pad(v: Sequence[int], n: int = 3) -> tuple[int, ...]:
    return tuple(v) + (0,) * max(0, n - len(v))


def version_at_least(version: Any, floor: Any) -> bool:
    """Tuple comparison, short versions zero-padded (``580.82`` == ``580.82.0``)."""
    v = version if isinstance(version, tuple) else parse_version(version)
    f = floor if isinstance(floor, tuple) else parse_version(floor)
    return v is not None and f is not None and _pad(v) >= _pad(f)


def versions_equal(a: Any, b: Any) -> bool:
    va = a if isinstance(a, tuple) else parse_version(a)
    vb = b if isinstance(b, tuple) else parse_version(b)
    return va is not None and vb is not None and _pad(va) == _pad(vb)


def _version_text(text: Any) -> str:
    m = re.search(r"\d+(?:\.\d+)+", str(text or ""))
    return m.group(0) if m else ""


def _memlock_unlimited(memlock: Any) -> bool:
    return memlock is not None and str(memlock).strip().lower() in UNLIMITED


# ----------------------------------------------------------------------------- verdict


def _is_running(hs: Mapping[str, Any], prefix: str) -> bool:
    if hs.get(f"{prefix}_running") is not None:
        return bool(hs[f"{prefix}_running"])
    return str(hs.get(f"{prefix}_state", "") or "").strip().lower() in ("active", "running")


def _driver_versions(hs: Mapping[str, Any]) -> list[str]:
    raw = hs.get("driver_versions")
    if raw is None:
        raw = [hs["driver_version"]] if hs.get("driver_version") else []
    if isinstance(raw, str):
        raw = [raw]
    return sorted({str(v).strip() for v in raw if str(v).strip()})


def dmabuf_status(hs: Mapping[str, Any], policy: HostStackPolicy) -> tuple[bool, str]:
    """``(available, why)``: DMA-BUF GPUDirect RDMA needs a new enough kernel, the NVIDIA
    open kernel modules (the only ones that export dma-buf) and an rdma-core with
    ``ibv_reg_dmabuf_mr``."""
    kernel = str(hs.get("kernel_release", "") or "")
    missing = []
    if not version_at_least(kernel, policy.min_dmabuf_kernel):
        missing.append(f"kernel {kernel or 'unknown'} < {policy.min_dmabuf_kernel}")
    if not hs.get("nvidia_open_kmod"):
        missing.append("NVIDIA open kernel modules not detected")
    if not hs.get("rdma_core_dmabuf"):
        missing.append("rdma-core without ibv_reg_dmabuf_mr")
    return (not missing), "; ".join(missing)


def verify_host_stack(
    node_name: str,
    host_stack: Mapping[str, Any] | None,
    *,
    memlock: Any = None,
    policy: HostStackPolicy | None = None,
    allowlisted_hcas: Sequence[str] = (),
) -> tuple[list[str], list[str], dict[str, str]]:
    """``(failures, warnings, {check: pass|fail|skipped})`` of one node's host GPU stack.

    ``host_stack`` keys: ``driver_versions`` (or ``driver_version``), ``kernel_release``,
    ``nvidia_open_kmod``, ``fabricmanager_state`` / ``_running`` / ``_version``,
    ``nvlsm_state`` / ``_running`` / ``_version``, ``fabric_states`` (``[state, status]``
    per GPU of ``nvidia-smi -q``), ``nvidia_peermem_loaded``, ``rdma_core_dmabuf``,
    ``nvidia_ctk_version``, ``container_nvidia_runtime``, ``uverbs_devices``.

    Fabric Manager ships with the driver, so its version must equal the driver's. NVLSM
    must equal ``policy.expected_nvlsm_version`` when that is set; otherwise a version
    numbered like the driver (same major, or any 3-digit branch) must equal the driver's,
    and a package numbered on another scheme cannot be compared: it warns and is left to
    the cross-node consistency check.
    """
    policy = policy or HostStackPolicy()
    failures: list[str] = []
    warnings: list[str] = []
    checks: dict[str, str] = {}
    pre = f"Node {node_name}: host GPU stack: "
    if host_stack is None:
        host_stack = {}
        if set(HOST_STACK_CHECKS) - set(policy.skip) - {"memlock"}:
            failures.append(pre + "not probed (the node record has no host_stack)")

    hs = host_stack
    probed = bool(hs)

    def run(name: str, found: list[str]) -> None:
        if name in policy.skip:
            checks[name] = "skipped"
        elif not probed and name != "memlock":
            checks[name] = "fail"  # covered by the single "not probed" failure
        elif found:
            checks[name] = "fail"
            failures.extend(pre + f for f in found)
        else:
            checks[name] = "pass"

    # driver
    found: list[str] = []
    versions = _driver_versions(hs)
    driver = parse_version(versions[0]) if len(versions) == 1 else None
    if probed:
        if not versions:
            found.append("NVIDIA driver version unreadable (nvidia-smi --query-gpu=driver_version)")
        elif len(versions) > 1:
            found.append(f"GPUs report different NVIDIA driver versions {versions}")
        elif driver is None:
            found.append(f"NVIDIA driver version {versions[0]!r} is not a dotted version")
        elif not version_at_least(driver, policy.min_driver_version):
            found.append(
                f"NVIDIA driver {versions[0]} < {policy.min_driver_version} "
                f"(Blackwell Xid 119 is fixed from {MIN_DRIVER_VERSION})"
            )
    run("driver", found)
    driver_text = versions[0] if len(versions) == 1 else ""

    # nvidia-fabricmanager
    found = []
    if probed:
        fm_version = str(hs.get("fabricmanager_version", "") or "")
        if not _is_running(hs, "fabricmanager"):
            state = str(hs.get("fabricmanager_state", "") or "unknown")
            found.append(f"nvidia-fabricmanager is not running (state: {state})")
        if not fm_version:
            found.append("nvidia-fabricmanager version unreadable (is the package installed?)")
        elif driver is None:
            found.append(f"nvidia-fabricmanager {fm_version} cannot be matched: driver version unknown")
        elif not versions_equal(fm_version, driver):
            found.append(f"nvidia-fabricmanager version {fm_version} does not match NVIDIA driver {driver_text}")
        bad = [
            f"GPU {i}: {state}/{status or '-'}"
            for i, (state, status) in enumerate(_fabric_states(hs))
            if state.strip().lower() not in ("completed", "n/a", "")
            or (state.strip().lower() == "completed" and status.strip().lower() != "success")
        ]
        if bad:
            found.append("NVLink fabric not ready (nvidia-smi -q Fabric State/Status): " + ", ".join(bad))
    run("fabricmanager", found)

    # NVLSM
    found = []
    if probed:
        nvlsm_version = str(hs.get("nvlsm_version", "") or "")
        if not _is_running(hs, "nvlsm"):
            state = str(hs.get("nvlsm_state", "") or "unknown")
            found.append(f"NVLSM (nvlsm) is not running (state: {state})")
        parsed = parse_version(nvlsm_version)
        if not nvlsm_version or parsed is None:
            found.append("NVLSM (nvlsm) version unreadable (is the package installed?)")
        elif policy.expected_nvlsm_version is not None:
            if not versions_equal(parsed, policy.expected_nvlsm_version):
                found.append(
                    f"NVLSM version {nvlsm_version} does not match the expected {policy.expected_nvlsm_version}"
                )
        elif driver is not None and (parsed[0] == driver[0] or 100 <= parsed[0] < 1000):
            if not versions_equal(parsed, driver):
                found.append(f"NVLSM version {nvlsm_version} does not match NVIDIA driver {driver_text}")
        elif driver is None:
            found.append(f"NVLSM {nvlsm_version} cannot be matched: driver version unknown")
        elif "nvlsm" not in policy.skip:
            warnings.append(
                f"Node {node_name}: NVLSM version {nvlsm_version} is not numbered like the NVIDIA driver "
                f"({driver_text}); not comparable, pin it with --expected-nvlsm-version"
            )
    run("nvlsm", found)

    # GPUDirect RDMA: nvidia_peermem or DMA-BUF
    found = []
    if probed:
        dmabuf_ok, why = dmabuf_status(hs, policy)
        if not hs.get("nvidia_peermem_loaded") and not dmabuf_ok:
            found.append(f"GPUDirect RDMA unavailable: nvidia_peermem is not loaded and DMA-BUF is unusable ({why})")
    run("gdr", found)

    # container runtime
    found = []
    runtime = policy.container_runtime
    if probed and runtime != "none":
        if not hs.get("nvidia_ctk_version"):
            found.append(f"nvidia-container-toolkit not found (nvidia-ctk --version) for the {runtime} runtime")
        if not hs.get("container_nvidia_runtime"):
            where = "docker info / /etc/docker/daemon.json" if runtime == "docker" else "containerd / CRI-O config"
            found.append(f"no 'nvidia' container runtime configured for {runtime} ({where})")
    run("container", found)

    # IB devices to map into the container
    found = []
    if probed:
        uverbs = [str(d) for d in hs.get("uverbs_devices") or []]
        need = len({h.split(":", 1)[0] for h in allowlisted_hcas})
        if not uverbs:
            found.append("no /dev/infiniband/uverbs* device (nothing to map into the container)")
        elif len(uverbs) < need:
            found.append(f"only {len(uverbs)} /dev/infiniband/uverbs* device(s) for {need} allowlisted HCA(s)")
    run("ib_devices", found)

    # memlock: strictly unlimited
    found = []
    if not _memlock_unlimited(memlock):
        found.append(f"memlock (ulimit -l) is {memlock!r}; requires 'unlimited'")
    run("memlock", found)

    return failures, warnings, checks


def _fabric_states(hs: Mapping[str, Any]) -> list[tuple[str, str]]:
    out = []
    for item in hs.get("fabric_states") or []:
        if isinstance(item, Mapping):
            out.append((str(item.get("state", "")), str(item.get("status", ""))))
        else:
            seq = list(item)
            out.append((str(seq[0]) if seq else "", str(seq[1]) if len(seq) > 1 else ""))
    return out


# ----------------------------------------------------------------------------- probe


def _service_state_command(unit: str, comm_pattern: str) -> str:
    # systemd unit state, plus the daemon's process (comm is cut at 15 characters)
    return (
        f'echo "unit=$(systemctl is-active {unit} 2>/dev/null)"; '
        f"ps -e -o comm= 2>/dev/null | grep -E -x '{comm_pattern}' | sort -u | sed 's/^/proc=/'; true"
    )


def _package_version_command(binary_version: str, deb_glob: str, rpm_globs: Sequence[str]) -> str:
    rpm = " ".join(shlex.quote(g) for g in rpm_globs)
    return (
        f"echo \"bin=$({binary_version} 2>/dev/null | head -n 3 | tr '\\n' ' ')\"; "
        f"dpkg-query -W -f='deb=${{db:Status-Abbrev}}|${{Package}}|${{Version}}\\n' {shlex.quote(deb_glob)} 2>/dev/null; "
        f"rpm -qa --qf 'rpm=%{{NAME}}|%{{VERSION}}\\n' {rpm} 2>/dev/null; true"
    )


LIBIBVERBS_PATHS = (
    "/usr/lib/x86_64-linux-gnu/libibverbs.so.1",
    "/usr/lib/aarch64-linux-gnu/libibverbs.so.1",
    "/usr/lib64/libibverbs.so.1",
    "/usr/lib/libibverbs.so.1",
)
K8S_RUNTIME_CONFIGS = (
    "/etc/containerd/config.toml",
    "/etc/containerd/conf.d/*.toml",
    "/etc/crio/crio.conf",
    "/etc/crio/crio.conf.d/*",
    "/var/lib/rancher/rke2/agent/etc/containerd/config.toml",
    "/var/lib/rancher/k3s/agent/etc/containerd/config.toml",
)


def host_stack_sections(container_runtime: str = DEFAULT_CONTAINER_RUNTIME) -> list[tuple[str, str]]:
    """The read-only ``(section, command)`` pairs of the host GPU stack probe."""
    libs = " ".join(LIBIBVERBS_PATHS)
    sections = [
        ("boot_id", "cat /proc/sys/kernel/random/boot_id"),
        ("gpu_uuid", "$T nvidia-smi --query-gpu=uuid --format=csv,noheader"),
        ("driver", "$T nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
        ("nvidia_kmod", "cat /proc/driver/nvidia/version"),
        ("kernel", "uname -r"),
        ("fm_state", _service_state_command("nvidia-fabricmanager", "nv-fabricmanager?")),
        (
            "fm_version",
            _package_version_command(
                "nv-fabricmanager --version",
                "nvidia-fabricmanager*",
                ["nvidia-fabricmanager*", "nvidia-fabric-manager*"],
            ),
        ),
        ("nvlsm_state", _service_state_command("nvlsm", "nvlsm")),
        ("nvlsm_version", _package_version_command("nvlsm --version", "nvlsm*", ["nvlsm*", "nvidia-nvlsm*"])),
        ("fabric", "$T nvidia-smi -q | grep -E -A 3 '^ +Fabric *$'; true"),
        (
            "kmods",
            "grep -E '^(nvidia_peermem|nvidia|nvidia_uvm|ib_uverbs|mlx5_ib) ' /proc/modules | cut -d' ' -f1; true",
        ),
        (
            "rdma_dmabuf",
            f'for f in {libs}; do if [ -e "$f" ] && grep -q ibv_reg_dmabuf_mr "$f"; then '
            'echo "dmabuf_symbol=$f"; fi; done; true',
        ),
        ("uverbs", "ls -1 /dev/infiniband/ 2>/dev/null; true"),
    ]
    if container_runtime != "none":
        sections.append(
            (
                "nvidia_ctk",
                "$T nvidia-ctk --version 2>/dev/null || " "$T /usr/local/nvidia/toolkit/nvidia-ctk --version",
            )
        )
    if container_runtime == "docker":
        sections.append(
            (
                "docker_runtimes",
                "$T docker info --format '{{json .Runtimes}}' 2>/dev/null; echo; "
                "cat /etc/docker/daemon.json 2>/dev/null; true",
            )
        )
    elif container_runtime == "k8s":
        sections.append(("k8s_runtimes", f"grep -l -s nvidia {' '.join(K8S_RUNTIME_CONFIGS)}; true"))
    return sections


def parse_fabric(text: str) -> list[tuple[str, str]]:
    """``(state, status)`` per GPU of the ``Fabric`` blocks of ``nvidia-smi -q``."""
    out: list[tuple[str, str]] = []
    state = None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if key == "state":
            if state is not None:
                out.append((state, ""))
            state = value
        elif key == "status" and state is not None:
            out.append((state, value))
            state = None
    if state is not None:
        out.append((state, ""))
    return out


def _ok(secs: Mapping[str, Any], name: str) -> bool:
    sec = secs.get(name)
    return sec is not None and sec.rc == 0


def _text(secs: Mapping[str, Any], name: str) -> str:
    sec = secs.get(name)
    return sec.text if sec is not None else ""


def _tagged(text: str, tag: str) -> list[str]:
    return [line[len(tag) + 1 :].strip() for line in text.splitlines() if line.startswith(tag + "=")]


def parse_service_state(text: str) -> tuple[str, bool]:
    """``(state, running)`` of a ``unit=`` / ``proc=`` section: an active unit or a live process."""
    unit = next(iter(_tagged(text, "unit")), "")
    procs = [p for p in _tagged(text, "proc") if p]
    state = unit or ("running" if procs else "not-found")
    return state, unit == "active" or bool(procs)


def parse_package_version(text: str) -> str:
    """The installed version of a ``bin=`` / ``deb=`` / ``rpm=`` section (the binary's own first)."""
    for line in _tagged(text, "bin"):
        v = _version_text(line)
        if v:
            return v
    for line in _tagged(text, "deb"):
        parts = line.split("|")
        if len(parts) == 3 and parts[0].strip().startswith("ii") and _version_text(parts[2]):
            return _version_text(parts[2])
    for line in _tagged(text, "rpm"):
        parts = line.split("|")
        if len(parts) == 2 and _version_text(parts[1]):
            return _version_text(parts[1])
    return ""


def parse_host_stack(secs: Mapping[str, Any], container_runtime: str = DEFAULT_CONTAINER_RUNTIME) -> dict[str, Any]:
    """The ``host_stack`` record of a probe's sections (pure; see :func:`verify_host_stack`)."""
    hs: dict[str, Any] = {}
    kmod = _text(secs, "nvidia_kmod") if _ok(secs, "nvidia_kmod") else ""
    versions: list[str] = []
    if _ok(secs, "driver"):
        versions = sorted(
            {ln.strip() for ln in _text(secs, "driver").splitlines() if re.fullmatch(r"\d+(\.\d+)+", ln.strip())}
        )
    if not versions and kmod:
        m = re.search(r"Kernel Module(?:\s+for\s+\S+)?\s+(\d+(?:\.\d+)+)", kmod)
        versions = [m.group(1)] if m else []
    hs["driver_versions"] = versions
    hs["nvidia_open_kmod"] = "open kernel module" in kmod.lower()
    hs["kernel_release"] = (
        _text(secs, "kernel").strip().splitlines()[-1].strip() if _text(secs, "kernel").strip() else ""
    )

    hs["fabricmanager_state"], hs["fabricmanager_running"] = parse_service_state(_text(secs, "fm_state"))
    hs["fabricmanager_version"] = parse_package_version(_text(secs, "fm_version"))
    hs["nvlsm_state"], hs["nvlsm_running"] = parse_service_state(_text(secs, "nvlsm_state"))
    hs["nvlsm_version"] = parse_package_version(_text(secs, "nvlsm_version"))
    hs["fabric_states"] = [list(x) for x in parse_fabric(_text(secs, "fabric"))]

    mods = {ln.strip() for ln in _text(secs, "kmods").splitlines()}
    hs["nvidia_peermem_loaded"] = "nvidia_peermem" in mods
    hs["rdma_core_dmabuf"] = bool(_tagged(_text(secs, "rdma_dmabuf"), "dmabuf_symbol"))
    hs["uverbs_devices"] = sorted(
        (ln.strip() for ln in _text(secs, "uverbs").splitlines() if re.fullmatch(r"uverbs\d+", ln.strip())),
        key=lambda name: int(name[len("uverbs") :]),
    )

    hs["nvidia_ctk_version"] = _version_text(_text(secs, "nvidia_ctk")) if _ok(secs, "nvidia_ctk") else ""
    if container_runtime == "docker":
        hs["container_nvidia_runtime"] = bool(re.search(r'"nvidia"\s*:', _text(secs, "docker_runtimes")))
    elif container_runtime == "k8s":
        hs["container_nvidia_runtime"] = any(
            ln.strip().startswith("/") for ln in _text(secs, "k8s_runtimes").splitlines()
        )
    else:
        hs["container_nvidia_runtime"] = False
    return hs
