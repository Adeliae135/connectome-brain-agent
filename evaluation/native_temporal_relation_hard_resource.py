"""Prospective registered relation hard-resource verification boundary.

No process launch, signal, cgroup provisioning/write, external contact or
probe on import. The independent authorized owner must supply a REAL
pre-provisioned exclusive Linux cgroup v2 and separately enforced OS
wall deadline/owned-child supervisor; no in-process polling substitute.
This module verifies read-only local hard-control evidence and requires
independently authenticated external supervisor proof. It is not itself
an OS supervisor, an external identity service or permission to run.
"""
from __future__ import annotations

from dataclasses import asdict,dataclass
import os
from pathlib import Path,PurePosixPath
import sys
import time

from core.execution.receipt_bound_learning import fingerprint,digest_ok,identity,integer
from evaluation.native_temporal_relation_plan import require
from evaluation.native_temporal_relation_run_authority import MAX_RSS,MAX_WALL_NS

HARD_SCHEMA='relation-owned-linux-cgroup-v2-hard-scope-v2'
DEADLINE_KIND='independently-enforced-os-wall-deadline-owned-cgroup'
MAX_PIDS=128


def _cgroup_relative(value):
    require(type(value) is str and value.startswith('/') and value!='/' and not value.startswith('//')
            and str(PurePosixPath(value))==value and len(value)<1024
            and '..' not in PurePosixPath(value).parts and '\\' not in value,
            'exclusive delegated cgroup relative path')
    return value


@dataclass(frozen=True)
class HardScopeLease:
    """Independently approved actual worker and pre-existing hard controls."""
    scope_key: str
    run_id: str
    environment_id: str
    worker_pid: int
    worker_start_ticks: int
    supervisor_pid: int
    cgroup_relative: str
    cgroup_dev: int
    cgroup_ino: int
    nr_descendants: int
    nr_dying_descendants: int
    memory_max_bytes: int
    swap_max_bytes: int
    pids_max: int
    cpu_quota_us: int
    cpu_period_us: int
    memory_event_start: tuple[tuple[str,int],...]
    launched_monotonic_ns: int
    deadline_monotonic_ns: int
    deadline_kind: str
    supervisor_receipt_sha: str
    digest: str

    def verify(self):
        require(digest_ok(self.scope_key) and identity(self.run_id) and identity(self.environment_id)
                and integer(self.worker_pid,1,2**31-1) and integer(self.supervisor_pid,1,2**31-1)
                and self.worker_pid!=self.supervisor_pid and integer(self.worker_start_ticks,1,2**63-1)
                and type(self.cgroup_dev) is int and self.cgroup_dev>=0
                and type(self.cgroup_ino) is int and self.cgroup_ino>0
                and type(self.nr_descendants) is int and self.nr_descendants==0
                and type(self.nr_dying_descendants) is int and self.nr_dying_descendants==0
                and integer(self.memory_max_bytes,1,MAX_RSS)
                and type(self.swap_max_bytes) is int and self.swap_max_bytes==0
                and integer(self.pids_max,1,MAX_PIDS)
                and integer(self.cpu_period_us,1000,1000000)
                and integer(self.cpu_quota_us,1000,self.cpu_period_us)
                and integer(self.launched_monotonic_ns,1,2**63-1)
                and integer(self.deadline_monotonic_ns,self.launched_monotonic_ns+1,
                            self.launched_monotonic_ns+MAX_WALL_NS)
                and self.deadline_kind==DEADLINE_KIND and digest_ok(self.supervisor_receipt_sha),
                'exact external owned hard resource lease')
        _cgroup_relative(self.cgroup_relative)
        require(type(self.memory_event_start) is tuple
                and all(type(row) is tuple and len(row)==2 for row in self.memory_event_start)
                and tuple(k for k,_ in self.memory_event_start)==('max','oom','oom_kill')
                and all(type(v) is int and v>=0 for _,v in self.memory_event_start),
                'exact actual hard memory event baseline')
        p=asdict(self); h=p.pop('digest')
        require(h==fingerprint({'schema':HARD_SCHEMA,**p}),'exact hard resource lease digest')


@dataclass(frozen=True)
class LinuxCgroupObservation:
    """Independent read-only observation of actual current Linux worker."""
    pid: int
    start_ticks: int
    cgroup_relative: str
    dev: int
    ino: int
    procs: tuple[int,...]
    nr_descendants: int
    nr_dying_descendants: int
    memory_max_bytes: int
    swap_max_bytes: int
    pids_max: int
    cpu_quota_us: int
    cpu_period_us: int
    populated: int
    frozen: int
    memory_events: tuple[tuple[str,int],...]
    observed_monotonic_ns: int

    @property
    def digest(self):
        return fingerprint({'schema':'relation-linux-hard-scope-observation-v2',**asdict(self)})


def verify_hard_observation(lease,observed):
    """Pure exact check; does not prove the independent OS wall deadline."""
    require(type(lease) is HardScopeLease and type(observed) is LinuxCgroupObservation,
            'actual externally registered hard scope observation')
    lease.verify()
    require(all(type(x) is int for x in (observed.pid,observed.start_ticks,observed.dev,observed.ino,
                observed.memory_max_bytes,observed.swap_max_bytes,observed.pids_max,observed.cpu_quota_us,
                observed.cpu_period_us,observed.populated,observed.frozen,observed.observed_monotonic_ns,
                observed.nr_descendants,observed.nr_dying_descendants))
            and type(observed.procs) is tuple and all(type(x) is int for x in observed.procs)
            and type(observed.memory_events) is tuple
            and all(type(row) is tuple and len(row)==2 and type(row[1]) is int
                    for row in observed.memory_events),'exact hard observation field types')
    require(observed.pid==lease.worker_pid and observed.start_ticks==lease.worker_start_ticks
            and _cgroup_relative(observed.cgroup_relative)==lease.cgroup_relative
            and observed.dev==lease.cgroup_dev and observed.ino==lease.cgroup_ino
            and observed.procs==(lease.worker_pid,) and observed.populated==1 and observed.frozen==0,
            'actual exclusive cgroup worker identity/membership')
    require(observed.nr_descendants==lease.nr_descendants==0
            and observed.nr_dying_descendants==lease.nr_dying_descendants==0,
            'actual exclusive leaf cgroup without descendants')
    require(observed.memory_max_bytes==lease.memory_max_bytes
            and observed.swap_max_bytes==lease.swap_max_bytes
            and observed.pids_max==lease.pids_max
            and observed.cpu_quota_us==lease.cpu_quota_us
            and observed.cpu_period_us==lease.cpu_period_us
            and observed.memory_events==lease.memory_event_start,
            'actual hard control drift or memory limit event')
    require(integer(observed.observed_monotonic_ns,lease.launched_monotonic_ns,
                    lease.deadline_monotonic_ns-1),'actual hard wall deadline passed')


def _read_small(path,max_bytes=16384):
    # Proc/cgroup pseudo-file lengths are not conventional st_size.
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        chunks=[];remaining=max_bytes+1
        while remaining:
            block=os.read(fd,min(remaining,4096))
            if not block:break
            chunks.append(block);remaining-=len(block)
        raw=b''.join(chunks)
        require(len(raw)<=max_bytes,'bounded hard-control metadata read')
        return raw.decode('ascii',errors='strict').strip()
    finally:
        os.close(fd)


def _decimal(text):
    require(type(text) is str and text.isdecimal(),'finite actual hard-control value')
    return int(text)


def _fields(text):
    rows=[line.split() for line in text.splitlines()]
    require(all(len(r)==2 and r[0].isascii() for r in rows)
            and len({r[0] for r in rows})==len(rows),'actual hard-control field set')
    return {k:_decimal(v) for k,v in rows}


def observe_current_linux_worker(lease):
    """Actual read-only preflight inside the independently owned worker.

    Requires exact unified cgroup2 mount, non-root exclusive delegated
    subgroup and real current worker PID/starttime. No path from model,
    no arbitrary PID, no resource creation, no writes or signals.
    """
    require(type(lease) is HardScopeLease and sys.platform=='linux','actual Linux hard-scope backend required')
    lease.verify()
    pid=os.getpid()
    require(pid==lease.worker_pid,'actual registered worker process identity')
    stat_text=_read_small(Path('/proc/self/stat'))
    tail=stat_text[stat_text.rfind(')')+1:].strip().split()
    require(len(tail)>19,'actual current proc stat identity')
    start_ticks=_decimal(tail[19])
    own_cgroup=_read_small(Path('/proc/self/cgroup')).splitlines()
    require(len(own_cgroup)==1 and own_cgroup[0].startswith('0::'),
            'actual unified worker cgroup membership')
    relative=_cgroup_relative(own_cgroup[0][3:])
    require(relative==lease.cgroup_relative,'actual registered cgroup path')
    root=Path('/sys/fs/cgroup')
    # Mountinfo line: id parent major:minor root mountpoint options
    # ... - cgroup2 source superoptions. Require the actual mount.
    mountinfo=_read_small(Path('/proc/self/mountinfo'),1048576).splitlines()
    exact=[line for line in mountinfo if ' - cgroup2 ' in line and
           len(line.split(' - ',1)[0].split())>=6 and line.split(' - ',1)[0].split()[4]==str(root)]
    require(len(exact)==1,'actual cgroup v2 mount unavailable')
    directory=root/relative[1:]
    resolved=directory.resolve(strict=True)
    require(root.resolve(strict=True)==root and root in resolved.parents and resolved==directory
            and directory.is_dir(),'actual hard cgroup no-symlink descendant path')
    before=directory.stat()
    procs=tuple(sorted(_decimal(v) for v in _read_small(directory/'cgroup.procs').split()))
    hierarchy=_fields(_read_small(directory/'cgroup.stat'))
    maxmem=_decimal(_read_small(directory/'memory.max'))
    maxswap=_decimal(_read_small(directory/'memory.swap.max'))
    maxpids=_decimal(_read_small(directory/'pids.max'))
    cpu=_read_small(directory/'cpu.max').split()
    require(len(cpu)==2,'actual finite CPU hard quota')
    quota,period=map(_decimal,cpu)
    event=_fields(_read_small(directory/'memory.events'))
    state=_fields(_read_small(directory/'cgroup.events'))
    after=directory.stat()
    require((before.st_dev,before.st_ino)==(after.st_dev,after.st_ino),'hard cgroup identity changed during read')
    result=LinuxCgroupObservation(pid,start_ticks,relative,after.st_dev,after.st_ino,procs,
        hierarchy['nr_descendants'],hierarchy['nr_dying_descendants'],maxmem,maxswap,
        maxpids,quota,period,state['populated'],state['frozen'],
        tuple((key,event[key]) for key in ('max','oom','oom_kill')),time.monotonic_ns())
    verify_hard_observation(lease,result)
    return result


@dataclass(frozen=True)
class ExternalHardScopeConfirmation:
    """Receipt returned by a separately authenticated owning supervisor."""
    lease_digest: str
    observation_digest: str
    supervisor_evidence_sha: str
    independently_owned_worker: bool
    supervisor_outside_cgroup: bool
    cpu_only_verified: bool
    hard_memory_verified: bool
    hard_os_wall_deadline_verified: bool
    kill_and_reap_contract_verified: bool
    digest: str

    def verify(self,lease,observation):
        require(self.lease_digest==lease.digest and self.observation_digest==observation.digest
                and digest_ok(self.supervisor_evidence_sha)
                and all(v is True for v in (self.independently_owned_worker,self.supervisor_outside_cgroup,
                    self.cpu_only_verified,self.hard_memory_verified,self.hard_os_wall_deadline_verified,
                    self.kill_and_reap_contract_verified)),'independent hard supervisor evidence required')
        payload=asdict(self); digest=payload.pop('digest')
        require(digest==fingerprint({'schema':'relation-external-hard-scope-confirmation-v1',**payload}),
                'verified hard supervisor confirmation digest')


class HardScopeWatch:
    """Worker-side fail-closed readback, NO hard-watchdog implementation.

    Trusted external supervisor verifier must independently query the
    actual registered owned worker/cgroup and hard OS wall deadline,
    not just sign a caller's assertion. No default/mock actual owner.
    A boundary readback cannot preempt a hung solver; actual external
    supervisor must independently enforce termination and reap.
    """
    def __init__(self,lease,external_supervisor):
        require(type(lease) is HardScopeLease and external_supervisor is not None
                and callable(getattr(external_supervisor,'verify_live_hard_scope',None)),
                'independently authenticated external hard supervisor required')
        lease.verify()
        self._lease=lease; self._external=external_supervisor; self._held=False; self._checking=False

    @property
    def lease(self):
        return self._lease

    def check(self):
        entered=False
        try:
            require(not self._held and not self._checking,'registered hard scope held or reentrant')
            self._checking=True; entered=True
            observation=observe_current_linux_worker(self._lease)
            confirmation=self._external.verify_live_hard_scope(self._lease,observation)
            require(not self._held,'registered hard scope parked during supervisor callback')
            require(type(confirmation) is ExternalHardScopeConfirmation,
                    'no independently verified live hard supervisor')
            confirmation.verify(self._lease,observation)
            return confirmation
        except BaseException:
            self._held=True
            raise
        finally:
            if entered:self._checking=False

    def retire(self):
        self._held=True
