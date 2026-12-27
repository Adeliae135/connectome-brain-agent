"""Mock actual pinned source dispatch ABI only; no Torch or GPU."""
from __future__ import annotations
import ast
from hashlib import sha256
import itertools
import importlib.util
import re
import json
import os
from pathlib import Path
import threading
import types
import unittest

from evaluation import metal_deferred_dispatch_adapter as a
from evaluation import metal_deferred_zero_reward_emission as source

ROOT=Path(__file__).resolve().parents[1]
PINNED=Path(os.environ.get("ADE_DEFERRED_ADAPTER_PINNED_ROOT",ROOT)).resolve()
N=4096;E=16*N
DEVICE=types.SimpleNamespace(type="mps")


class FakeTensor:
    def __init__(self,data,dtype,shape,*,base=None,offset=0):
        self.data=data;self.dtype=dtype;self.shape=shape;self.device=DEVICE
        self._base=base;self.offset=offset;self.cpu_reads=0
    def is_contiguous(self):return True
    def storage_offset(self):return self.offset
    def detach(self):return self
    def cpu(self):self.cpu_reads+=1;return self
    def tolist(self):return self.data.copy()
    def __getitem__(self,item):
        if not isinstance(item,slice):raise AssertionError("unexpected original time indexing")
        return FakeTensor(self.data[item],"int32",(1,),base=self,offset=item.start)


class FakeBackend:
    int32="int32";float32="float32"
    @staticmethod
    def is_tensor(x):return isinstance(x,FakeTensor)


class FakeLibrary:
    names=("integrate_step","integrate_step_with_prior_emit","emit_project","update_edge","apply_budget","finish_post_history")
    def __init__(self,fail=None,hook=None):
        self.calls=[];self.attempts=[];self.possibly_enqueued=[];self.fail=fail;self.hook=hook
    def __getattr__(self,name):
        if name not in self.names:raise AttributeError(name)
        def call(*args,**kwargs):
            self.attempts.append(name)
            if name==self.fail:
                self.possibly_enqueued.append(name)
                raise RuntimeError("injected native call failure")
            self.calls.append((name,args,kwargs))
            if self.hook is not None:self.hook(name)
        return call


def extract_actual_parent_loop():
    """Exact pinned parent AST only; no code transformation used in runtime."""
    a.verify_sources(PINNED)
    p=PINNED/"evaluation/native_metal_learning_chunk.py"
    module=ast.parse(p.read_text())
    cls=next(x for x in module.body if isinstance(x,ast.ClassDef) and x.name=="NativeMetalLearningCircuit")
    fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="_run_tensor_chunk")
    body=fn.body[46:57]
    if (not isinstance(body[6],ast.For) or
        ast.unparse(body[6].iter)!="enumerate(modes)" or
        ast.unparse(body[7])!="self._library.finish_post_history(spikes, history, post, vn, shape, self._constants, **nt)" or
        [ast.unparse(x) for x in body[8:]]!=["self.last_native_dispatches = dispatch + 1",
                                               "self.native_chunk_calls += 1","self.native_steps += steps"]):
        raise RuntimeError("original dispatch/counter AST drift")
    return compile(ast.Module(body=body,type_ignores=[]),str(p),"exec")


def context(modes,library=None,owner=None,adapter=None):
    modes=tuple(modes);steps=len(modes)
    if library is None:library=FakeLibrary()
    if adapter is None:adapter=a.DeferredDispatchAdapter(library)
    if owner is None:owner=types.SimpleNamespace(native_steps=0,native_chunk_calls=0,last_native_dispatches=0,
                                                  last_deferred_submission=None)
    owner._library=adapter
    env={k:object() for k in ("state","drive","pe","pi","spikes","out","vn","shape","history","post",
                             "postarg","warg","ptr","degree","key","rows","present","ar","elarg","original",
                             "target","edge_target","ve","bptr","brows","inh","source","delay")}
    env["bptr"]=env["rows"];env["weights"]=env["warg"]
    env["self"]=owner;env.update(n=N,e=E,steps=steps,modes=modes)
    env["times"]=FakeTensor(list(range(steps)),"int32",(steps,))
    env["mode_table"]=FakeTensor(list(modes),"int32",(steps,))
    env["signal"]=FakeTensor([[0.0] if m==1 else [1.0 if i%2==0 else -1.0]
                              for i,m in enumerate(modes)],"float32",(steps,1))
    owner._constants=object();owner._packed_edges=(object(),)
    owner._intrinsic_table_tensors=(object(),object());owner._native_table=object()
    owner._edge_group_size=256;owner._group_parallel_projection=False
    owner._fused_emit_learning=False;owner._native_budget=True;owner._projection_group_tensors=()
    env.update(post_extra=(env["postarg"],),arrival_extra=(),edge_extra=())
    static=a.StaticBinding(tuple(env[k] for k in ("ptr","degree","key","rows","present")),
      env["original"],owner._packed_edges[0],env["edge_target"],env["inh"],env["target"],
      env["bptr"],env["brows"],*owner._intrinsic_table_tensors,owner._constants)
    checks=a.TensorBindingChecks(FakeBackend,DEVICE,steps,env["signal"])
    return types.SimpleNamespace(modes=modes,steps=steps,env=env,library=library,adapter=adapter,
                                 owner=owner,static=static,checks=checks,sentinel=object())


def execute(c,after=None):
    def parent():
        exec(PARENT_LOOP,c.env)
        if after is not None:after()
        return c.sentinel
    return a.run_checked_parent_chunk(c.owner,c.adapter,N,E,c.modes,c.static,c.checks,parent)


PARENT_LOOP=extract_actual_parent_loop()


class DispatchAdapterHost(unittest.TestCase):
    def assert_success(self,c):
        old=c.owner.native_steps;old_chunks=c.owner.native_chunk_calls
        before=len(c.library.calls)
        self.assertIs(execute(c),c.sentinel)
        calls=c.library.calls[before:]
        plan=a.plan_chunk(c.modes);expected=[];at=0
        ctx=c.env;owner=c.owner
        def assert_identity(actual,expected_values):
            self.assertEqual(len(actual),len(expected_values))
            self.assertTrue(all(x is y for x,y in zip(actual,expected_values,strict=True)))
        for t,row in enumerate(plan):
            name="integrate_step_with_prior_emit" if row["prior_fused"] else "integrate_step"
            expected.append(name);rec=calls[at];at+=1
            self.assertEqual(rec[0],name);args=rec[1];step=args[10]
            self.assertEqual(step.storage_offset(),t);self.assertIs(step._base,ctx["times"])
            prefix=(ctx["state"],ctx["drive"],owner._intrinsic_table_tensors[0],
                    ctx["pe"],ctx["pi"],ctx["spikes"],ctx["out"],ctx["vn"],ctx["shape"],
                    owner._constants,step,ctx["history"],ctx["post"],ctx["postarg"],owner._intrinsic_table_tensors[1])
            extra=tuple(ctx[k] for k in ("warg","ptr","degree","key","rows","present","mode_table"))
            assert_identity(args,prefix+extra if row["prior_fused"] else prefix)
            self.assertEqual(rec[2],{"threads":[N,1,1],"group_size":[128,1,1]})
            if row["emit_immediate"]:
                expected.append("emit_project");name,got,kw=calls[at];at+=1
                self.assertEqual(name,"emit_project")
                assert_identity(got,tuple(ctx[k] for k in ("spikes","warg","ptr","degree","key","rows","present","pe","pi","vn","shape"))+(step,))
                self.assertEqual(kw,rec[2])
            expected.append("update_edge");name,got,kw=calls[at];at+=1
            self.assertEqual(name,"update_edge")
            assert_identity(got,(ctx["spikes"],ctx["history"],ctx["ar"],ctx["postarg"],ctx["weights"],
                ctx["elarg"],ctx["original"],owner._packed_edges[0],ctx["edge_target"],
                ctx["signal"],ctx["ve"],ctx["shape"],owner._constants,step,ctx["mode_table"]))
            self.assertEqual(kw,{"threads":[E,1,1],"group_size":[256,1,1]})
            if row["budget"]:
                expected.append("apply_budget");name,got,kw=calls[at];at+=1
                self.assertEqual(name,"apply_budget")
                assert_identity(got,tuple(ctx[k] for k in ("weights","original","inh","target","bptr","brows","signal","vn","shape"))+(owner._constants,step))
                self.assertEqual(kw,rec[2])
        name,got,kw=calls[at];at+=1;expected.append("finish_post_history")
        self.assertEqual(name,"finish_post_history")
        assert_identity(got,tuple(ctx[k] for k in ("spikes","history","post","vn","shape"))+(owner._constants,))
        self.assertEqual(kw,{"threads":[N,1,1],"group_size":[128,1,1]})
        self.assertEqual(at,len(calls));self.assertEqual([x[0] for x in calls],expected)
        r=owner.last_deferred_submission;removed=sum(not p["emit_immediate"] for p in plan)
        self.assertTrue(r.complete_submission);self.assertFalse(r.public_validation_passed)
        self.assertFalse(r.poisoned);self.assertEqual(r.unknown_native_calls,0)
        self.assertEqual(r.attempted_native_calls,r.submitted_calls)
        self.assertEqual(r.expected_original,3*c.steps+c.modes.count(2)+1)
        self.assertEqual(r.original_calls_observed,r.expected_original)
        self.assertEqual(r.deferred_emissions,removed);self.assertEqual(r.fused_integrations,removed)
        self.assertEqual(r.submitted_calls,len(calls))
        self.assertEqual(owner.last_native_dispatches,len(calls))
        self.assertEqual(owner.native_steps,old+c.steps);self.assertEqual(owner.native_chunk_calls,old_chunks+1)
        self.assertIsNone(c.adapter._chunk);self.assertIsNone(c.adapter._owner_thread)
        self.assertEqual(ctx["times"].cpu_reads,1);self.assertEqual(ctx["mode_table"].cpu_reads,1)
        self.assertEqual(ctx["signal"].cpu_reads,1)
        return r

    def assert_failure(self,c,pattern="deferred dispatch refused",after=None):
        before=len(c.library.calls);steps=c.owner.native_steps;chunks=c.owner.native_chunk_calls
        with self.assertRaisesRegex(RuntimeError,pattern):execute(c,after)
        r=c.owner.last_deferred_submission
        self.assertFalse(r.complete_submission);self.assertTrue(r.poisoned)
        self.assertTrue(c.adapter.poisoned);self.assertFalse(r.public_validation_passed)
        self.assertEqual(r.attempted_native_calls-r.submitted_calls,r.unknown_native_calls)
        self.assertEqual(r.submitted_calls,len(c.library.calls)-before)
        self.assertEqual(c.owner.last_native_dispatches,r.submitted_calls)
        self.assertEqual(c.owner.native_steps,steps);self.assertEqual(c.owner.native_chunk_calls,chunks)
        self.assertIsNone(c.adapter._chunk);self.assertIsNone(c.adapter._owner_thread)

    def test_all_competitive_mode_strings_original_dispatch_ast(self):
        schedules=steps=logical=submitted=removed=0
        for L in range(1,9):
            for modes in itertools.product((1,2),repeat=L):
                c=context(modes);r=self.assert_success(c)
                schedules+=1;steps+=L;logical+=r.expected_original
                submitted+=r.submitted_calls;removed+=r.deferred_emissions
        self.assertEqual(schedules,510);self.assertEqual(logical-submitted,removed)
        print("DEFERRED_ADAPTER_EXHAUSTIVE "+json.dumps(dict(schedules=schedules,steps=steps,
                  logical=logical,submitted=submitted,removed=removed),sort_keys=True),flush=True)

    def test_original_512_schedule_restore_and_all_active(self):
        lib=FakeLibrary();adapter=a.DeferredDispatchAdapter(lib)
        modes=tuple(2 if t%8==5 else 1 for t in range(512))
        c=context(modes[:256],lib,adapter=adapter);r1=self.assert_success(c)
        d=context(modes[256:],lib,c.owner,adapter);r2=self.assert_success(d)
        self.assertIsNot(c.env["state"],d.env["state"])
        self.assertEqual((r1.expected_original,r2.expected_original),(801,801))
        self.assertEqual((r1.submitted_calls,r2.submitted_calls),(578,578))
        self.assertEqual(c.owner.native_steps,512);self.assertEqual(c.owner.native_chunk_calls,2)
        all_active=context((2,)*256);r3=self.assert_success(all_active)
        self.assertEqual(r3.submitted_calls,1025);self.assertEqual(r3.deferred_emissions,0)
        self.assertEqual(a.exact_modes(256,None),(2,)*256)
        print("DEFERRED_ADAPTER_MATCHED "+json.dumps({"logical":1602,"submitted":1156,"removed":446,
                        "all_active_logical_and_submitted":1025,"restored_chunk_fresh":True}),flush=True)

    def test_faulty_modes_time_signals_and_buffer_bindings(self):
        mutators=(
            (lambda c:c.env["times"].data.__setitem__(0,1),"step table content"),
            (lambda c:c.env["mode_table"].data.__setitem__(0,2),"mode table content"),
            (lambda c:c.env["signal"].data.__setitem__(0,[1.0]),"nonzero reward"),
            (lambda c:c.env.__setitem__("ptr",object()),"projection static layout"),
            (lambda c:c.env.__setitem__("weights",object()),"edge common buffer"),
            (lambda c:c.env.__setitem__("post_extra",()),"integrate ABI/order"),
            (lambda c:setattr(c.env["times"],"offset",1),"step slice base"),
            (lambda c:c.env.__setitem__("inh",object()),"budget buffer identity"),
            (lambda c:c.env.__setitem__("signal",FakeTensor([[0.0],[1.0]],"float32",(2,1))),"reward signal identity"),
        )
        for mutate,match in mutators:
            with self.subTest(match=match):
                c=context((1,2));mutate(c);self.assert_failure(c,match)
        c=context((1,2,1))
        def change_later(name):
            if name=="update_edge":c.env["mode_table"]=FakeTensor([1,2,1],"int32",(3,))
        c.library.hook=change_later;self.assert_failure(c,"edge private buffers changed")
        c=context((1,2,1))
        def change_time(name):
            if name=="update_edge":c.env["times"]=FakeTensor([0,1,2],"int32",(3,))
        c.library.hook=change_time;self.assert_failure(c,"step table identity changed")
        c=context((1,2))
        def corrupt_pending(name):
            if name=="update_edge":
                old=c.adapter._chunk.pending
                c.adapter._chunk.pending=old[:4]+(object(),)+old[5:]
        c.library.hook=corrupt_pending;self.assert_failure(c,"prior projection layout identity changed")


    def test_native_failures_and_parent_counter_mismatch_cleanup(self):
        for method in FakeLibrary.names:
            with self.subTest(method=method):
                c=context((1,2,1),FakeLibrary(fail=method))
                self.assert_failure(c,"injected native call failure")
                self.assertEqual(c.owner.last_deferred_submission.unknown_native_calls,1)
                self.assertEqual(len(c.library.possibly_enqueued),1)
                before=len(c.library.calls)
                with self.assertRaisesRegex(RuntimeError,"poisoned circuit"):
                    execute(c)
                self.assertEqual(len(c.library.calls),before)
                # A fresh circuit only; never reuse failed fake buffers.
                fresh=context((1,2))
                self.assert_success(fresh)
        c=context((1,2))
        def bad_count():c.owner.last_native_dispatches+=1
        self.assert_failure(c,"original parent accounting drift",bad_count)
        c=context((1,2))
        def fail_after():raise RuntimeError("injected parent post-finish failure")
        self.assert_failure(c,"injected parent post-finish failure",fail_after)
        c=context((1,2))
        with self.assertRaisesRegex(RuntimeError,"parent returned before complete"):
            a.run_checked_parent_chunk(c.owner,c.adapter,N,E,c.modes,c.static,c.checks,lambda:c.sentinel)
        self.assertFalse(c.owner.last_deferred_submission.complete_submission)
        self.assertTrue(c.adapter.poisoned);self.assertIsNone(c.adapter._chunk)
        c=context((1,));ctx=c.env;owner=c.owner
        def missing_last_emit():
            step=ctx["times"][0:1]
            kw={"threads":[N,1,1],"group_size":[128,1,1]}
            c.adapter.integrate_step(ctx["state"],ctx["drive"],owner._intrinsic_table_tensors[0],
                ctx["pe"],ctx["pi"],ctx["spikes"],ctx["out"],ctx["vn"],ctx["shape"],owner._constants,
                step,ctx["history"],ctx["post"],ctx["postarg"],owner._intrinsic_table_tensors[1],**kw)
            c.adapter.finish_post_history(ctx["spikes"],ctx["history"],ctx["post"],ctx["vn"],ctx["shape"],owner._constants,**kw)
        with self.assertRaisesRegex(RuntimeError,"unexpected finish ABI/order"):
            a.run_checked_parent_chunk(owner,c.adapter,N,E,c.modes,c.static,c.checks,missing_last_emit)
        self.assertTrue(c.adapter.poisoned);self.assertEqual(owner.last_native_dispatches,1)
        self.assertFalse(owner.last_deferred_submission.complete_submission)


    def test_wrong_dispatch_order_geometry_and_thread_ownership(self):
        c=context((1,2));ad=c.adapter;ad.begin(N,E,c.modes,c.static,c.checks)
        try:
            with self.assertRaisesRegex(RuntimeError,"unexpected emit ABI/order"):ad.emit_project()
            with self.assertRaisesRegex(RuntimeError,"unexpected integrate ABI/order"):
                ad.integrate_step(*([object()]*15),threads=[N+1,1,1],group_size=[128,1,1])
            with self.assertRaisesRegex(RuntimeError,"concurrent or reentrant"):
                ad.begin(N,E,c.modes,c.static,c.checks)
            got=[]
            def worker():
                for op in (lambda:ad.begin(N,E,c.modes,c.static,c.checks),lambda:ad.receipt(),lambda:ad.close()):
                    try:op()
                    except RuntimeError as ex:got.append(str(ex))
            t=threading.Thread(target=worker);t.start();t.join()
            self.assertEqual(len(got),3);self.assertIsNotNone(ad._chunk)
        finally:ad.close()
        self.assertIsNone(ad._chunk)
        self.assert_success(context((1,),c.library,c.owner,ad))

    def test_original_admission_source_pins_and_live_wiring(self):
        a.verify_sources(PINNED)
        old={"required_bytes":3355443200,"host_available_bytes":3355443200,
              "mps_recommended_bytes":4000000000,"mps_driver_allocated_bytes":0,
              "native_state_limit":10_000_000,"native_state_elements":3*E+5*N,
              "state_allowed":True,"allowed":True}
        p=a.tighten_admission(old)
        self.assertFalse(p["allowed"]);self.assertEqual(p["required_bytes"],old["required_bytes"]+1048576)
        good=dict(old,host_available_bytes=old["required_bytes"]+1048576)
        self.assertTrue(a.tighten_admission(good)["allowed"])
        self.assertFalse(a.tighten_admission(dict(old,host_available_bytes=0,allowed=False))["allowed"])
        self.assertFalse(a.tighten_admission(dict(good,native_state_elements=10_000_001,state_allowed=False,
                                                 allowed=False))["allowed"])
        for bad in (dict(old,allowed=False),dict(old,native_state_limit=10_000_001),dict(old,required_bytes=100)):
            with self.assertRaises(ValueError):a.tighten_admission(bad)
        for n,e,s in ((N,E+1,2),(131072,131072*16,2),(N,E,257),(N,E,0)):
            with self.assertRaises(ValueError):a.check_domain(n,e,s)
        for r in ([True],["false",True],[0,1]):
            with self.assertRaises(ValueError):a.exact_modes(2,r)
        live=ROOT/"evaluation/native_metal_deferred_zero_reward_emission.py"
        t=ast.parse(live.read_text());cls=next(x for x in t.body if isinstance(x,ast.ClassDef))
        self.assertEqual([ast.unparse(x) for x in cls.bases],["NativeMetalContiguousBudgetCircuit"])
        fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="_run_tensor_chunk")
        self.assertEqual(sum(isinstance(x,ast.Call) and ast.unparse(x.func)=="a.run_checked_parent_chunk" for x in ast.walk(fn)),1)
        self.assertFalse(any(isinstance(x,(ast.For,ast.While)) for x in ast.walk(fn)))
        self.assertIn("parent = super()._run_tensor_chunk",ast.unparse(fn))
        public=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="simulate")
        self.assertIn("parent = super().simulate",ast.unparse(public))
        self.assertEqual(sum(isinstance(x,ast.Call) and ast.unparse(x.func)=="a.run_checked_public_simulation"
                             for x in ast.walk(public)),1)
        reference=ast.parse((PINNED/"core/execution/prepared_heterogeneous_circuit.py").read_text())
        outer=next(x for x in ast.walk(reference) if isinstance(x,ast.FunctionDef) and x.name=="_simulate_body")
        outer_text=ast.unparse(outer)
        self.assertIn("if not valid:",outer_text)
        self.assertIn("self._validate_checkpoint(state)",outer_text)
        self.assertGreater(outer_text.index("self._validate_checkpoint(state)"),outer_text.index("self._run_tensor_chunk("))

        pin=next(ast.literal_eval(x.value) for x in t.body if isinstance(x,ast.Assign)
                 and any(isinstance(y,ast.Name) and y.id=="ADAPTER_SHA256" for y in x.targets))
        self.assertEqual(pin,sha256(Path(a.__file__).read_bytes()).hexdigest())

    def test_public_result_validation_poison_and_reentry(self):
        c=context((1,2));lock=threading.Lock()
        with lock:
            with self.assertRaisesRegex(RuntimeError,"concurrent public simulation"):
                a.run_checked_public_simulation(c.owner,c.adapter,lock,lambda:execute(c))
        self.assertFalse(c.adapter.poisoned);self.assertEqual(c.library.calls,[])
        self.assertIs(a.run_checked_public_simulation(c.owner,c.adapter,lock,lambda:execute(c)),c.sentinel)
        self.assertTrue(c.owner.last_deferred_submission.public_validation_passed)
        last_good=c.sentinel
        fresh=context((1,2),c.library,c.owner,c.adapter)
        def failing_final():
            execute(fresh)
            raise ValueError("outer original validation rejected")
        with self.assertRaisesRegex(ValueError,"outer original validation rejected"):
            a.run_checked_public_simulation(fresh.owner,fresh.adapter,lock,failing_final)
        r=fresh.owner.last_deferred_submission
        self.assertTrue(r.complete_submission);self.assertTrue(r.poisoned)
        self.assertFalse(r.public_validation_passed);self.assertEqual(r.unknown_native_calls,0)
        before=len(c.library.calls)
        with self.assertRaisesRegex(RuntimeError,"poisoned circuit"):
            a.run_checked_public_simulation(fresh.owner,fresh.adapter,lock,lambda:execute(fresh))
        self.assertEqual(len(c.library.calls),before)
        # A new mock circuit using a distinct fresh state only; cannot
        # return either failed private sentinel or failed input state.
        independent=context((1,))
        self.assertIsNot(independent.sentinel,fresh.sentinel)
        self.assertIsNot(independent.sentinel,last_good)
        self.assertIs(a.run_checked_public_simulation(independent.owner,independent.adapter,threading.Lock(),
                        lambda:execute(independent)),independent.sentinel)
        early=context((1,))
        def before_dispatch():raise ValueError("original input validation failed")
        with self.assertRaisesRegex(ValueError,"original input validation failed"):
            a.run_checked_public_simulation(early.owner,early.adapter,threading.Lock(),before_dispatch)
        self.assertIsNone(early.owner.last_deferred_submission)
        self.assertTrue(early.adapter.poisoned);self.assertEqual(early.library.calls,[])

    def test_exact_live_subclass_wiring_under_cpu_mock(self):
        # Import only pure, pinned source builders; runtime class AST is
        # executed in an ISOLATED fake namespace. No module/cache mutation
        # and no actual Torch library import or device compilation.
        p=PINNED/"evaluation/native_metal_learning_chunk.py";tree=ast.parse(p.read_text())
        names={"packed_edge_source","single_pass_projection_source","post_factor_source","budget_identity_source",
               "target_block_edge_source","projection_word_source","aggregate_edge_validity_source",
               "compact_neuron_parameter_source"}
        nodes=[x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name in names
               or isinstance(x,ast.Assign) and any(isinstance(t,ast.Name) and t.id=="METAL_SOURCE" for t in x.targets)]
        self.assertEqual(len(nodes),9)
        bctx={"re":re};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),"exec"),bctx)
        base_module=types.SimpleNamespace(**bctx)
        cp=PINNED/"evaluation/metal_contiguous_budget.py"
        spec=importlib.util.spec_from_file_location("pinned_contiguous_adapter_test",cp)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        initial_baseline=FakeLibrary();derived_lib=FakeLibrary();compiled=[];preflights=[]
        allowed={"allowed":True}
        class FakeParent:
            def __init__(self,config,*,native_guard,skip_zero_reward):
                self.native_steps=0;self.native_chunk_calls=0;self.last_native_dispatches=0
                self._config=config
                self.fixture=context((1,2,1),initial_baseline,owner=self)
                ctx=self.fixture
                self._native_layout=ctx.static.projection
                self._target_major_tensors=(object(),object(),ctx.static.original)
                self._target_block_bases=(ctx.static.target_base,)
                self._native_endpoints=(ctx.env["source"],ctx.static.target,ctx.env["delay"],ctx.static.inhibitory)
                self._budget_layout=(ctx.static.budget_ptr,ctx.static.budget_rows)
                self._intrinsic_table_tensors=(FakeTensor([],"float32",(10,5)),FakeTensor([],"int32",(N,)))
                self._shared_post_factor=True;self._aggregate_edge_validity=True;self._compact_neuron_parameters=True
                self._contiguous_budget_rows=True;self._shared_ring_slot=False;self._shared_arrival_tensors=()
                self._paired_trace=False;self._conditional_arrival_store=False;self._conditional_projection_store=False
                self._vector_output=False;self._direct_bool_spikes=False;self._ring_mask_size=None
                self._library=initial_baseline;self.final_valid=True
            def simulate(self,current_pA,*,initial_state=None,modulator=None):
                result=self._run_tensor_chunk(current_pA,object(),object(),
                  FakeTensor([],"float32",(4,1,N)),FakeTensor([],"float32",(4,1,N)),object(),
                  start=3,modulator=modulator,reward_active=[False,True,False])
                if not self.final_valid:
                    raise ValueError("mock final checkpoint validation rejected")
                return result
            def _run_tensor_chunk(self,current_pA,neural,syn,pending_exc,pending_inh,plasticity,
                                *,start,modulator,reward_active):
                ctx=self.fixture
                if modulator is not ctx.env["signal"] or a.exact_modes(ctx.steps,reward_active)!=ctx.modes:
                    raise RuntimeError("live mock original signal/schedule mismatch")
                exec(PARENT_LOOP,ctx.env)
                return ctx.sentinel
        def compile_shader(shader):
            compiled.append(sha256(shader.encode()).hexdigest());return derived_lib
        def preflight(n):
            preflights.append(n);return allowed.copy()
        backend=types.SimpleNamespace(backends=types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda:True)),
                                      mps=types.SimpleNamespace(compile_shader=compile_shader),
                                      int32=FakeBackend.int32,float32=FakeBackend.float32,is_tensor=FakeBackend.is_tensor)
        live=ROOT/"evaluation/native_metal_deferred_zero_reward_emission.py"
        cls=next(x for x in ast.parse(live.read_text()).body if isinstance(x,ast.ClassDef))
        ns={"NativeMetalContiguousBudgetCircuit":FakeParent,"a":a,"source":source,
            "torch":backend,"base":base_module,"Lock":threading.Lock,"verify_adapter_sources":lambda:None,
            "preflight_deferred_emission":preflight,"dictionary_shader_source":module.dictionary_shader_source,
            "contiguous_budget_source":module.contiguous_budget_source}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),str(live),"exec"),ns)
        C=ns["NativeMetalDeferredZeroRewardCircuit"]
        cfg=types.SimpleNamespace(max_delay=4,connectivity=types.SimpleNamespace(n_pre=N,n_post=N,
               edge_count=E,device=DEVICE,dtype=backend.float32))
        obj=C(cfg)
        self.assertEqual(preflights,[N])
        self.assertEqual(compiled,[source.APPROVED_DEFERRED_SHADER_SHA256[N]])
        other=FakeParent(cfg,native_guard=False,skip_zero_reward=True)
        self.assertIs(other._library,initial_baseline)
        self.assertIsNot(obj._library,initial_baseline);self.assertIs(obj._library._native,derived_lib)
        current=FakeTensor([],"float32",(3,1,N));pending=FakeTensor([],"float32",(4,1,N))
        result=obj.simulate(current,initial_state=object(),modulator=obj.fixture.env["signal"])
        self.assertIs(result,obj.fixture.sentinel)
        self.assertEqual((obj.last_native_dispatches,obj.native_steps,obj.native_chunk_calls),(10,3,1))
        self.assertTrue(obj.last_deferred_submission.complete_submission)
        self.assertTrue(obj.last_deferred_submission.public_validation_passed)
        self.assertFalse(initial_baseline.calls)
        self.assertEqual(len(derived_lib.calls),10)
        self.assertEqual(len([x for x in derived_lib.calls if x[0]=="integrate_step_with_prior_emit"][0][1]),22)
        obj._library=initial_baseline
        with self.assertRaisesRegex(ValueError,"private runtime binding changed"):
            obj.simulate(current,modulator=obj.fixture.env["signal"])
        self.assertTrue(obj._deferred_adapter.poisoned)
        with self.assertRaisesRegex(RuntimeError,"poisoned circuit"):
            obj.simulate(current,modulator=obj.fixture.env["signal"])
        bad=C(cfg);bad.final_valid=False
        with self.assertRaisesRegex(ValueError,"final checkpoint validation rejected"):
            bad.simulate(current,modulator=bad.fixture.env["signal"])
        self.assertTrue(bad.last_deferred_submission.complete_submission)
        self.assertFalse(bad.last_deferred_submission.public_validation_passed)
        self.assertTrue(bad.last_deferred_submission.poisoned)
        self.assertTrue(bad._deferred_adapter.poisoned)
        with self.assertRaisesRegex(RuntimeError,"poisoned circuit"):
            bad.simulate(current,modulator=bad.fixture.env["signal"])
        allowed["allowed"]=False
        with self.assertRaisesRegex(RuntimeError,"memory admission"):
            C(cfg)
        self.assertEqual(len(compiled),2)


if __name__=="__main__":unittest.main()
