"""Small stdlib-only fabricated delay-cache and arithmetic guards."""
import builtins
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation.prepared_delay_max_cache_plan import (
    delay_scan_plan, verify_source_pins, _bind_immutable_delay_configuration,
)


@dataclass(frozen=True)
class FabricatedConfig:
    delay_steps: tuple
    count: int = 2

    def __post_init__(self):
        object.__setattr__(self,"delay_steps",tuple(self.delay_steps))

    @property
    def max_delay(self):
        return max(self.delay_steps,default=1)

    def pending_shape(self,batch):
        # Small fabricated cap, not a replacement for the actual engine cap.
        if 2*self.max_delay*batch*self.count>48:
            raise ValueError("fabricated cap")
        return (self.max_delay,batch,self.count)


class PureDelayPlan(unittest.TestCase):
    def test_valid_chunk_scan_plan_and_exact_counts(self):
        for edges in (0,5,2048,16384,65536):
            for fresh,continued in ((1,0),(0,1),(0,2),(1,2)):
                with self.subTest(edges=edges,fresh=fresh,continued=continued):
                    p=delay_scan_plan(edges,fresh,continued)
                    q=4*fresh+6*continued
                    self.assertEqual(p["original_config_tuple_scans"],q)
                    self.assertEqual(p["proposed_config_cache_hits"],q)
                    self.assertEqual(p["proposed_config_tuple_scans"],0)
                    self.assertEqual(p["original_tuple_entries_visited"],edges*q)
                    self.assertFalse(p["physical_memory_traffic_measured"])
                    self.assertFalse(p["runtime_throughput_measured"])
        for args in ((-1,0,1),(65537,0,1),(True,1,0),(1,True,1),
                     (1,0,0),(1,32,1),(1,-1,1),(1,1.,0)):
            with self.subTest(args=args),self.assertRaises(ValueError):
                delay_scan_plan(*args)

    def test_fabricated_type_and_tuple_identity_through_replace(self):
        for values in ((),(1,),(1,3,2,4),(7,7)):
            cfg=FabricatedConfig(values)
            descriptor=FabricatedConfig.__dict__["max_delay"]
            trial=_bind_immutable_delay_configuration(cfg,FabricatedConfig,descriptor)
            self.assertIs(type(trial).__base__,FabricatedConfig)
            self.assertIs(trial.delay_steps,cfg.delay_steps)
            self.assertEqual(trial.max_delay,cfg.max_delay)
            replaced=replace(trial,count=3)
            self.assertIs(type(replaced),type(trial))
            self.assertIs(replaced.delay_steps,cfg.delay_steps)
            self.assertEqual(replaced.max_delay,cfg.max_delay)
            self.assertIsNot(replaced,trial)

    def test_fabricated_scan_count_and_live_fallback(self):
        cfg=FabricatedConfig((1,3,2))
        bound=cfg.delay_steps
        descriptor=FabricatedConfig.__dict__["max_delay"]
        trial=_bind_immutable_delay_configuration(cfg,FabricatedConfig,descriptor)
        scans=[]
        original_max=builtins.max
        def spy(*args,**kwargs):
            if len(args)==1 and args[0] is cfg.delay_steps:
                scans.append(args[0])
            return original_max(*args,**kwargs)
        with patch("builtins.max",spy):
            self.assertEqual(cfg.pending_shape(4),(3,4,2))
            self.assertEqual(len(scans),2)
            scans.clear()
            self.assertEqual(trial.pending_shape(4),(3,4,2))
            self.assertEqual(scans,[])
            with self.assertRaisesRegex(ValueError,"fabricated cap"):
                trial.pending_shape(5)
            self.assertEqual(scans,[])
            class Descendant(type(trial)):pass
            descendant=Descendant(bound)
            self.assertEqual(descendant.max_delay,3)
            self.assertEqual(len(scans),1)
            scans.clear()
            with patch.object(FabricatedConfig,"max_delay",property(lambda obj:descriptor.fget(obj)+1)):
                self.assertEqual(trial.max_delay,4)
                self.assertEqual(len(scans),1)
        replacement=tuple(list(bound))
        self.assertIsNot(replacement,bound)
        for new in (replacement,(8,3,2),[2,9],()):
            object.__setattr__(trial,"delay_steps",new)
            self.assertEqual(trial.max_delay,max(new,default=1))
        object.__setattr__(trial,"delay_steps",(1,"invalid"))
        with self.assertRaises(TypeError):_ = trial.max_delay
        object.__setattr__(trial,"delay_steps",bound)
        self.assertEqual(trial.max_delay,3)

    def test_fabricated_refuses_unsupported_tuple_and_exact_type(self):
        descriptor=FabricatedConfig.__dict__["max_delay"]
        for values in ((False,),(0,),(-1,),(1.0,),("1",)):
            with self.subTest(values=values),self.assertRaises(ValueError):
                _bind_immutable_delay_configuration(FabricatedConfig(values),
                                                    FabricatedConfig,descriptor)
        class Derived(FabricatedConfig):pass
        with self.assertRaises(ValueError):
            _bind_immutable_delay_configuration(Derived((1,)),FabricatedConfig,descriptor)
        cfg=FabricatedConfig((1,))
        object.__setattr__(cfg,"delay_steps",[1])
        with self.assertRaises(ValueError):
            _bind_immutable_delay_configuration(cfg,FabricatedConfig,descriptor)
        with self.assertRaises(ValueError):
            _bind_immutable_delay_configuration(FabricatedConfig((1,)),FabricatedConfig,None)

    def test_source_pin_check_fabricated_bytes(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"fixture.py";data=b"fixture\n";p.write_bytes(data)
            blob=hashlib.sha1(b"blob "+str(len(data)).encode()+b"\0"+data).hexdigest()
            verify_source_pins(d,{"fixture.py":blob})
            p.write_bytes(data+b"x")
            with self.assertRaisesRegex(RuntimeError,"source pin mismatch"):
                verify_source_pins(d,{"fixture.py":blob})


if __name__=="__main__":
    unittest.main()
