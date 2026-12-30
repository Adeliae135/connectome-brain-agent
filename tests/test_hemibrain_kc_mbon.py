import unittest,tempfile,sys
from unittest.mock import patch
from pathlib import Path
import evaluation.hemibrain_kc_mbon as m
class T(unittest.TestCase):
 def test_offline_cli_fails_closed_without_posix_resource(self):
  with patch.dict(sys.modules,{'resource':None}):
   with self.assertRaisesRegex(RuntimeError,'offline screen requires POSIX resource limits'):m.main(None,None)
 def test_chain(self):
  p={(0,1),(1,2)};D,S=m.structures(3,p);expected=[(True,False,False),(False,True,False),(False,False,True),(False,False,False),(False,False,False)];self.assertEqual(m.trace(expected[0],m.dense,D),expected);self.assertEqual(m.trace(expected[0],m.sparse,S),expected);self.assertEqual(m.compare(3,p,{0}),120)
 def test_reverse_empty(self):
  for p in ({(1,0),(2,1)},set()):
   D,S=m.structures(3,p);self.assertEqual(m.dense((True,False,False),D),m.sparse((True,False,False),S));self.assertEqual(m.sparse((True,False,False),S),(False,False,False))
 def test_recurrent(self):
  p={(0,2),(1,2),(2,0)};D,S=m.structures(3,p);self.assertEqual(m.trace((True,True,False),m.sparse,S,3),[(True,True,False),(False,False,True),(True,False,False),(False,False,True)]);self.assertEqual(m.compare(3,p,{0,1}),120)
 def test_integer(self):
  for s in ('0','-5','01','1.2','１',''):
   with self.assertRaises(ValueError):m.pos(s)
 def test_csv_contract(self):
  with tempfile.TemporaryDirectory() as d:
   ns=Path(d)/'n';es=Path(d)/'e';ns.write_text('bodyId,type,instance\n1,KC,x\n2,MBON,y\n3,,z\n');es.write_text('bodyId_pre,bodyId_post,weight\n1,2,3\n2,1,1\n2,3,2\n')
   q,p,k=m.graph(ns,es,3,3,6,lambda:None);self.assertEqual(q['kc_to_mbon_pairs'],1);self.assertEqual(q['mbon_to_kc_contacts'],1);self.assertEqual(len(p),2)
   for bad in ['1,2,3\n1,2,3','1,9,3','1,1,3','1,2,0']:
    es.write_text('bodyId_pre,bodyId_post,weight\n'+bad+'\n')
    with self.assertRaises(ValueError):m.graph(ns,es,3,len(bad.splitlines()),6,lambda:None)
if __name__=='__main__':unittest.main()
