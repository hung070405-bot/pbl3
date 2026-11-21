"""Oracle chuyển công thức: module FSO thầy, đồng bộ các tham số được ghi nhận."""
import importlib.util
import sys
from pathlib import Path
import unittest
import numpy as np
from ntn.config import Config
from ntn.physics import FSOModel


class SourceReferenceTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('torch'),'Cần PyTorch tùy chọn để đối chiếu module thầy')
    def test_fso_formula_translation(self):
        import torch
        root=Path(__file__).resolve().parents[1]/'provenance'/'source_teacher'
        sys.path.insert(0,str(root))
        try:
            import formular.vector_FSO as ref
            cfg=Config()
            ref.device=torch.device('cpu')
            ref.PARAMS['H_atm']=cfg.hap_altitude_m
            ref.delta_H=cfg.hap_altitude_m-cfg.uav_altitude_m
            h=torch.linspace(cfg.uav_altitude_m,cfg.hap_altitude_m,2048,dtype=torch.float64)
            c2=ref.C2n_torch(h,21,1e-13)
            ref.integral=torch.trapz(c2*(h-cfg.uav_altitude_m)**(5/6),h)
            ref.integral_T=torch.trapz(c2*((h-cfg.uav_altitude_m)/ref.delta_H)**(5/3),h)
            ref.k=torch.tensor(2*np.pi/1.55e-6,dtype=torch.float64)
            ref.B0=torch.tensor((10**((6-30)/10)/1e-7)**2,dtype=torch.float64)
            ref.dx=(5-.01)/199
            xy=np.array([[100,300],[750,750],[1400,1250]])
            lc=np.array([.5,3,7.5]);to=lambda a:torch.tensor(a,dtype=torch.float64)
            original=ref.compute_avg_fso_capacity_torch(to(750),to(750),to(20000),
                to(xy[:,0]),to(xy[:,1]),to(np.full(3,250)),to(lc),to(2000),ref.PARAMS,'cpu').numpy()
            new=FSOModel(cfg).capacity(xy,lc)
            np.testing.assert_allclose(new,original,rtol=1e-5)
        finally:sys.path.remove(str(root))
