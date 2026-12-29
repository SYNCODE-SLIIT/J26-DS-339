import sys, tempfile, unittest
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(R / "src"), str(R / "tests")]
from bpdr_sts import meant_notes as M
from test_judges import tune


class Meant(unittest.TestCase):
    def test_no_file(self): self.assertIsNone(M.meant(tune(), Path("nowhere.pt")))

    def test_a_new_network_starts_from_todays_reading(self):
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as d: p = Path(d) / "n.pt"; torch.save(dict(nets=[M.MeantNotes().state_dict()]), p); midi, sure = M.meant(tune(), p)
        self.assertEqual(midi.tolist(), M.views(tune())[1].tolist()); self.assertTrue(((sure > 0) & (sure <= 1)).all())

    def test_app_model_keeps_a_clean_tune(self):
        if M.FILE.is_file(): midi, _ = M.meant(tune()); self.assertGreaterEqual(np.mean(np.diff(midi) == np.diff(np.round([69 + n["cents"] / 100 for n in tune()]))), .9)


if __name__ == "__main__":
    unittest.main()
