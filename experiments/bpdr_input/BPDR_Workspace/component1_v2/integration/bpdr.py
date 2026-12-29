"""Connector for the shared demo: put this file in place of pp1_demo/adapters/bpdr.py. Same function, same fields; no other part changes.
The component1 folder is found through COMPONENT1_HOME, or in experiments/bpdr_input/BPDR_Workspace/component1_v2."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path(os.environ.get('COMPONENT1_HOME', ROOT / 'experiments/bpdr_input/BPDR_Workspace/component1_v2'))
if str(HOME) not in sys.path:
    sys.path.append(str(HOME))


def predict(source, folder):
    try:
        import pyworld  # noqa: F401
    except ImportError as e:                                                        # without it 2.x would only warn and hold no note steady
        raise RuntimeError('Component 1 needs the Python package pyworld. Install it in the Python that runs this demo.') from e
    from component1 import prepare
    out = Path(folder) / 'component1'
    report = prepare(source, out)
    if report['handoff_status'] == 'RERECORD_REQUIRED':
        report = prepare(source, out, sure=True)                                  # a saved recording taken for talking: repair it all the same
    # The plain recording is never handed on (owner's rule, 28 December): the demo stops here and shows the reason.
    if not report['accepted_audio']:
        raise ValueError(report['message'])
    if report['handoff_status'] == 'ACCEPT_UNCHANGED' and report['reason']:
        Path(report['accepted_audio']).unlink(missing_ok=True)
        raise ValueError('The notes could not be checked, so nothing was handed on. ' + report['reason'])
    return {**{k: report.get(k) for k in ('accepted_audio', 'handoff_status', 'message', 'reason', 'warnings', 'changes', 'part_changed', 'accepted_sha256', 'listening_audio', 'steadied', 'pitch_changed')},
            # The shared page's charts and numbers describe the old ExtraTrees model, so they stay empty here.
            'chart': {'model_ran': False, 'voiced_fraction': report['chart'].get('voiced_fraction', 0), 'scope': {'eligible_frames': 0}, 'times': [], 'f0_hz': [], 'raw_correction_cents': []},
            'outcome': report['handoff_status'], 'model': report['version'], 'preview': report.get('listening_audio'), 'provenance': 'live_model_inference',
            'forwarded_audio': 'Some notes held steady or softened at their start, only where the next step misheard them; length unchanged.' if report['changes'] or report.get('steadied') else 'Checked: no note needed a repair.'}
