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
    from component1 import prepare
    from component1.handover import as_is
    out = Path(folder) / 'component1'
    report = prepare(source, out)
    if report['handoff_status'] == 'TECHNICAL_FAILURE':
        raise ValueError(report['message'])
    if not report['accepted_audio']:
        # The demo plays saved recordings, so nobody can record again: hand the original on and say why.
        report.update(accepted_audio=as_is(source, out), handoff_status='ACCEPT_UNCHANGED', listening_audio=str(source), reason='Not prepared. ' + report['message'], message='The original recording is handed on as it is.')
    return {**{k: report.get(k) for k in ('accepted_audio', 'handoff_status', 'message', 'reason', 'warnings', 'changes', 'part_changed', 'accepted_sha256', 'listening_audio', 'steadied', 'pitch_changed')},
            # The shared page's charts and numbers describe the old ExtraTrees model, so they stay empty here.
            'chart': {'model_ran': False, 'voiced_fraction': report['chart'].get('voiced_fraction', 0), 'scope': {'eligible_frames': 0}, 'times': [], 'f0_hz': [], 'raw_correction_cents': []},
            'outcome': report['handoff_status'], 'model': report['version'], 'preview': None, 'provenance': 'live_model_inference',
            'forwarded_audio': 'Some notes held steady or softened at their start, only where the next step misheard them; length unchanged.' if report['changes'] or report.get('steadied') else 'Recording handed on as it is.'}
