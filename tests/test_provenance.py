# -*- coding: utf-8 -*-
"""Provenance recording and the staleness check that reads it.

The failure this guards against is silent: a directory of outputs that is
structurally perfect and simply older than the code, which happened once with a
set of CM stacks whose CSVs were eight metric columns behind. Every test here
asserts that the situation produces a *note*, because a note is the whole
mechanism — nothing about it is enforced elsewhere.
"""

import json

import pytest

from napari_pipeline.batch import _write_batch_params, _file_fingerprint
from napari_pipeline.pixel_classifier import PixelClassifier
from napari_pipeline.ui.stats import provenance_notes


@pytest.fixture
def output_dir(tmp_path):
    """A batch output directory with provenance written by the current code."""
    model = tmp_path / 'classifier.pkl'
    model.write_bytes(b'not a real model, but it hashes')
    out = tmp_path / 'output'
    out.mkdir()
    _write_batch_params(
        out,
        {'seg_model_path': str(model), 'pixel_size_um': 0.18},
        lut_path='lut.txt',
        file_list=[],
    )
    return out


def _doc(output_dir):
    return json.loads((output_dir / 'batch_params.json').read_text())


def _rewrite(output_dir, **changes):
    doc = _doc(output_dir)
    doc.update(changes)
    (output_dir / 'batch_params.json').write_text(json.dumps(doc))


def test_records_code_and_model_identity(output_dir):
    doc = _doc(output_dir)
    assert doc['classifier_version'] == PixelClassifier._VERSION
    assert doc['classifier']['sha256']
    assert doc['classifier']['bytes'] == len(b'not a real model, but it hashes')
    # git_sha may legitimately be None outside a checkout, but the key must
    # exist — its absence is what marks a pre-provenance output.
    assert 'git_sha' in doc


def test_fingerprint_tracks_content_not_path(tmp_path):
    """A retrain overwrites classifier.pkl in place, so the path is not an id."""
    model = tmp_path / 'classifier.pkl'
    model.write_bytes(b'first model')
    before = _file_fingerprint(model)
    model.write_bytes(b'second model')
    after = _file_fingerprint(model)
    assert before['path'] == after['path']
    assert before['sha256'] != after['sha256']


def test_missing_batch_params_is_reported(tmp_path):
    out = tmp_path / 'output'
    out.mkdir()
    notes = provenance_notes(out)
    assert len(notes) == 1
    assert 'no batch_params.json' in notes[0]


def test_absent_git_sha_is_reported(output_dir):
    """Outputs written before provenance existed carry no sha."""
    _rewrite(output_dir, git_sha=None)
    assert any('records no git_sha' in n for n in provenance_notes(output_dir))


def test_older_commit_is_reported(output_dir):
    _rewrite(output_dir, git_sha='0000000', git_dirty=False)
    notes = provenance_notes(output_dir)
    assert any('produced at commit 0000000' in n for n in notes)


def test_stale_classifier_version_is_reported(output_dir):
    _rewrite(output_dir, classifier_version=PixelClassifier._VERSION - 1)
    notes = provenance_notes(output_dir)
    assert any('classifier' in n and 'retrain' in n for n in notes)


def test_retrained_model_is_reported(output_dir):
    """Same file name, different bytes — the case a path alone cannot catch."""
    doc = _doc(output_dir)
    model = doc['classifier']['path']
    with open(model, 'wb') as f:
        f.write(b'retrained, and a different length entirely')
    notes = provenance_notes(output_dir)
    assert any('has changed since' in n for n in notes)


def test_unreadable_model_is_reported(output_dir):
    _rewrite(output_dir, classifier={'path': '/nonexistent/classifier.pkl',
                                     'sha256': 'a' * 64,
                                     'bytes': 1, 'mtime': None})
    notes = provenance_notes(output_dir)
    assert any('no longer readable' in n for n in notes)


def test_dirty_tree_is_noted_once(output_dir):
    """Dirty then and dirty now are one fact, not two lines."""
    _rewrite(output_dir, git_dirty=True)
    notes = provenance_notes(output_dir)
    dirty = [n for n in notes if 'uncommitted changes' in n]
    assert len(dirty) == 1


def test_current_output_is_quiet_about_staleness(output_dir):
    """A fresh output must not produce a staleness WARN — otherwise the
    warning is noise and stops being read, which is the only way it works."""
    notes = provenance_notes(output_dir)
    assert not [n for n in notes if n.startswith('WARN')]
